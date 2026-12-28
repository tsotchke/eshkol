static bool append_host_runtime_link_args(std::vector<std::string>& link_args) {
#ifdef _WIN32
    for (auto runtime_arg : eshkol::platform::host_runtime_link_args()) {
        link_args.emplace_back(std::move(runtime_arg));
    }

    const auto has_cudadevrt = std::any_of(link_args.begin(), link_args.end(), [](const std::string& arg) {
        return std::filesystem::path(arg).filename() == "cudadevrt.lib";
    });
    if (!has_cudadevrt) {
        for (const auto& arg : link_args) {
            const auto path = std::filesystem::path(arg);
            if (path.filename() == "cudart.lib") {
                const auto candidate = path.parent_path() / "cudadevrt.lib";
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec)) {
                    link_args.emplace_back(candidate.string());
                }
                break;
            }
        }
    }

#ifndef __MINGW32__
    const std::string compiler_rt =
        eshkol::platform::compiler_rt_builtins_library();
    if (compiler_rt.empty()) {
        eshkol_error(
            "Generated Windows links require the compiler-rt builtins archive "
            "from the selected C++ driver '%s', but no LLVM %d "
            "clang_rt.builtins-{x86_64|aarch64}.lib was found. Set "
            "ESHKOL_CXX_COMPILER or LLVM_HOME to a complete matching LLVM "
            "toolchain.",
            eshkol::platform::cxx_compiler().c_str(), ESHKOL_HOST_LLVM_MAJOR);
        return false;
    }
    link_args.emplace_back(compiler_rt);
#endif
#else
    for (const auto& runtime_arg : eshkol::platform::host_runtime_link_args()) {
        link_args.emplace_back(runtime_arg);
    }
#endif
    return true;
}

static void append_space_separated_link_args(const char* raw_args,
                                             std::vector<std::string>& link_args) {
    if (!raw_args || !*raw_args) {
        return;
    }
    std::string normalized(raw_args);
    std::replace(normalized.begin(), normalized.end(), ';', ' ');
    std::stringstream stream(normalized);
    std::string item;
    while (stream >> item) {
#ifdef __APPLE__
        static constexpr std::string_view provider_marker =
            "__ESHKOL_PROVIDER__/";
        if (item.rfind(provider_marker, 0) == 0) {
            const std::string payload = item.substr(provider_marker.size());
            const auto separator = payload.find('|');
            const std::string filename = payload.substr(0, separator);
            const std::string fallback = separator == std::string::npos
                ? std::string{}
                : payload.substr(separator + 1);
            const auto provider_dir =
                eshkol::platform::executable_directory().parent_path() /
                "lib" / "eshkol" / "providers";
            std::error_code ec;
            const auto dir_status = std::filesystem::symlink_status(provider_dir, ec);
            std::filesystem::path packaged = provider_dir / filename;
            const bool safe_dir = !ec && std::filesystem::is_directory(dir_status) &&
                !std::filesystem::is_symlink(dir_status);
            if (safe_dir && !std::filesystem::is_regular_file(packaged)) {
                const auto dot = filename.find('.');
                const std::string family = filename.substr(0, dot);
                for (const auto& entry : std::filesystem::directory_iterator(provider_dir, ec)) {
                    if (ec) break;
                    const auto name = entry.path().filename().string();
                    if (name.rfind(family, 0) == 0 && entry.path().extension() == ".dylib" &&
                        std::filesystem::is_regular_file(entry.path())) {
                        packaged = entry.path();
                        break;
                    }
                }
            }
            if (safe_dir && std::filesystem::is_regular_file(packaged)) {
                link_args.emplace_back(std::filesystem::absolute(packaged).string());
                link_args.emplace_back("-Wl,-rpath,@loader_path/../lib/eshkol/providers");
            } else if (!fallback.empty()) {
                link_args.emplace_back(fallback);
            } else {
                link_args.emplace_back("/__eshkol_provider_missing__/" + filename);
            }
            continue;
        }
        if (item == "-lc++" || item == "-lc++abi") {
            continue;
        }
#endif
        link_args.emplace_back(
            eshkol::platform::cxx_driver_link_arg(std::move(item)));
    }
}

static void append_host_agent_ffi_dependency_link_args(
    std::vector<std::string>& link_args,
    const std::filesystem::path& agent_library_dir) {
    std::vector<std::string> configured_args;
    append_space_separated_link_args(
        ESHKOL_HOST_AGENT_FFI_LINK_ARGS, configured_args);

    for (const auto& item : configured_args) {
        static constexpr const char* kAgentLibMarker = "@agent-lib@/";
        if (item.rfind(kAgentLibMarker, 0) == 0) {
            const auto package_dependency =
                agent_library_dir / item.substr(std::strlen(kAgentLibMarker));
            link_args.emplace_back(package_dependency.generic_string());
            continue;
        }
        // The packaged/build-tree archive is resolved relative to the runtime
        // archive below. Do not replay CMake's build-machine archive path or
        // its force/whole-archive wrapper; retain only its dependency closure.
        if (item == "-Wl,--whole-archive" ||
            item == "-Wl,--no-whole-archive" ||
            item.find("eshkol-agent-ffi") != std::string::npos) {
            continue;
        }
        link_args.emplace_back(item);
    }
}

// Noesis bug report #2 (2026-07-04), part (b): a standalone `eshkol-run -r`
// AOT link that races a *concurrent* rebuild of one of the static runtime
// archives (libeshkol-runtime.a / libeshkol-agent-ffi.a — e.g. a `cmake
// --build` running in another terminal against the same build tree) can see
// a partially-written `.a` and fail with plain "undefined symbols" errors
// that look exactly like a missing-symbol bug. We can't intercept or rewrite
// the linker's own stderr — run_subprocess() lets the child inherit the
// parent's stdio directly so live diagnostics/progress are never buffered or
// dropped — but we CAN cheaply check, after a link failure, whether any
// static archive on the link line was modified within the last few seconds.
// That's a strong signal of exactly this race, so we append an explanatory
// note (in addition to, not instead of, the linker's own error text already
// printed by the child) pointing the user at the concurrent-rebuild
// explanation before they go spelunking for a "missing" symbol that in fact
// exists in the finished archive.
static void warn_if_link_archive_recently_modified(const std::vector<std::string>& link_args) {
    constexpr long long kRecentSeconds = 30;
    const auto now_system = std::chrono::system_clock::now();
    for (const auto& arg : link_args) {
        if (arg.size() < 2 || arg.compare(arg.size() - 2, 2, ".a") != 0) {
            continue;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(arg, ec) || ec) {
            continue;
        }
        auto ftime = std::filesystem::last_write_time(arg, ec);
        if (ec) {
            continue;
        }
        // Portable file_time_type -> system_clock::time_point conversion
        // (no std::chrono::clock_cast pre-C++20).
        auto as_system_time = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
            ftime - std::filesystem::file_time_type::clock::now() + now_system);
        auto age_seconds = std::chrono::duration_cast<std::chrono::seconds>(
            now_system - as_system_time).count();
        if (age_seconds >= 0 && age_seconds < kRecentSeconds) {
            // Advisory, and deliberately so: a recently-rebuilt archive is a
            // plausible explanation for a confusing link failure, not itself a
            // fault in the program being compiled. It is reported at warning
            // severity so it cannot count toward the error tally that now
            // blocks artifact emission — reporting it as an error would fail
            // builds merely for overlapping with a concurrent one.
            eshkol_warn(
                "'%s' was modified %lld second(s) ago. If another build "
                "(e.g. `cmake --build build --target eshkol-run stdlib`) is "
                "rebuilding the Eshkol runtime/agent-FFI libraries "
                "concurrently in this tree, the archive above may have been "
                "linked while only partially written. Wait for that build to "
                "finish, then retry this command.",
                arg.c_str(), static_cast<long long>(age_seconds));
        }
    }
}

#if !defined(_WIN32)
// Run a fixed, trusted command and capture its trimmed stdout. Returns empty on
// any failure. Used only for runtime toolchain probes (xcrun, llvm-config) with
// no user-controlled input, so popen() is safe here.
static std::string captureCommandOutput(const std::string& command) {
    FILE* pipe = popen(command.c_str(), "r");
    if (!pipe) {
        return {};
    }
    std::string output;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe)) {
        output += buffer;
    }
    int status = pclose(pipe);
    if (status != 0) {
        return {};
    }
    while (!output.empty() &&
           (output.back() == '\n' || output.back() == '\r' || output.back() == ' ')) {
        output.pop_back();
    }
    return output;
}

// Resolve the LLVM library directory at RUNTIME rather than trusting the
// absolute Homebrew Cellar path baked into ESHKOL_HOST_LLVM_LINK_ARGS at build
// time. That baked path (e.g. /opt/homebrew/Cellar/llvm/21.1.7/lib) does not
// exist on a host whose LLVM is a different patch/prefix, so the link fails
// with "search path '...' not found" / "library 'LLVM-NN' not found" and the
// binary can't JIT off-builder (Noesis hit this copying one mesh node's
// binary to another).
//
// We try `llvm-config --libdir` (and the versioned `llvm-config-NN`) from PATH,
// then common prefixes. Returns empty if nothing resolves, in which case the
// caller falls back to the baked path. The result is cached.
static const std::string& resolveLlvmLibDir() {
    static const std::string cached = [] {
        const std::string major = std::to_string(LLVM_VERSION_MAJOR);
        std::vector<std::string> probes = {
            "llvm-config-" + major + " --libdir 2>/dev/null",
            "llvm-config --libdir 2>/dev/null",
        };
        for (const auto& cmd : probes) {
            std::string dir = captureCommandOutput(cmd);
            std::error_code ec;
            if (!dir.empty() && std::filesystem::is_directory(dir, ec)) {
                return dir;
            }
        }
        // Known prefixes are a developer-build fallback. Release packages
        // resolve LLVM beside the installed executable instead.
#ifndef ESHKOL_RELOCATABLE_MACOS_TLS
        std::vector<std::string> candidates = {
            "/opt/homebrew/opt/llvm/lib",
            "/opt/homebrew/opt/llvm@" + major + "/lib",
            "/usr/local/opt/llvm/lib",
            "/usr/local/opt/llvm@" + major + "/lib",
            "/usr/lib/llvm-" + major + "/lib",
        };
        for (const auto& dir : candidates) {
            std::error_code ec;
            if (std::filesystem::is_directory(dir, ec)) {
                return dir;
            }
        }
#endif
        return std::string{};
    }();
    return cached;
}
#endif

static void append_host_llvm_link_args(std::vector<std::string>& link_args) {
#if defined(_WIN32)
    append_space_separated_link_args(ESHKOL_HOST_LLVM_LINK_ARGS, link_args);
#else
#  if defined(__APPLE__)
    if (std::string(ESHKOL_HOST_LLVM_LINK_ARGS).find(
            "__ESHKOL_MACOS_LLVM_LINK__") != std::string::npos) {
        const auto packaged_args = eshkol::platform::host_llvm_link_args();
        link_args.insert(link_args.end(), packaged_args.begin(), packaged_args.end());
        return;
    }
#  endif
    // Prepend a runtime-resolved LLVM -L (and rpath on ELF) so the libdir is
    // searched BEFORE the build-time absolute Cellar path baked into
    // ESHKOL_HOST_LLVM_LINK_ARGS. This makes a binary built on one host link
    // against the LLVM present on a different host (different patch/prefix).
    // The baked args are still spliced afterwards as a fallback.
    const std::string& runtime_libdir = resolveLlvmLibDir();
    if (!runtime_libdir.empty()) {
        link_args.emplace_back("-L" + runtime_libdir);
#  if !defined(__APPLE__)
        // ELF: a -L alone leaves no runtime search path; add an rpath so the
        // resulting binary can find libLLVM.so at run time (mirrors CMake).
        link_args.emplace_back("-Wl,-rpath," + runtime_libdir);
#  endif
    }
    append_space_separated_link_args(ESHKOL_HOST_LLVM_LINK_ARGS, link_args);
#endif
}

// Bounded wait for the native link / cached-compile subprocesses. A hung `ld`
// (e.g. a misconfigured search path on a non-builder host) must never wedge the
// process: on expiry the child is killed and the caller fails fast — to the
// interpreter for the `-r` JIT path, or to a clean link error for AOT. 0 means
// "unbounded"; ESHKOL_LINK_TIMEOUT_SECONDS overrides the default. The default is
// generous because a legitimate link of the 58 MB stdlib can take tens of
// seconds on a cold host.
static unsigned int link_subprocess_timeout_seconds() {
    if (const char* raw = std::getenv("ESHKOL_LINK_TIMEOUT_SECONDS")) {
        char* end = nullptr;
        long parsed = std::strtol(raw, &end, 10);
        if (end && *end == '\0' && parsed >= 0) {
            return static_cast<unsigned int>(parsed);
        }
    }
    return 300; // 5 minutes
}

// `-r` masked-failure classification (transitive-FFI-link audit).
//
// Under `-r`, the persistent-cache path spawns a CHILD `eshkol-run` to AOT-build
// the program, then — historically — fell back to the in-process interpreter on
// ANY child failure and exited 0, certifying a build that never linked. But the
// two failure stages are not equivalent:
//
//   * A CODEGEN/compile failure (e.g. an undefined function) is shared by the
//     in-process JIT: falling back lets the JIT reproduce the SAME failure with
//     its richer runtime diagnostic (the "called undefined function 'x'" named
//     error, a hard-won contract) and its own nonzero exit. This fallback is
//     correct and must be preserved — it does NOT mask, it re-diagnoses.
//
//   * A LINK failure is the masking vector: the standalone binary could not
//     resolve a native symbol, but the in-process JIT links eshkol-run's full
//     native closure (agent-FFI, etc.), so it would run the program anyway and
//     exit 0 — falsely certifying a build that never linked. This must be FATAL.
//
//   * A DIAGNOSTIC REJECTION — the child's artifact-emission gate refused the
//     program because a compilation stage reported an error — is a verdict about
//     the source that the in-process JIT has no standing to overturn, and must
//     also be FATAL. See kCacheBuildDiagnosticRejectExit.
//
// To let the parent tell these apart from the child's exit status alone, the
// parent sets ESHKOL_INTERNAL_CACHE_BUILD=1 for the child, and the child's AOT
// link-failure / link-timeout paths return this distinct sentinel INSTEAD of 1
// when that env is present. Direct `eshkol-run file.esk -o out` users (no env)
// keep the historical exit code 1. The value is observed only by the parent and
// is chosen to avoid colliding with a codegen failure (1), SUBPROCESS_TIMEOUT
// (124), or an execvp error (126/127).
static constexpr int kCacheBuildLinkFailureExit = 3;

// A third outcome, distinguished for the same reason: the child rejected the
// program because a compilation stage reported an error diagnostic (the
// artifact-emission gate in main()). That is a verdict about the SOURCE, not
// about the child's environment, so the in-process JIT cannot overturn it and
// must not be given the chance to try. Falling back is actively harmful there:
// the JIT re-runs codegen over an AST already known to be bad — measured to
// either crash the compiler outright or, when the JIT's configuration is milder
// than the child's (a --strict-types type error is fatal to the child but only a
// warning to the in-process path), to admit the module and start executing the
// very program the compiler rejected. Generic codegen failures keep the
// historical fallback, which genuinely re-diagnoses; see the block comment
// above. Chosen, like the value above, to avoid colliding with a codegen
// failure (1), SUBPROCESS_TIMEOUT (124), or an execvp error (126/127).
static constexpr int kCacheBuildDiagnosticRejectExit = 4;

static const char* const kCacheBuildEnvVar = "ESHKOL_INTERNAL_CACHE_BUILD";

// True when this process was spawned as the AOT-build child of a `-r` cache
// miss (see kCacheBuildLinkFailureExit).
static bool running_as_cache_build_child() {
    const char* v = std::getenv(kCacheBuildEnvVar);
    return v && v[0] != '\0';
}

// Digest of the FULL compilation unit: the entry file plus every source file
// reachable from it via (load "…") / (import "…") / (require module).  Defined
// far below (it needs resolve_module_path); forward-declared at file scope here
// so the anonymous-namespace makeJitRunCacheKey can key on it.  Previously the
// run-cache key hashed only the entry file's bytes, so editing a (load …)ed
// dependency left the key unchanged and `-r` silently re-executed a STALE
// cached binary (ESH-0183).
static std::string transitiveSourceDigest(
    const std::filesystem::path& entry_source,
    const std::vector<char*>& include_paths);

namespace {

bool envFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return false;
    }
    std::string lowered(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lowered != "0" && lowered != "false" && lowered != "off" && lowered != "no";
}

bool envFlagDisabled(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return false;
    }
    std::string lowered(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lowered == "0" || lowered == "false" || lowered == "off" || lowered == "no";
}

namespace timing = eshkol::timing;
enum class Backend { automatic, native, jit };

void jitCacheTrace(const char* status, const std::string& detail) {
    if (envFlagEnabled("ESHKOL_JIT_CACHE_TRACE")) {
        std::fprintf(stderr, "[jit-cache] %s %s\n", status, detail.c_str());
    }
}

std::string readFileBytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
}

// Length-prefixed so field boundaries cannot be forged by NUL bytes in values.
// Changing this framing requires bumping the "schema" values.
static void hashLengthPrefixed(llvm::SHA256& hash, const std::string& bytes) {
    const uint64_t length = static_cast<uint64_t>(bytes.size());
    uint8_t encoded[8];
    for (int i = 0; i < 8; ++i) {
        encoded[i] = static_cast<uint8_t>(length >> (8 * i));
    }
    hash.update(llvm::ArrayRef<uint8_t>(encoded, sizeof(encoded)));
    hash.update(llvm::StringRef(bytes.data(), bytes.size()));
}

void hashUpdate(llvm::SHA256& hash, const std::string& label, const std::string& value) {
    hashLengthPrefixed(hash, label);
    hashLengthPrefixed(hash, value);
}

std::string sha256Hex(llvm::SHA256& hash) {
    std::array<uint8_t, 32> digest = hash.final();
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(digest.size() * 2);
    for (uint8_t byte : digest) {
        out.push_back(hex[(byte >> 4) & 0x0f]);
        out.push_back(hex[byte & 0x0f]);
    }
    return out;
}

std::string fileMetadataFingerprint(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return "missing:" + path.string();
    }
    const auto size = std::filesystem::file_size(path, ec);
    const auto mtime = std::filesystem::last_write_time(path, ec);
    const auto mtime_count =
        static_cast<long long>(mtime.time_since_epoch().count());
    return path.string() + "|" + std::to_string(size) + "|" +
           std::to_string(mtime_count);
}

std::filesystem::path resolveSelfPath(const char* argv0) {
    std::error_code ec;
    if (argv0 && *argv0) {
        std::filesystem::path candidate(argv0);
        if (candidate.is_relative()) {
            candidate = std::filesystem::current_path(ec) / candidate;
        }
        auto canonical = std::filesystem::weakly_canonical(candidate, ec);
        if (!ec && !canonical.empty()) {
            return canonical;
        }
        return candidate;
    }
    return {};
}

// Locate an installed build artifact (stdlib.bc / stdlib.o) for the run-cache
// key. This must agree with the resolution the loader itself performs
// (repl_jit.cpp findStdlibObject/findStdlibBitcode, find_stdlib_object below):
// fingerprinting a different copy than the one actually loaded would let a
// cache entry survive a stdlib change. Both sides therefore go through the one
// shared, location-major root list.
std::filesystem::path findBuildArtifact(const std::string& name) {
    // stdlib.bc and stdlib.o take the stdlib resolution, so the key names the
    // copy the loader admits; any other artifact has no identity to consult.
    const bool is_stdlib_artifact = name == "stdlib.bc" || name == "stdlib.o";
    const auto resolved = is_stdlib_artifact
        ? eshkol::stdlib_identity::resolve_artifact(
              eshkol::platform::install_library_roots(), name)
        : eshkol::platform::resolve_install_artifact(
              eshkol::platform::install_library_roots(), {name});
    return resolved.found() ? std::filesystem::path(resolved.path)
                            : std::filesystem::path{};
}

std::filesystem::path jitCacheRoot() {
    if (const char* explicit_dir = std::getenv("ESHKOL_JIT_CACHE_DIR")) {
        if (*explicit_dir) {
            return std::filesystem::path(explicit_dir);
        }
    }
#ifdef _WIN32
    if (const char* local_app_data = std::getenv("LOCALAPPDATA")) {
        if (*local_app_data) {
            return std::filesystem::path(local_app_data) / "eshkol" / "jit";
        }
    }
#else
    if (const char* xdg_cache_home = std::getenv("XDG_CACHE_HOME")) {
        if (*xdg_cache_home) {
            return std::filesystem::path(xdg_cache_home) / "eshkol" / "jit";
        }
    }
    if (const char* home = std::getenv("HOME")) {
        if (*home) {
            return std::filesystem::path(home) / ".cache" / "eshkol" / "jit";
        }
    }
#endif
    return std::filesystem::temp_directory_path() / "eshkol" / "jit";
}

void pruneJitCache(const std::filesystem::path& root) {
    static constexpr uintmax_t max_cache_bytes = 1024ull * 1024ull * 1024ull;
    static constexpr auto max_age = std::chrono::hours(24 * 30);

    std::error_code ec;
    if (!std::filesystem::exists(root, ec)) {
        return;
    }

    struct Entry {
        std::filesystem::path path;
        uintmax_t size;
        std::filesystem::file_time_type mtime;
    };

    std::vector<Entry> entries;
    uintmax_t total_size = 0;
    const auto now = std::filesystem::file_time_type::clock::now();

    for (const auto& dir_entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!dir_entry.is_regular_file(ec)) {
            continue;
        }
        const auto path = dir_entry.path();
        const auto size = dir_entry.file_size(ec);
        const auto mtime = dir_entry.last_write_time(ec);
        if (ec) {
            ec.clear();
            continue;
        }
        if (now - mtime > max_age) {
            std::filesystem::remove(path, ec);
            ec.clear();
            continue;
        }
        total_size += size;
        entries.push_back({path, size, mtime});
    }

    if (total_size <= max_cache_bytes) {
        return;
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.mtime < b.mtime;
    });
    for (const auto& entry : entries) {
        if (total_size <= max_cache_bytes) {
            break;
        }
        if (std::filesystem::remove(entry.path, ec)) {
            total_size = entry.size > total_size ? 0 : total_size - entry.size;
        }
        ec.clear();
    }
}

std::string makeJitRunCacheKey(const std::filesystem::path& source_path,
                               const std::filesystem::path& self_path,
                               uint8_t no_stdlib,
                               uint8_t strict_types,
                               uint8_t unsafe_mode,
                               int opt_level,
                               const char* target_triple,
                               const std::vector<char*>& linked_libs,
                               const std::vector<char*>& lib_paths,
                               const std::vector<char*>& include_paths) {
    llvm::SHA256 hash;
    std::error_code ec;
    auto canonical_source = std::filesystem::weakly_canonical(source_path, ec);
    if (ec) {
        canonical_source = source_path;
    }

    hashUpdate(hash, "schema", "eshkol-run-cache-v2");
    hashUpdate(hash, "source-path", canonical_source.string());
    hashUpdate(hash, "source-bytes", readFileBytes(source_path));
    // Fold in every transitively (load …)ed / (require …)d / (import …)ed
    // source so editing a dependency — not just the entry file — invalidates
    // the persistent run-cache (ESH-0183).
    hashUpdate(hash, "transitive-deps",
               transitiveSourceDigest(source_path, include_paths));
    hashUpdate(hash, "eshkol-version", ESHKOL_VER);
    hashUpdate(hash, "llvm-version", LLVM_VERSION_STRING);
    // The object ABI, spelled from the same four numbers as the link guard
    // (inc/eshkol/abi_fingerprint.h). A cached `-r` binary is *reused*, not
    // relinked, so the link-time guard that catches a mixed link cannot fire
    // here: without this field a binary compiled against one header layout is
    // handed back and run under a runtime using the other, and the program
    // returns wrong answers rather than failing. This is the one field whose
    // absence produces no diagnostic at all, which is why it is mixed in
    // explicitly rather than left to be implied by `self` or `eshkol-version`
    // — neither of which moves when only the ABI flag is flipped.
    hashUpdate(hash, "object-abi", ESHKOL_ABI_FINGERPRINT_NAME);
    hashUpdate(hash, "object-abi-cache-tag", ESHKOL_OBJECT_ABI_CACHE_TAG);
    hashUpdate(hash, "self", fileMetadataFingerprint(self_path));
    hashUpdate(hash, "no-stdlib", std::to_string(no_stdlib));
    hashUpdate(hash, "strict-types", std::to_string(strict_types));
    hashUpdate(hash, "unsafe", std::to_string(unsafe_mode));
    hashUpdate(hash, "xla-enabled", std::to_string(eshkol_config_is_xla_enabled()));
    hashUpdate(hash, "opt-level", std::to_string(opt_level));
    hashUpdate(hash, "target-triple", target_triple ? target_triple : "");
    // Environment the compiler reads while it generates code. Each variable
    // changes the emitted program (the XLA dispatch cutoff is baked in as a
    // constant, the others select a lowering or the target), so a binary
    // compiled under one setting must not be handed back under another. Unset
    // and set-to-empty are distinct, as ESHKOL_TARGET_FEATURES treats them.
    // A compile-time environment read added to the backend belongs here.
    static constexpr const char* kCodegenEnvironment[] = {
        "ESHKOL_XLA_VERBOSE",
        "ESHKOL_XLA_THRESHOLD",
        "ESHKOL_DENSE_TENSOR_AD_NODES",
        "ESHKOL_NO_ITER_SCOPE",
        "ESHKOL_TAIL_TRANSFER_ONLY",
        "ESHKOL_TARGET_CPU",
        "ESHKOL_TARGET_FEATURES",
        "ESHKOL_PARALLEL_ENABLE",
        "ESHKOL_PARALLEL_DISABLE",
    };
    for (const char* name : kCodegenEnvironment) {
        const char* value = std::getenv(name);
        hashUpdate(hash, std::string("env:") + name,
                   value ? std::string("=") + value : std::string("unset"));
    }

    const auto stdlib_bc = findBuildArtifact("stdlib.bc");
    const auto stdlib_o = findBuildArtifact("stdlib.o");
    hashUpdate(hash, "stdlib.bc", stdlib_bc.empty() ? "missing" : fileMetadataFingerprint(stdlib_bc));
    hashUpdate(hash, "stdlib.o", stdlib_o.empty() ? "missing" : fileMetadataFingerprint(stdlib_o));

    for (char* path : include_paths) hashUpdate(hash, "include-path", path ? path : "");
    for (char* path : lib_paths) hashUpdate(hash, "lib-path", path ? path : "");
    for (char* lib : linked_libs) hashUpdate(hash, "linked-lib", lib ? lib : "");

    return sha256Hex(hash);
}

// Content-addressed AOT module cache. This is deliberately separate from the
// executable run cache: build systems need a reusable module object, while the
// run cache owns a linked executable. The key reuses the complete source,
// transitive-dependency, compiler, target, option, library, and ABI inputs
// above, so a stale object cannot survive a module or object-layout change.
static std::filesystem::path aotModuleCacheRoot() {
    std::filesystem::path root;
    if (const char* explicit_dir = std::getenv("ESHKOL_AOT_MODULE_CACHE_DIR")) {
        if (*explicit_dir) root = explicit_dir;
    }
    if (root.empty()) {
#ifdef _WIN32
        if (const char* local_app_data = std::getenv("LOCALAPPDATA")) {
            if (*local_app_data) root = std::filesystem::path(local_app_data) /
                                          "eshkol" / "modules";
        }
#else
        if (const char* xdg_cache_home = std::getenv("XDG_CACHE_HOME")) {
            if (*xdg_cache_home) root = std::filesystem::path(xdg_cache_home) /
                                          "eshkol" / "modules";
        }
        if (root.empty()) {
            if (const char* home = std::getenv("HOME")) {
                if (*home) root = std::filesystem::path(home) /
                                      ".cache" / "eshkol" / "modules";
            }
        }
#endif
    }
    // The compiler must never create scratch artifacts under the system temp
    // directories. A relative fallback keeps hermetic test invocations safe.
    if (root.empty()) root = std::filesystem::path(".eshkol-aot-cache") / "modules";
    const std::string text = root.lexically_normal().generic_string();
    if (text == "/tmp" || text.rfind("/tmp/", 0) == 0 ||
        text == "/private/tmp" || text.rfind("/private/tmp/", 0) == 0) {
        eshkol_warn("Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root");
        return {};
    }
    return root;
}

static void aotModuleCacheTrace(const char* event, const std::string& key) {
    const char* enabled = std::getenv("ESHKOL_AOT_MODULE_CACHE_TRACE");
    if (!enabled || enabled[0] == '\0' || std::strcmp(enabled, "0") == 0) {
        return;
    }
    std::fprintf(stderr, "ESH-0089: AOT module cache %s key=%s\n",
                 event ? event : "event", key.c_str());
}

static bool copyNonEmptyFileAtomically(const std::filesystem::path& source,
                                       const std::filesystem::path& destination) {
    std::error_code ec;
    uintmax_t size = 0;
    if (!std::filesystem::is_regular_file(source, ec) ||
        (size = std::filesystem::file_size(source, ec)) == 0 || ec) {
        return false;
    }
    const auto destination_parent = destination.parent_path();
    if (!destination_parent.empty()) {
        std::filesystem::create_directories(destination_parent, ec);
        if (ec) return false;
    }
    const auto process_id =
#ifdef _WIN32
        static_cast<unsigned long long>(_getpid());
#else
        static_cast<unsigned long long>(getpid());
#endif
    const auto temp = destination.string() + ".tmp-" + std::to_string(process_id);
    std::filesystem::remove(temp, ec);
    ec.clear();
    std::filesystem::copy_file(source, temp,
                                std::filesystem::copy_options::overwrite_existing,
                                ec);
    if (ec) return false;
    uintmax_t copied_size = std::filesystem::file_size(temp, ec);
    if (ec || copied_size != size || copied_size == 0) {
        std::filesystem::remove(temp, ec);
        return false;
    }
    std::filesystem::rename(temp, destination, ec);
    if (ec) {
        std::filesystem::remove(temp, ec);
        return false;
    }
    return true;
}

static std::string aotModuleCacheKey(const std::filesystem::path& source_path,
                                     const std::filesystem::path& self_path,
                                     uint8_t no_stdlib,
                                     uint8_t strict_types,
                                     uint8_t unsafe_mode,
                                     int opt_level,
                                     const char* target_triple,
                                     const std::vector<char*>& linked_libs,
                                     const std::vector<char*>& lib_paths,
                                     const std::vector<char*>& include_paths,
                                     LLVMModuleRef generated_module) {
    // IR is already generated before this lookup. Include its full semantics:
    // the executable-cache inputs alone omit library mode, embedded stdlib
    // identity, and other choices that change the compiled module. A separate
    // schema also prevents reuse of entries made with the incomplete old key.
    char* ir = LLVMPrintModuleToString(generated_module);
    if (!ir) return {};
    llvm::SHA256 hash;
    hashUpdate(hash, "schema", "eshkol-aot-module-cache-v3-generated-ir");
    hashUpdate(hash, "input-key",
               makeJitRunCacheKey(source_path, self_path, no_stdlib, strict_types,
                                  unsafe_mode, opt_level, target_triple,
                                  linked_libs, lib_paths, include_paths));
    // The IR is the final field; hash it directly without another large copy.
    hash.update(llvm::StringRef(ir));
    LLVMDisposeMessage(ir);
    return sha256Hex(hash);
}

// `-r` runs a single file through the persistent AOT cache for speed. That is
// only semantically equivalent to true in-process JIT execution when the
// program does NOT need the live JIT at runtime. `eval`/`compile` resolve their
// argument by spinning up a ReplJITContext via the eval bridge, which is only
// linked into eshkol-run itself — never into a cached standalone AOT binary. So
// a program that calls eval/compile must bypass the cache and fall through to
// the in-process ReplJITContext path. Detect those builtins with a whole-word
// scan (false positives merely forfeit the cache; correctness is preserved).
bool sourceRequiresInProcessJit(const std::string& source) {
    auto is_ident_char = [](unsigned char c) -> bool {
        // R7RS/Eshkol identifier characters that can neighbour a builtin name.
        return std::isalnum(c) || std::strchr("-_?!*/+<>=.:$%&~^@", c) != nullptr;
    };
    static const char* kJitBuiltins[] = {"eval", "compile"};
    for (const char* needle : kJitBuiltins) {
        const size_t nlen = std::strlen(needle);
        size_t pos = 0;
        while ((pos = source.find(needle, pos)) != std::string::npos) {
            const bool left_ok =
                (pos == 0) || !is_ident_char((unsigned char)source[pos - 1]);
            const size_t after = pos + nlen;
            const bool right_ok =
                (after >= source.size()) || !is_ident_char((unsigned char)source[after]);
            if (left_ok && right_ok) {
                return true;
            }
            pos = after;
        }
    }
    return false;
}

// A persistent run-cache AOT binary is a normal dynamically-linked executable:
// it needs its whole shared-library closure (libLLVM, libstdc++/libc++, zlib,
// libffi, …) at exec time. On systems where those libraries live OUTSIDE the
// default loader search path — Nix (/nix/store), Homebrew, custom prefixes — the
// child dies with "libX.so.NN: cannot open shared object file". eshkol-run itself
// has ALREADY resolved that exact closure (it links the same way), so the robust,
// platform-independent fix is to hand the child the directories the PARENT
// actually loaded its libraries from, rather than guessing per-library.
//
// We seed from the build-time LLVM -L dirs, then add every directory the running
// process has a shared library mapped from (/proc/self/maps on Linux, the dyld
// image list on macOS). Prepended to the platform loader var for any child we
// spawn (the run-cache binary).
static void ensureChildLibrarySearchPath() {
    static bool done = false;
    if (done) return;
    done = true;

    std::vector<std::string> order;          // preserve insertion order
    std::set<std::string> seen;
    auto add_dir = [&](std::string d) {
        if (d.empty()) return;
        while (d.size() > 1 && d.back() == '/') d.pop_back();
        if (seen.insert(d).second) order.push_back(d);
    };

    // 1) LLVM lib dirs from the build-time link args.
    {
        const std::string link_args = ESHKOL_HOST_LLVM_LINK_ARGS;
        size_t pos = 0;
        while (pos <= link_args.size()) {
            size_t semi = link_args.find(';', pos);
            std::string tok = link_args.substr(
                pos, semi == std::string::npos ? std::string::npos : semi - pos);
            if (tok.rfind("-L", 0) == 0 && tok.size() > 2) add_dir(tok.substr(2));
            if (semi == std::string::npos) break;
            pos = semi + 1;
        }
    }

    // 2) Every directory the parent process actually loaded a library from.
#if defined(__linux__)
    {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            size_t slash = line.find('/');
            if (slash == std::string::npos) continue;
            std::string path = line.substr(slash);
            if (path.find(".so") == std::string::npos) continue;
            size_t last = path.find_last_of('/');
            if (last != std::string::npos && last > 0) add_dir(path.substr(0, last));
        }
    }
#elif defined(__APPLE__)
    {
        uint32_t n = _dyld_image_count();
        for (uint32_t i = 0; i < n; i++) {
            const char* nm = _dyld_get_image_name(i);
            if (!nm) continue;
            std::string p(nm);
            if (p.find(".dylib") == std::string::npos) continue;
            size_t last = p.find_last_of('/');
            if (last != std::string::npos && last > 0) add_dir(p.substr(0, last));
        }
    }
#endif

    if (order.empty()) return;

#if defined(__APPLE__)
    const char* var = "DYLD_LIBRARY_PATH";
    const char sep = ':';
#elif defined(_WIN32)
    const char* var = "PATH";
    const char sep = ';';
#else
    const char* var = "LD_LIBRARY_PATH";
    const char sep = ':';
#endif
    std::string combined;
    for (const auto& d : order) {
        if (!combined.empty()) combined += sep;
        combined += d;
    }
    if (const char* existing = std::getenv(var)) {
        if (existing[0] != '\0') { combined += sep; combined += existing; }
    }
#if defined(_WIN32)
    _putenv_s(var, combined.c_str());
#else
    setenv(var, combined.c_str(), 1);
#endif
}

std::optional<int> tryRunFromPersistentJitCache(const char*& bypass_reason,
                                                unsigned timeout,
                                                const char* argv0,
                                                const std::string& filepath,
                                                uint8_t no_stdlib,
                                                uint8_t strict_types,
                                                uint8_t unsafe_mode,
                                                int opt_level,
                                                const char* target_triple,
                                                const std::vector<char*>& linked_libs,
                                                const std::vector<char*>& lib_paths,
                                                const std::vector<char*>& include_paths) {
    if (envFlagDisabled("ESHKOL_JIT_CACHE")) {
        bypass_reason = "disabled";
        jitCacheTrace("bypass", bypass_reason);
        return std::nullopt;
    }
    // Ensure any cached/freshly-built run binary we exec can find libLLVM.
    ensureChildLibrarySearchPath();

    std::filesystem::path source_path(filepath);
    std::error_code ec;
    if (!std::filesystem::exists(source_path, ec) || !std::filesystem::is_regular_file(source_path, ec)) {
        return std::nullopt;
    }

    // Programs that use eval/compile need the in-process JIT bridge, which a
    // cached standalone AOT binary does not have. Bypass the cache so `-r`
    // honours its "interpret without compiling" contract for them.
    if (sourceRequiresInProcessJit(readFileBytes(source_path))) {
        bypass_reason = "needs-in-process-jit";
        jitCacheTrace("bypass", bypass_reason);
        return std::nullopt;
    }

    auto self_path = resolveSelfPath(argv0);
    if (self_path.empty() || !std::filesystem::exists(self_path, ec)) {
        bypass_reason = "self-not-found";
        jitCacheTrace("bypass", bypass_reason);
        return std::nullopt;
    }

    const auto cache_dir = jitCacheRoot();
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        bypass_reason = "mkdir-failed";
        jitCacheTrace("bypass", bypass_reason);
        return std::nullopt;
    }

    const std::string key = makeJitRunCacheKey(source_path, self_path, no_stdlib,
                                              strict_types, unsafe_mode, opt_level,
                                              target_triple, linked_libs, lib_paths,
                                              include_paths);
    const auto cached_binary =
        cache_dir / ("run-" + key + std::string(ESHKOL_HOST_EXECUTABLE_SUFFIX));

    const auto run_native = [&]() {
        const auto start = timing::Clock::now();
        const int status = eshkol::pkg::run_subprocess({cached_binary.string()});
        timing::report("native-run", start);
        return status;
    };
    if (std::filesystem::exists(cached_binary, ec)) {
        jitCacheTrace("hit", key);
        return run_native();
    }

    jitCacheTrace("miss", key);
    pruneJitCache(cache_dir);

    static std::atomic<uint64_t> temp_sequence{0};
    const auto stamp = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
    const auto process_id = static_cast<uint64_t>(_getpid());
#else
    const auto process_id = static_cast<uint64_t>(getpid());
#endif
    const auto sequence = temp_sequence.fetch_add(1, std::memory_order_relaxed);
    // Keep the native executable suffix at the very end of the temporary
    // filename.  The AOT output normalizer appends the host suffix whenever
    // the requested output does not already end in it.  On Windows, placing
    // `.tmp-<stamp>` after `.exe` therefore caused the compiler to create
    // `run-<key>.exe.tmp-<stamp>.exe` while the cache publisher still tried
    // to rename `run-<key>.exe.tmp-<stamp>`, forcing every cold packaged run
    // through the in-process fallback.  POSIX has an empty executable suffix,
    // so this preserves its established suffix-free temporary convention.
    const auto temp_binary = cache_dir /
        (cached_binary.stem().string() + ".tmp-" +
         std::to_string(process_id) + "-" + stamp + "-" +
         std::to_string(sequence) +
         cached_binary.extension().string());
    auto temp_object = eshkol::platform::with_executable_suffix(temp_binary);
    temp_object += ".tmp.o";

    const auto remove_temp_object = [&temp_object]() {
        std::error_code cleanup_ec;
        std::filesystem::remove(temp_object, cleanup_ec);
    };

    std::vector<std::string> compile_args;
    compile_args.push_back(self_path.string());
    if (timing::format != timing::Format::off)
        compile_args.emplace_back(timing::format == timing::Format::json
                                      ? "--time-phases=json" : "--time-phases");
    if (no_stdlib) compile_args.emplace_back("-n");
    if (strict_types) compile_args.emplace_back("--strict-types");
    if (unsafe_mode) compile_args.emplace_back("--unsafe");
    // Forward opt_level unconditionally (including -O0): the child build runs
    // with `-o`, which defaults to -O2 when -O is omitted, silently overriding
    // both the -r default (-O0) and an explicit `-r -O0` invocation.
    compile_args.emplace_back("-O");
    compile_args.push_back(std::to_string(opt_level));
    if (target_triple && *target_triple) {
        compile_args.emplace_back("--target");
        compile_args.emplace_back(target_triple);
    }
    for (char* path : include_paths) {
        compile_args.emplace_back("-I");
        compile_args.emplace_back(path ? path : "");
    }
    for (char* path : lib_paths) {
        compile_args.emplace_back("-L");
        compile_args.emplace_back(path ? path : "");
    }
    for (char* lib : linked_libs) {
        compile_args.emplace_back("-l");
        compile_args.emplace_back(lib ? lib : "");
    }
    compile_args.push_back(source_path.string());
    compile_args.emplace_back("-o");
    compile_args.push_back(temp_binary.string());

    // Bound the cached-binary build. The child runs the full AOT compile +
    // native link; if it hangs (the child bounds its own link too, but this is
    // belt-and-suspenders for any other stall), the parent's bounded wait kills
    // it and — because the failing stage is then ambiguous — falls back to the
    // interpreter rather than wedging the whole `-r` invocation (see the
    // SUBPROCESS_TIMEOUT branch below).
    //
    // Ask the child to report a LINK failure with a distinct exit sentinel so we
    // can tell "the standalone binary could not link a native symbol" (fatal;
    // the in-process JIT would mask it by running with eshkol-run's own native
    // closure) apart from "the program failed to compile" (fall back so the JIT
    // re-diagnoses it, e.g. the named undefined-function runtime error). See
    // kCacheBuildLinkFailureExit. Scoped to the child spawn and cleared after.
#if defined(_WIN32)
    _putenv_s(kCacheBuildEnvVar, "1");
#else
    ::setenv(kCacheBuildEnvVar, "1", 1);
#endif
    const auto build_start = timing::Clock::now();
    int compile_status = eshkol::pkg::run_subprocess(compile_args, nullptr, timeout);
    timing::report("cache-build", build_start);
#if defined(_WIN32)
    _putenv_s(kCacheBuildEnvVar, "");
#else
    ::unsetenv(kCacheBuildEnvVar);
#endif
    // The child compiler normally removes this linker input itself, but a
    // concurrent cold-cache stress exposed persistent `.tmp.o` sidecars.
    // The parent owns the cache transaction and therefore performs a final,
    // idempotent cleanup after the child has exited on every outcome.
    remove_temp_object();
    if (compile_status == kCacheBuildLinkFailureExit) {
        // Trust-critical (transitive-FFI-link audit): the child's CODEGEN
        // succeeded but the native LINK failed — the produced program references
        // symbols that do not resolve standalone. Falling back to the in-process
        // interpreter here would run a semantically reduced program (one whose
        // omitted native symbols happen to resolve inside eshkol-run itself) and
        // exit 0, certifying a build that never linked. The child already
        // streamed the linker diagnostic to this process's stderr; surface a
        // terminal error and exit nonzero. A LINK failure under -r is FATAL and
        // never runs the reduced program.
        std::filesystem::remove(temp_binary, ec);
        jitCacheTrace("link-failed", key);
        eshkol_error("-r: native link of '%s' failed; refusing to fall back to "
                     "a reduced in-process run. See the linker diagnostics above.",
                     filepath.c_str());
        return 1;
    }
    if (compile_status == kCacheBuildDiagnosticRejectExit) {
        // The child's artifact-emission gate rejected the program: a compilation
        // stage reported an error diagnostic. The child already streamed those
        // diagnostics to this process's stderr, so the user has the reason. Do
        // not fall back — the in-process JIT would be re-compiling a program
        // already known to be bad, and its only possible outcomes are to repeat
        // the failure, to crash, or (worse) to run it under a milder
        // configuration. Exit nonzero, having produced nothing and run nothing.
        std::filesystem::remove(temp_binary, ec);
        jitCacheTrace("diagnostic-rejected", key);
        return 1;
    }
    if (compile_status == eshkol::pkg::SUBPROCESS_TIMEOUT) {
        // The parent's bounded wait killed a hung child. The failing stage is
        // ambiguous (codegen vs link), so keep the historical anti-hang
        // behaviour: fall back to the in-process interpreter rather than wedging
        // the whole `-r` invocation. (A LINK-stage timeout the child detected
        // itself arrives as kCacheBuildLinkFailureExit above and is fatal.)
        std::filesystem::remove(temp_binary, ec);
        bypass_reason = "compile-timeout";
        jitCacheTrace(bypass_reason, std::to_string(timeout));
        return std::nullopt;
    }
    if (compile_status != 0) {
        // A CODEGEN/compile failure (not a link failure). The in-process JIT
        // shares this failure, so fall back and let it reproduce the error with
        // its richer runtime diagnostic (e.g. the "called undefined function
        // 'x' (forward-referenced but never defined)" named error — a hard-won
        // contract) and its own nonzero exit. This path does NOT mask: a program
        // that fails to compile also fails in the JIT, so no false certification
        // results, and the caller's in-process run still exits nonzero.
        std::filesystem::remove(temp_binary, ec);
        bypass_reason = "compile-failed";
        jitCacheTrace(bypass_reason, std::to_string(compile_status));
        return std::nullopt;
    }

    std::error_code temp_ec;
    if (!std::filesystem::is_regular_file(temp_binary, temp_ec) || temp_ec) {
        std::filesystem::remove(temp_binary, ec);
        bypass_reason = "store-failed";
        jitCacheTrace(bypass_reason, key);
        return std::nullopt;
    }

    std::filesystem::rename(temp_binary, cached_binary, ec);
    if (ec) {
        // Windows rename does not replace an existing target.  If another
        // process published the immutable content-addressed entry while this
        // process compiled, keep the winner and discard only our temporary;
        // deleting the winner here creates a destructive publication race.
        std::error_code winner_ec;
        if (std::filesystem::is_regular_file(cached_binary, winner_ec) &&
            !winner_ec) {
            std::filesystem::remove(temp_binary, temp_ec);
            jitCacheTrace("hit", key);
            return run_native();
        }
    }
    if (ec) {
        std::filesystem::remove(temp_binary, ec);
        bypass_reason = "store-failed";
        jitCacheTrace(bypass_reason, key);
        return std::nullopt;
    }

    jitCacheTrace("store", key);
    return run_native();
}

} // namespace

