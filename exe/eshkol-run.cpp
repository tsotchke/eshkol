#include <iostream>
#include <cstdio>
#include <new>
/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#ifdef ESHKOL_SELF_HOSTED_INCREMENTAL
#include <eshkol/frontend/incrementalize.h>
#endif
#ifdef ESHKOL_SELF_HOSTED_SCALAR_LOWERING
#include <eshkol/frontend/scalar_lowering.h>
#endif
#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/logger.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/resource_limits.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/execution_profile.h>
#include <eshkol/core/stdlib_partition.h>
#include <eshkol/backend/vm.h>
#include <eshkol/build_config.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/module_resolver.h>
#include <eshkol/backend/debug_artifact.h>
#include <eshkol/stdlib_identity.h>
#include <eshkol/strict_source_identity.h>
#include <eshkol/frontend/ownership.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_lower_vm.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/pkg/subprocess.h>

#include <eshkol/llvm_backend.h>
#include <eshkol/module_visibility.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/syntax_datum.h>
#include "../lib/repl/repl_jit.h"
#include "../lib/frontend/library_registry.h"

#include <llvm/Config/llvm-config.h>
#include <llvm/BinaryFormat/Magic.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Object/SymbolicFile.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/Errc.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/SHA256.h>
#include <llvm-c/Core.h>
#include <eshkol/backend/builder_specialize.h>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifndef _WIN32
#include <getopt.h>
#endif
#include <errno.h>
#include <filesystem>
#include <eshkol/backend/link_probe.h>
#include <eshkol/driver_output_ownership.h>

#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <set>
#include <map>
#if defined(__APPLE__)
#include <mach-o/dyld.h>  // _dyld_image_count/_dyld_get_image_name — child lib search path
#endif
#include <algorithm>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <deque>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <optional>
#ifdef _WIN32
#include <process.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

static constexpr char eshkol_path_separator =
#ifdef _WIN32
    ';';
#else
    ':';
#endif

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

std::optional<int> tryRunFromPersistentJitCache(const char* argv0,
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
        jitCacheTrace("bypass", "disabled");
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
        jitCacheTrace("bypass", "needs-in-process-jit");
        return std::nullopt;
    }

    auto self_path = resolveSelfPath(argv0);
    if (self_path.empty() || !std::filesystem::exists(self_path, ec)) {
        jitCacheTrace("bypass", "self-not-found");
        return std::nullopt;
    }

    const auto cache_dir = jitCacheRoot();
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        jitCacheTrace("bypass", "mkdir-failed");
        return std::nullopt;
    }

    const std::string key = makeJitRunCacheKey(source_path, self_path, no_stdlib,
                                              strict_types, unsafe_mode, opt_level,
                                              target_triple, linked_libs, lib_paths,
                                              include_paths);
    const auto cached_binary =
        cache_dir / ("run-" + key + std::string(ESHKOL_HOST_EXECUTABLE_SUFFIX));

    if (std::filesystem::exists(cached_binary, ec)) {
        jitCacheTrace("hit", key);
        return eshkol::pkg::run_subprocess({cached_binary.string()});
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
    int compile_status = eshkol::pkg::run_subprocess(
        compile_args, nullptr, link_subprocess_timeout_seconds());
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
        jitCacheTrace("compile-timeout", std::to_string(link_subprocess_timeout_seconds()));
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
        jitCacheTrace("compile-failed", std::to_string(compile_status));
        return std::nullopt;
    }

    std::error_code temp_ec;
    if (!std::filesystem::is_regular_file(temp_binary, temp_ec) || temp_ec) {
        std::filesystem::remove(temp_binary, ec);
        jitCacheTrace("store-failed", key);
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
            return eshkol::pkg::run_subprocess({cached_binary.string()});
        }
    }
    if (ec) {
        std::filesystem::remove(temp_binary, ec);
        jitCacheTrace("store-failed", key);
        return std::nullopt;
    }

    jitCacheTrace("store", key);
    return eshkol::pkg::run_subprocess({cached_binary.string()});
}

} // namespace

#ifdef _WIN32
enum {
    no_argument = 0,
    required_argument = 1,
    optional_argument = 2
};

struct option {
    const char* name;
    int has_arg;
    int* flag;
    int val;
};

char* optarg = nullptr;
int optind = 1;
int opterr = 1;
int optopt = 0;

static const char* g_short_option_cursor = nullptr;
static int g_non_option_count = 0;

static int getopt_long(int argc, char** argv, const char* shortopts,
                       const struct option* longopts, int* longindex) {
    optarg = nullptr;

    if (optind <= 1 && !g_short_option_cursor) {
        g_non_option_count = 0;
    }

    if (g_short_option_cursor && *g_short_option_cursor == '\0') {
        g_short_option_cursor = nullptr;
    }

    while (!g_short_option_cursor) {
        if (optind >= argc - g_non_option_count) {
            return -1;
        }

        const char* current = argv[optind];
        if (std::strcmp(current, "--") == 0) {
            ++optind;
            return -1;
        }

        if (current[0] != '-' || current[1] == '\0') {
            char* positional = argv[optind];
            for (int i = optind; i < argc - 1; ++i) {
                argv[i] = argv[i + 1];
            }
            argv[argc - 1] = positional;
            ++g_non_option_count;
            continue;
        }

        if (current[1] == '-') {
            const char* option_name = current + 2;
            const char* option_value = std::strchr(option_name, '=');
            std::string name = option_value
                ? std::string(option_name, option_value - option_name)
                : std::string(option_name);

            for (int i = 0; longopts[i].name; ++i) {
                if (name == longopts[i].name) {
                    if (longindex) {
                        *longindex = i;
                    }

                    if (longopts[i].has_arg == required_argument) {
                        if (option_value) {
                            optarg = const_cast<char*>(option_value + 1);
                        } else if (optind + 1 < argc) {
                            optarg = argv[++optind];
                        } else {
                            if (opterr) {
                                std::fprintf(stderr, "Option '--%s' requires an argument\n", name.c_str());
                            }
                            ++optind;
                            return '?';
                        }
                    } else if (option_value) {
                        if (opterr) {
                            std::fprintf(stderr, "Option '--%s' does not take an argument\n", name.c_str());
                        }
                        ++optind;
                        return '?';
                    }

                    ++optind;
                    if (longopts[i].flag) {
                        *longopts[i].flag = longopts[i].val;
                        return 0;
                    }
                    return longopts[i].val;
                }
            }

            if (opterr) {
                std::fprintf(stderr, "Unknown option: --%s\n", name.c_str());
            }
            ++optind;
            return '?';
        }

        g_short_option_cursor = current + 1;
    }

    const char opt = *g_short_option_cursor++;
    const char* spec = std::strchr(shortopts, opt);
    if (!spec) {
        optopt = opt;
        if (*g_short_option_cursor == '\0') {
            g_short_option_cursor = nullptr;
            ++optind;
        }
        if (opterr) {
            std::fprintf(stderr, "Unknown option: -%c\n", opt);
        }
        return '?';
    }

    if (spec[1] == ':') {
        if (*g_short_option_cursor != '\0') {
            optarg = const_cast<char*>(g_short_option_cursor);
        } else if (optind + 1 < argc) {
            optarg = argv[++optind];
        } else {
            optopt = opt;
            if (opterr) {
                std::fprintf(stderr, "Option '-%c' requires an argument\n", opt);
            }
            g_short_option_cursor = nullptr;
            ++optind;
            return '?';
        }

        g_short_option_cursor = nullptr;
        ++optind;
        return opt;
    }

    if (*g_short_option_cursor == '\0') {
        g_short_option_cursor = nullptr;
        ++optind;
    }

    return opt;
}
#endif

static struct option long_options[] = {
    {"help", no_argument, nullptr, 'h'},
    {"debug", no_argument, nullptr, 'd'},
    {"dump-ast", no_argument, nullptr, 'a'},
    {"dump-ir", no_argument, nullptr, 'i'},
    {"output", required_argument, nullptr, 'o'},
    {"compile-only", no_argument, nullptr, 'c'},
    {"emit-object", no_argument, nullptr, 259},
    {"emit-depfile", required_argument, nullptr, 265},
    {"shared-lib", no_argument, nullptr, 's'},
    {"wasm", no_argument, nullptr, 'w'},
    {"lib", required_argument, nullptr, 'l'},
    {"lib-path", required_argument, nullptr, 'L'},
    {"no-stdlib", no_argument, nullptr, 'n'},
    {"eval", required_argument, nullptr, 'e'},
    {"run", no_argument, nullptr, 'r'},
    {"strict-types", no_argument, nullptr, 256},
    {"unsafe", no_argument, nullptr, 257},
    {"version", no_argument, nullptr, 258},
    {"debug-info", no_argument, nullptr, 'g'},
    {"optimize", required_argument, nullptr, 'O'},
    {"emit-eskb", required_argument, nullptr, 'B'},
    {"profile", required_argument, nullptr, 260},
    {"target", required_argument, nullptr, 261},
    {"require-vm-entry", required_argument, nullptr, 262},
    {"require-vm-entry-zero-arg", required_argument, nullptr, 263},
    {"features", no_argument, nullptr, 264},
    {"abi-fingerprint", no_argument, nullptr, 266},
    {"embed-stdlib-identity", required_argument, nullptr, 267},
    {"strict-resources", no_argument, nullptr, 268},
    {"types", required_argument, nullptr, 269},
    /* The one documented input-size cap and the code-nesting budget, shared
     * with the bytecode VM and both readers (inc/eshkol/core/reader_limits.h).
     * Data nesting has no limit and none is configurable. */
    {"max-source-bytes", required_argument, nullptr, 270},
    {"specialize-known-procs", no_argument, nullptr, 272},
    {"lto", optional_argument, nullptr, 273},
    {"dump-hir", no_argument, nullptr, 274},
    {"hir-verify", no_argument, nullptr, 275},
    {"hir-lower-ll", required_argument, nullptr, 276},
    {"hir-lower-eskb", required_argument, nullptr, 277},
    {"max-pass-depth", required_argument, nullptr, 271},
    {0, 0, 0, 0}
};

// Set to track imported files (prevent circular imports)
static std::set<std::string> imported_files;

// Set to track pre-compiled modules (when linking with .o files like stdlib.o)
// When a module is in this set, process_requires() will skip loading it
static bool using_precompiled_stdlib = false;

// ===== MODULE DEPENDENCY RESOLVER =====
// Provides cycle detection and topological sorting for module loading

class ModuleDependencyResolver {
public:
    // Module states for cycle detection (DFS coloring)
    enum class ModuleState { UNVISITED, VISITING, VISITED };

    // Add a module and its dependencies
    void addModule(const std::string& module_name, const std::vector<std::string>& dependencies) {
        if (dependency_graph.find(module_name) == dependency_graph.end()) {
            dependency_graph[module_name] = dependencies;
            module_states[module_name] = ModuleState::UNVISITED;
        }
    }

    // Check for cycles and return topologically sorted module order
    // Returns empty vector if cycle detected
    std::vector<std::string> resolve() {
        std::vector<std::string> sorted_modules;
        std::vector<std::string> cycle_path;

        for (const auto& [module_name, _] : dependency_graph) {
            if (module_states[module_name] == ModuleState::UNVISITED) {
                if (!dfs(module_name, sorted_modules, cycle_path)) {
                    // Cycle detected
                    std::string cycle_str = formatCycle(cycle_path);
                    eshkol_error("Circular dependency detected: %s", cycle_str.c_str());
                    return {};
                }
            }
        }

        // Reverse for topological order (dependencies first)
        std::reverse(sorted_modules.begin(), sorted_modules.end());
        return sorted_modules;
    }

    // Clear the resolver state
    void clear() {
        dependency_graph.clear();
        module_states.clear();
    }

private:
    std::map<std::string, std::vector<std::string>> dependency_graph;
    std::map<std::string, ModuleState> module_states;

    // DFS with cycle detection
    bool dfs(const std::string& module, std::vector<std::string>& sorted,
             std::vector<std::string>& path) {
        module_states[module] = ModuleState::VISITING;
        path.push_back(module);

        auto it = dependency_graph.find(module);
        if (it != dependency_graph.end()) {
            for (const auto& dep : it->second) {
                // Ensure dependency is in the graph
                if (dependency_graph.find(dep) == dependency_graph.end()) {
                    dependency_graph[dep] = {};
                    module_states[dep] = ModuleState::UNVISITED;
                }

                if (module_states[dep] == ModuleState::VISITING) {
                    // Cycle detected - add the closing node
                    path.push_back(dep);
                    return false;
                }

                if (module_states[dep] == ModuleState::UNVISITED) {
                    if (!dfs(dep, sorted, path)) {
                        return false;
                    }
                }
            }
        }

        module_states[module] = ModuleState::VISITED;
        sorted.push_back(module);
        path.pop_back();
        return true;
    }

    std::string formatCycle(const std::vector<std::string>& path) {
        if (path.empty()) return "(empty)";

        std::string result;
        // Find where cycle starts (last element appears earlier)
        size_t cycle_start = 0;
        for (size_t i = 0; i < path.size() - 1; i++) {
            if (path[i] == path.back()) {
                cycle_start = i;
                break;
            }
        }

        for (size_t i = cycle_start; i < path.size(); i++) {
            if (i > cycle_start) result += " -> ";
            result += path[i];
        }
        return result;
    }
};

// Global module resolver instance
static ModuleDependencyResolver g_module_resolver;

// Set of modules currently being loaded (for cycle detection during recursive require)
static std::set<std::string> g_loading_modules;

// ===== END MODULE DEPENDENCY RESOLVER =====

// ===== MODULE SYMBOL TABLE =====
// Tracks symbol visibility (exports) per module

class ModuleSymbolTable {
public:
    // Register a module's exported symbols
    void registerModuleExports(const std::string& module_name, const std::set<std::string>& exports) {
        module_exports[module_name] = exports;
    }

    std::set<std::string> exportsFor(const std::string& module_name) const {
        auto it = module_exports.find(module_name);
        if (it == module_exports.end()) {
            return {};
        }
        return it->second;
    }

    // Get the private (mangled) name for a symbol
    static std::string getPrivateName(const std::string& module_name, const std::string& symbol) {
        // Convert module name to safe identifier: test.modules.mod_a -> __test_modules_mod_a__
        std::string mangled = "__";
        for (char c : module_name) {
            mangled += (c == '.') ? '_' : c;
        }
        mangled += "__";
        mangled += symbol;
        return mangled;
    }

    // Clear all tracked modules
    void clear() {
        module_exports.clear();
    }

    // Debug: print all registered exports
    void dump() const {
        for (const auto& [module, exports] : module_exports) {
            std::string exp_str;
            for (const auto& e : exports) {
                if (!exp_str.empty()) exp_str += ", ";
                exp_str += e;
            }
            eshkol_debug("Module '%s' exports: [%s]", module.c_str(), exp_str.c_str());
        }
    }

private:
    std::map<std::string, std::set<std::string>> module_exports;
};

// Global symbol table instance
static ModuleSymbolTable g_symbol_table;

// ===== END MODULE SYMBOL TABLE =====

// A resource contract is trusted only for the exact stock SDK module source
// reviewed for it (inc/eshkol/strict_resource_contracts.h). Export names alone
// are not a contract: an edited module could keep its surface while changing
// acquisition/close behavior.
namespace sr = eshkol::strict_resources;
static eshkol::ResourceContracts g_resource_contracts;
static std::map<std::string, const sr::ModuleContract*> g_verified_resource_modules;
static bool g_verified_stdlib_artifact_identity = false;
// Identity-verified stdlib definitions of operations that have a builtin
// handle contract (for-each, map, ...): the stdlib body is the reviewed one.
static const std::set<std::string> kStrictStdlibScalarPrimitives = {
    "inexact->exact", "make-rational"
};
static size_t g_module_ast_prefix_count = 0;
static bool g_capture_strict_source_identity = false;
static std::map<std::string, std::string> g_strict_source_identities;
static bool g_strict_source_identity_conflict = false;

static std::string strictSourceDigest(const std::string& bytes) {
    llvm::SHA256 hash;
    hash.update(llvm::StringRef(bytes.data(), bytes.size()));
    return sha256Hex(hash);
}

static void recordStrictSourceIdentity(const std::filesystem::path& path) {
    if (!g_capture_strict_source_identity) return;
    std::error_code ec;
    const std::string canonical = std::filesystem::weakly_canonical(path, ec).string();
    const std::string key = canonical.empty() ? path.string() : canonical;
    const std::string bytes = readFileBytes(path);
    const std::string digest = strictSourceDigest(bytes);
    if (!eshkol::strict_source_identity::remember(g_strict_source_identities, key, digest))
        g_strict_source_identity_conflict = true;
}

static void recordStrictSourceIdentityBytes(const std::filesystem::path& path,
                                            const std::string& bytes) {
    if (!g_capture_strict_source_identity) return;
    std::error_code ec;
    const std::string canonical = std::filesystem::weakly_canonical(path, ec).string();
    const std::string key = canonical.empty() ? path.string() : canonical;
    const std::string digest = strictSourceDigest(bytes);
    if (!eshkol::strict_source_identity::remember(g_strict_source_identities, key, digest))
        g_strict_source_identity_conflict = true;
}

static bool strictSourceIdentitiesUnchanged(std::string* changed_path = nullptr) {
    if (g_strict_source_identity_conflict) {
        if (changed_path) *changed_path = "source parsed with multiple contents";
        return false;
    }
    return eshkol::strict_source_identity::unchanged(g_strict_source_identities,
        [](const std::string& path) { return strictSourceDigest(readFileBytes(path)); },
        changed_path);
}

static bool hasVerifiedResourceModuleIdentity(const sr::ModuleContract& contract,
                                              const std::string& module_path,
                                              const std::set<std::string>& exports) {
    std::set<std::string> names;
    for (size_t i = 0; i < contract.count; ++i) names.insert(contract.contracts[i].name);
    if (exports != names) return false;
    if (g_capture_strict_source_identity) {
        std::error_code ec;
        const std::string canonical = std::filesystem::weakly_canonical(module_path, ec).string();
        const std::string key = canonical.empty() ? module_path : canonical;
        auto parsed_source = g_strict_source_identities.find(key);
        return parsed_source != g_strict_source_identities.end() &&
               parsed_source->second == contract.sha256;
    }
    const std::string bytes = readFileBytes(module_path);
    if (bytes.empty()) return false;
    llvm::SHA256 hash;
    hash.update(llvm::StringRef(bytes.data(), bytes.size()));
    return sha256Hex(hash) == contract.sha256;
}

// Returns the module's contract when its source matches the reviewed pin.
// A module that has a contract but does not match is recorded as untrusted;
// the strict profile then refuses the program instead of guessing.
static const sr::ModuleContract* recordResourceModuleIdentity(const std::string& module_name,
                                                              const std::string& module_path,
                                                              const std::set<std::string>& exports) {
    const sr::ModuleContract* contract = sr::findModuleContract(module_name.c_str());
    if (!contract) return nullptr;
    if (hasVerifiedResourceModuleIdentity(*contract, module_path, exports)) {
        g_verified_resource_modules[module_name] = contract;
        g_resource_contracts.untrusted_modules.erase(module_name);
        return contract;
    }
    g_verified_resource_modules.erase(module_name);
    g_resource_contracts.untrusted_modules.insert(module_name);
    return nullptr;
}

// A precompiled object can execute a body different from the parsed
// declarations, so source identity cannot authenticate its runtime effects.
static void recordOpaqueResourceModule(const std::string& module_name) {
    if (!sr::findModuleContract(module_name.c_str())) return;
    g_verified_resource_modules.erase(module_name);
    g_resource_contracts.untrusted_modules.insert(module_name);
}

static void recordTrustedResourceDefinitions(const std::vector<eshkol_ast_t>& module_asts,
                                             const sr::ModuleContract& contract) {
    for (const auto& ast : module_asts) {
        if (ast.type != ESHKOL_OP || ast.operation.op != ESHKOL_DEFINE_OP ||
            !ast.operation.define_op.name) continue;
        const sr::Contract* entry = sr::findContract(contract.contracts, contract.count,
                                                     ast.operation.define_op.name);
        if (entry) g_resource_contracts.definitions[ast.operation.define_op.name] = entry;
    }
}

static void recordVerifiedStdlibScalarPrimitives(
    const std::vector<eshkol_ast_t>& module_asts) {
    if (!g_verified_stdlib_artifact_identity) return;
    for (const auto& ast : module_asts) {
        if (ast.type != ESHKOL_OP) continue;
        const char* name = nullptr;
        if (ast.operation.op == ESHKOL_DEFINE_OP)
            name = ast.operation.define_op.name;
        else if (ast.operation.op == ESHKOL_EXTERN_OP)
            name = ast.operation.extern_op.name;
        if (name && kStrictStdlibScalarPrimitives.count(name))
            g_resource_contracts.scalar_primitives.insert(name);
        if (const sr::Contract* contract = sr::findBuiltinContract(name))
            g_resource_contracts.stdlib_contracts[name] = contract;
    }
}

static bool checkStrictOwnership(const std::vector<eshkol_ast_t>& forms) {
    auto errors = eshkol::checkOwnership(forms, &g_resource_contracts);
    if (!errors.empty()) eshkol_error("Ownership analysis failed:");
    for (const auto& error : errors) eshkol_error("%s", error.c_str());
    return errors.empty();
}

// ===== ESCAPE ANALYSIS =====
// Compile-time tracking of value flow for allocation decisions

class EscapeAnalyzer {
public:
    // Escape classification - determines allocation strategy
    enum class EscapeKind {
        NO_ESCAPE,      // Value stays in scope → Stack allocation
        RETURN_ESCAPE,  // Value returned from function → Caller's region
        CLOSURE_ESCAPE, // Value captured by closure → Shared (ref-counted)
        GLOBAL_ESCAPE   // Value stored in global/mutable → Shared (ref-counted)
    };

    // Allocation strategy based on escape analysis
    enum class AllocationStrategy {
        STACK,          // Fast bump-pointer, freed on scope exit
        REGION,         // Arena allocation, freed with region
        SHARED          // Reference-counted, freed when count hits zero
    };

    // Node in the escape graph representing a value
    struct EscapeNode {
        std::string name;           // Variable/value name (for debugging)
        EscapeKind escape_kind;     // Current escape classification
        AllocationStrategy strategy;// Determined allocation strategy
        std::set<std::string> flows_to;  // Values this flows into
        std::set<std::string> flows_from;// Values that flow into this
        bool is_return_value;       // Is this a return value?
        bool is_closure_captured;   // Captured by a closure?
        bool is_globally_stored;    // Stored in global/mutable location?
        int scope_depth;            // Lexical scope depth
    };

    // Scope for tracking values
    struct EscapeScope {
        std::string name;
        int depth;
        std::set<std::string> local_values;  // Values defined in this scope
        std::string return_target;           // What variable receives our return?
    };

    EscapeAnalyzer() : current_depth_(0), in_lambda_(false) {}

    // Run escape analysis on all ASTs
    bool analyze(const std::vector<eshkol_ast_t>& asts) {
        escape_graph_.clear();
        scope_stack_.clear();
        current_depth_ = 0;
        in_lambda_ = false;

        // Push global scope
        pushScope("global");

        for (const auto& ast : asts) {
            analyzeAST(&ast);
        }

        popScope();

        // Compute final escape classifications
        computeEscapeKinds();

        // Determine allocation strategies
        determineAllocationStrategies();

        return true;  // Escape analysis is informational, doesn't fail
    }

    // Print escape analysis results (for debugging)
    void printAnalysis() const {
        eshkol_debug("=== Escape Analysis Results ===");
        for (const auto& [name, node] : escape_graph_) {
            const char* escape_str = "unknown";
            switch (node.escape_kind) {
                case EscapeKind::NO_ESCAPE: escape_str = "no-escape"; break;
                case EscapeKind::RETURN_ESCAPE: escape_str = "return"; break;
                case EscapeKind::CLOSURE_ESCAPE: escape_str = "closure"; break;
                case EscapeKind::GLOBAL_ESCAPE: escape_str = "global"; break;
            }
            const char* alloc_str = "unknown";
            switch (node.strategy) {
                case AllocationStrategy::STACK: alloc_str = "stack"; break;
                case AllocationStrategy::REGION: alloc_str = "region"; break;
                case AllocationStrategy::SHARED: alloc_str = "shared"; break;
            }
            eshkol_debug("  %s: escape=%s, alloc=%s",
                        name.c_str(), escape_str, alloc_str);
        }
    }

private:
    std::map<std::string, EscapeNode> escape_graph_;
    std::vector<EscapeScope> scope_stack_;
    int current_depth_;
    bool in_lambda_;
    std::set<std::string> captured_by_current_lambda_;

    void pushScope(const std::string& name) {
        scope_stack_.push_back({name, current_depth_, {}, ""});
        current_depth_++;
    }

    void popScope() {
        if (!scope_stack_.empty()) {
            scope_stack_.pop_back();
            current_depth_--;
        }
    }

    EscapeScope& currentScope() {
        return scope_stack_.back();
    }

    // Register a new value in the escape graph
    void registerValue(const std::string& name, bool is_return = false) {
        if (escape_graph_.find(name) == escape_graph_.end()) {
            EscapeNode node;
            node.name = name;
            node.escape_kind = EscapeKind::NO_ESCAPE;
            node.strategy = AllocationStrategy::STACK;
            node.is_return_value = is_return;
            node.is_closure_captured = false;
            node.is_globally_stored = false;
            node.scope_depth = current_depth_;
            escape_graph_[name] = node;
        }
        currentScope().local_values.insert(name);
    }

    // Record that value 'from' flows into value 'to'
    void recordFlow(const std::string& from, const std::string& to) {
        if (escape_graph_.find(from) != escape_graph_.end()) {
            escape_graph_[from].flows_to.insert(to);
        }
        if (escape_graph_.find(to) != escape_graph_.end()) {
            escape_graph_[to].flows_from.insert(from);
        }
    }

    // Mark a value as captured by a closure
    void markClosureCaptured(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_closure_captured = true;
        }
    }

    // Mark a value as stored globally
    void markGloballyStored(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_globally_stored = true;
        }
    }

    // Mark a value as being returned
    void markAsReturn(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_return_value = true;
        }
    }

    // Get variable name from AST
    std::string getVarName(const eshkol_ast_t* ast) {
        if (ast && ast->type == ESHKOL_VAR && ast->variable.id) {
            return ast->variable.id;
        }
        return "";
    }

    // Generate unique name for anonymous values
    int anon_counter_ = 0;

    struct WorkItem {
        enum class Kind { AST, LET_BINDING, EXIT_SCOPE, LET_EXIT, LAMBDA_EXIT };
        Kind kind = Kind::AST;
        const eshkol_ast_t* ast = nullptr;
        const eshkol_operations_t* op = nullptr;
        uint64_t index = 0;
        bool previous_in_lambda = false;
        std::set<std::string> previous_captured;

        static WorkItem astNode(const eshkol_ast_t* node) {
            WorkItem item;
            item.ast = node;
            return item;
        }
        static WorkItem continuation(Kind kind, const eshkol_operations_t* op,
                                     uint64_t index = 0) {
            WorkItem item;
            item.kind = kind;
            item.op = op;
            item.index = index;
            return item;
        }
        static WorkItem lambdaExit(const eshkol_operations_t* op, bool was_in_lambda,
                                   std::set<std::string> previous_captured) {
            WorkItem item;
            item.kind = Kind::LAMBDA_EXIT;
            item.op = op;
            item.previous_in_lambda = was_in_lambda;
            item.previous_captured = std::move(previous_captured);
            return item;
        }
    };

    void analyzeAST(const eshkol_ast_t* ast) {
        if (!ast) return;

        // Heap-backed records preserve scope and lambda cleanup without recursion.
        std::vector<WorkItem> work;
        work.push_back(WorkItem::astNode(ast));

        while (!work.empty()) {
            WorkItem item = std::move(work.back());
            work.pop_back();

            if (item.kind == WorkItem::Kind::EXIT_SCOPE) {
                popScope();
                continue;
            }
            if (item.kind == WorkItem::Kind::LET_EXIT) {
                std::string body_name = getVarName(item.ast);
                if (!body_name.empty() && currentScope().local_values.count(body_name) > 0) {
                    markAsReturn(body_name);
                }
                popScope();
                continue;
            }
            if (item.kind == WorkItem::Kind::LAMBDA_EXIT) {
                std::string body_name = getVarName(item.op->lambda_op.body);
                if (!body_name.empty() && currentScope().local_values.count(body_name) > 0) {
                    markAsReturn(body_name);
                }
                popScope();
                captured_by_current_lambda_ = std::move(item.previous_captured);
                in_lambda_ = item.previous_in_lambda;
                continue;
            }
            if (item.kind == WorkItem::Kind::LET_BINDING) {
                if (item.index == item.op->let_op.num_bindings) {
                    work.push_back(WorkItem::continuation(WorkItem::Kind::LET_EXIT, item.op));
                    work.back().ast = item.op->let_op.body;
                    work.push_back(WorkItem::astNode(item.op->let_op.body));
                    continue;
                }
                const eshkol_ast_t* binding = &item.op->let_op.bindings[item.index];
                work.push_back(WorkItem::continuation(
                    WorkItem::Kind::LET_BINDING, item.op, item.index + 1));
                if (binding->type == ESHKOL_CONS) {
                    std::string var_name = getVarName(binding->cons_cell.car);
                    if (!var_name.empty()) {
                        registerValue(var_name);
                        std::string value_name = getVarName(binding->cons_cell.cdr);
                        if (!value_name.empty()) {
                            recordFlow(value_name, var_name);
                        }
                    }
                    work.push_back(WorkItem::astNode(binding->cons_cell.cdr));
                }
                continue;
            }

            if (!item.ast) continue;
            const eshkol_ast_t* node = item.ast;
            switch (node->type) {
                case ESHKOL_VAR: {
                    std::string name = getVarName(node);
                    if (in_lambda_ && !name.empty()) {
                        for (int i = static_cast<int>(scope_stack_.size()) - 2; i >= 0; --i) {
                            if (scope_stack_[i].local_values.count(name) > 0) {
                                markClosureCaptured(name);
                                captured_by_current_lambda_.insert(name);
                                break;
                            }
                        }
                    }
                    break;
                }

                case ESHKOL_CONS:
                    work.push_back(WorkItem::astNode(node->cons_cell.cdr));
                    work.push_back(WorkItem::astNode(node->cons_cell.car));
                    break;

                case ESHKOL_OP: {
                    const eshkol_operations_t* op = &node->operation;
                    switch (op->op) {
                        case ESHKOL_DEFINE_OP: {
                            std::string name = op->define_op.name ? op->define_op.name : "";
                            if (!name.empty()) {
                                registerValue(name);
                                if (current_depth_ == 1) {
                                    markGloballyStored(name);
                                }
                                std::string value_name = getVarName(op->define_op.value);
                                if (!value_name.empty()) {
                                    recordFlow(value_name, name);
                                }
                                work.push_back(WorkItem::astNode(op->define_op.value));
                            }
                            break;
                        }

                        case ESHKOL_LET_OP:
                        case ESHKOL_LET_STAR_OP:
                            pushScope("let");
                            work.push_back(WorkItem::continuation(WorkItem::Kind::LET_BINDING, op));
                            break;

                        case ESHKOL_LETREC_OP: {
                            pushScope("letrec");
                            for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
                                const eshkol_ast_t* binding = &op->let_op.bindings[i];
                                if (binding->type == ESHKOL_CONS) {
                                    std::string var_name = getVarName(binding->cons_cell.car);
                                    if (!var_name.empty()) registerValue(var_name);
                                }
                            }
                            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op));
                            work.push_back(WorkItem::astNode(op->let_op.body));
                            for (uint64_t i = op->let_op.num_bindings; i > 0; --i) {
                                const eshkol_ast_t* binding = &op->let_op.bindings[i - 1];
                                if (binding->type == ESHKOL_CONS) {
                                    work.push_back(WorkItem::astNode(binding->cons_cell.cdr));
                                }
                            }
                            break;
                        }

                        case ESHKOL_LAMBDA_OP: {
                            bool was_in_lambda = in_lambda_;
                            std::set<std::string> previous_captured =
                                std::move(captured_by_current_lambda_);
                            captured_by_current_lambda_.clear();
                            in_lambda_ = true;

                            pushScope("lambda");
                            for (uint64_t i = 0; i < op->lambda_op.num_params; ++i) {
                                std::string param_name = getVarName(&op->lambda_op.parameters[i]);
                                if (!param_name.empty()) registerValue(param_name);
                            }

                            work.push_back(WorkItem::lambdaExit(
                                op, was_in_lambda, std::move(previous_captured)));
                            work.push_back(WorkItem::astNode(op->lambda_op.body));
                            break;
                        }

                        case ESHKOL_CALL_OP:
                            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->call_op.variables[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->call_op.func));
                            break;

                        case ESHKOL_SET_OP: {
                            std::string target = op->set_op.name ? op->set_op.name : "";
                            if (!target.empty()) {
                                bool in_outer_scope = false;
                                for (int i = static_cast<int>(scope_stack_.size()) - 2; i >= 0; --i) {
                                    if (scope_stack_[i].local_values.count(target) > 0) {
                                        in_outer_scope = true;
                                        break;
                                    }
                                }
                                if (in_outer_scope || current_depth_ == 1) {
                                    std::string value_name = getVarName(op->set_op.value);
                                    if (!value_name.empty()) markGloballyStored(value_name);
                                }
                                std::string value_name = getVarName(op->set_op.value);
                                if (!value_name.empty()) recordFlow(value_name, target);
                            }
                            work.push_back(WorkItem::astNode(op->set_op.value));
                            break;
                        }

                        case ESHKOL_SEQUENCE_OP:
                            for (uint64_t i = op->sequence_op.num_expressions; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->sequence_op.expressions[i - 1]));
                            }
                            break;

                        case ESHKOL_IF_OP:
                        case ESHKOL_COND_OP:
                        case ESHKOL_AND_OP:
                        case ESHKOL_OR_OP:
                            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->call_op.variables[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->call_op.func));
                            break;

                        case ESHKOL_WITH_REGION_OP:
                            pushScope("region");
                            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op));
                            for (uint64_t i = op->with_region_op.num_body_exprs; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->with_region_op.body[i - 1]));
                            }
                            break;

                        case ESHKOL_OWNED_OP:
                            work.push_back(WorkItem::astNode(op->owned_op.value));
                            break;

                        case ESHKOL_MOVE_OP:
                            work.push_back(WorkItem::astNode(op->move_op.value));
                            break;

                        case ESHKOL_BORROW_OP:
                            for (uint64_t i = op->borrow_op.num_body_exprs; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->borrow_op.body[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->borrow_op.value));
                            break;

                        case ESHKOL_SHARED_OP: {
                            std::string value_name = getVarName(op->shared_op.value);
                            if (!value_name.empty()) markGloballyStored(value_name);
                            work.push_back(WorkItem::astNode(op->shared_op.value));
                            break;
                        }

                        case ESHKOL_WEAK_REF_OP:
                            work.push_back(WorkItem::astNode(op->weak_ref_op.value));
                            break;

                        default:
                            break;
                    }
                    break;
                }

                default:
                    break;
            }
        }
    }

    // Propagate escape information through the flow graph
    void computeEscapeKinds() {
        // Fixed-point iteration until no changes
        bool changed = true;
        int iterations = 0;
        const int max_iterations = 100;  // Safety limit

        while (changed && iterations < max_iterations) {
            changed = false;
            iterations++;

            for (auto& [name, node] : escape_graph_) {
                EscapeKind new_kind = node.escape_kind;

                // Check direct escape markers
                if (node.is_globally_stored) {
                    new_kind = EscapeKind::GLOBAL_ESCAPE;
                } else if (node.is_closure_captured) {
                    new_kind = std::max(new_kind, EscapeKind::CLOSURE_ESCAPE);
                } else if (node.is_return_value) {
                    new_kind = std::max(new_kind, EscapeKind::RETURN_ESCAPE);
                }

                // Propagate from flows_to (if we flow into an escaping value, we escape)
                for (const auto& target : node.flows_to) {
                    auto it = escape_graph_.find(target);
                    if (it != escape_graph_.end()) {
                        new_kind = std::max(new_kind, it->second.escape_kind);
                    }
                }

                if (new_kind != node.escape_kind) {
                    node.escape_kind = new_kind;
                    changed = true;
                }
            }
        }
    }

    // Determine allocation strategy based on escape kind
    void determineAllocationStrategies() {
        for (auto& [name, node] : escape_graph_) {
            switch (node.escape_kind) {
                case EscapeKind::NO_ESCAPE:
                    node.strategy = AllocationStrategy::STACK;
                    break;
                case EscapeKind::RETURN_ESCAPE:
                    node.strategy = AllocationStrategy::REGION;
                    break;
                case EscapeKind::CLOSURE_ESCAPE:
                case EscapeKind::GLOBAL_ESCAPE:
                    node.strategy = AllocationStrategy::SHARED;
                    break;
            }
        }
    }
};

// Global escape analyzer
static EscapeAnalyzer g_escape_analyzer;

// ===== END ESCAPE ANALYSIS =====

// Forward declarations
static void process_imports(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode);
static void load_file_asts(const std::string& filepath, std::vector<eshkol_ast_t>& asts, bool debug_mode);
static bool g_source_parse_failed = false;
// ESH-0361: a required module that does not resolve on ANY search path is a hard
// dependency failure. process_requires() prints "Module '…' not found" and used
// to `continue`, so the AOT driver compiled the program WITHOUT the module and
// exited 0 — masking the failure (and, for `eshkol-run bad.esk -o out`, writing
// a binary that silently dropped the dependency). Set here, checked before any
// codegen so a genuinely missing require is fatal and nothing is written. Found
// by the P8 escape-closure fault-injection matrix.
static bool g_module_load_failed = false;
static eshkol::profile::ExecutionProfile g_active_execution_profile =
    eshkol::profile::ExecutionProfile::HostedNative;
/* Import aliases are semantic bindings, not generated Scheme definitions. */
static std::map<std::string, std::string> g_import_bindings;

static void print_help(int x = 0)
{
    printf(
        "Usage: eshkol-run [options] <input.esk|input.o> [input.esk|input.o]\n"
        "       eshkol-run -e '<expression>'   (JIT evaluate expression)\n"
        "       eshkol-run -r <file.esk>       (JIT run file)\n\n"
        "\t--help:[-h] = Print this help message.\n"
        "\t--debug:[-d] = Debugging information added inside the program.\n"
        "\t--dump-ast:[-a] = Dumps the AST into a .ast file.\n"
        "\t--dump-hir = Elaborates, verifies, and dumps ADR-0004 Typed HIR.\n"
        "\t--hir-verify = Run ADR-0004 Typed HIR verification as a hard gate before lowering.\n"
        "\t--hir-lower-ll PATH = Directly lower verified Erased HIR to LLVM IR at PATH.\n"
        "\t--hir-lower-eskb PATH = Directly lower verified Erased HIR to ESKB v2 bytecode at PATH.\n"
        "\t--dump-ir:[-i] = Dumps the IR into a .ll file.\n"
        "\t--output:[-o] = Set the output path. The artifact kind follows the\n"
        "\t    other flags: a native binary by default, a relocatable object\n"
        "\t    with -c/--compile-only, a shared library with --shared-lib, or\n"
        "\t    a WebAssembly module with --wasm.\n"
        "\t--compile-only:[-c] = Compiles into an intermediate object file.\n"
        "\t--emit-object = Alias for --compile-only.\n"
        "\t--emit-depfile PATH = With -o/--emit-object, write a Makefile-format\n"
        "\t    depfile listing the entry source plus every file transitively\n"
        "\t    reached via (load …)/(import …)/(require …), so a build system\n"
        "\t    (e.g. ninja DEPFILE) recompiles the object when any of them change.\n"
        "\t--specialize-known-procs = Specialize known capture-free procedure calls in a native executable.\n"
        "\t--shared-lib:[-s] = Links a loadable shared library (.dylib/.so/.dll)\n"
        "\t    with no `main` and LinkOnceODR linkage on every definition. Its\n"
        "\t    exported functions use the platform C ABI for tagged values, so a\n"
        "\t    host can dlopen it, call `__eshkol_lib_init__(arena)` once, then\n"
        "\t    call them as declared in <eshkol/eshkol.h>. Add -c (or name a\n"
        "\t    `-o <path>.o`) to stop at the library-mode object instead, which\n"
        "\t    is what a build system linking Eshkol objects wants; that object\n"
        "\t    keeps Eshkol's internal convention and is not C-callable.\n"
        "\t-fPIC = Emit position-independent native AOT object code; redundant\n"
        "\t    for WebAssembly and artifactless -r/-e paths.\n"
        "\t-I DIR = Add a source/module search path.\n"
        "\t-D NAME[=VALUE] = Define a compile-time feature visible to cond-expand.\n"
        "\t--wasm:[-w] = Compiles to WebAssembly (.wasm) format.\n"
        "\t--profile NAME = Use an execution profile.\n"
        "\t    Profiles: hosted-native, hosted-wasm, hosted-vm, freestanding-kernel-native,\n"
        "\t              freestanding-mcu-native, eshkol-os-user, freestanding-vm, embedded-vm.\n"
        "\t--target TRIPLE = Set the LLVM target triple.\n"
        "\t--emit-eskb:[-B] PATH = Emit a bytecode-VM ESKB module to PATH\n"
        "\t    instead of a native artifact.\n"
        "\t--require-vm-entry NAME = Require a named VM entry in emitted ESKB.\n"
        "\t--require-vm-entry-zero-arg NAME = Require a named zero-argument VM entry in emitted ESKB.\n"
        "\t--lib:[-l] = Links a shared library to the resulting executable.\n"
        "\t--lib-path:[-L] = Adds a directory to the library search path.\n"
        "\t--no-stdlib:[-n] = Do not auto-load the standard library.\n"
        "\t--eval:[-e] = JIT evaluate an expression; output is shown via (display ...).\n"
        "\t--run:[-r] = JIT-compile and run a file in memory (no artifact is\n"
        "\t    written). Takes the input file as a plain positional argument,\n"
        "\t    not an option value: `-r file.esk`, not `--run=file.esk`.\n"
        "\t--version = Print version information.\n"
        "\t--features = Print this build's compile-time capabilities as\n"
        "\t    machine-parseable KEY=VALUE lines, then exit.\n"
        "\t--abi-fingerprint = Print the object-ABI fingerprint (ADR-0012)\n"
        "\t    this build was compiled against, as KEY=VALUE lines, then exit.\n"
        "\t--debug-info:[-g] = Emit DWARF debug info (enables lldb/gdb source-level debugging).\n"
        "\t--optimize:[-O] N = Set LLVM optimization level (0=none, 1=basic, 2=full, 3=aggressive).\n"
        "\t--types=gradual|strict = Type-checking mode (default gradual: type mismatches warn).\n"
        "\t                 strict makes every type error fatal. Dependent-type obligations\n"
        "\t                 and linearity violations are fatal in both modes.\n"
        "\t--strict-types = Same as --types=strict.\n"
        "\t--max-source-bytes=N = Largest source text accepted, in bytes (N, NK,\n"
        "\t                 NM, NG; default 64M, 0 removes the cap). Also\n"
        "\t                 ESHKOL_MAX_SOURCE_BYTES. Nesting DEPTH has no limit:\n"
        "\t                 both readers carry nesting on their own heap stack.\n"
        "\t--max-pass-depth=N = Levels of CODE nesting the compiler will descend\n"
        "\t                 (default 1000, 0 removes the count). Also\n"
        "\t                 ESHKOL_MAX_PASS_DEPTH. Quoted DATA is unaffected.\n"
        "\t--strict-resources = Check core.net resource ownership in the supported native fragment.\n"
        "\t--unsafe = Skip static type and ownership checks for legacy programs.\n\n"
        "Eshkol Compiler v%s\n",
        ESHKOL_VER
    );
    exit(x);
}

// Load ASTs from a file
static void load_file_asts(const std::string& filepath, std::vector<eshkol_ast_t>& asts, bool debug_mode)
{
    // Check file exists first (required before calling canonical)
    if (!std::filesystem::exists(filepath)) {
        eshkol_error("File not found: %s", filepath.c_str());
        return;
    }
    // Normalize path to prevent duplicate imports
    std::string normalized_path = std::filesystem::canonical(filepath).string();

    // Skip if already imported
    if (imported_files.count(normalized_path)) {
        if (debug_mode) {
            eshkol_debug("Skipping already imported file: %s", normalized_path.c_str());
        }
        return;
    }
    imported_files.insert(normalized_path);

    std::ifstream read_file(filepath, std::ios::binary);
    if (!read_file.is_open()) {
        eshkol_error("Failed to open file: %s", filepath.c_str());
        return;
    }
    const std::string source_bytes(
        (std::istreambuf_iterator<char>(read_file)), std::istreambuf_iterator<char>());
    recordStrictSourceIdentityBytes(filepath, source_bytes);

    if (debug_mode) {
        eshkol_info("Loading file: %s", filepath.c_str());
    }

    // Reset cumulative line/column counter so this file's first AST is at
    // line 1.  Without this, a file loaded after some other file would
    // start counting at the previous file's last line.
    eshkol_set_parse_source_context(filepath.c_str());
    eshkol_reset_parse_line_counter();

    std::istringstream parse_stream(source_bytes);
    eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(parse_stream);
    while (ast.type != ESHKOL_INVALID) {
        if (debug_mode) {
            printf("\n=== AST Debug Output ===\n");
            eshkol_ast_pretty_print(&ast, 0);
            printf("========================\n\n");
        }
        asts.push_back(ast);
        ast = eshkol_parse_next_ast_from_stream(parse_stream);
    }
    /* ESHKOL_INVALID is also the parser's EOF sentinel.  If the stream has
     * not reached EOF, however, the invalid node is a reported syntax error
     * and compilation must not silently truncate the file and return success
     * (notably for the R7RS `syntax-error` form). */
    if (!parse_stream.eof()) g_source_parse_failed = true;

    read_file.close();
}

static void flatten_top_level_sequences(std::vector<eshkol_ast_t>& asts)
{
    eshkol::splice_toplevel_forms(asts);   // R7RS 5.1, one rule (syntax_datum.h)
}

// Process import statements in ASTs and load referenced files
static void process_imports(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode)
{
    flatten_top_level_sequences(asts);

    std::vector<eshkol_ast_t> new_asts;
    std::vector<eshkol_ast_t> imported_asts;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_IMPORT_OP) {
            // This is an import statement
            std::string import_path = ast.operation.import_op.path;

            // Same search order as `require`/`load` — a path-form `import`
            // is the same question asked with different syntax, so it goes
            // through the same resolver rather than a private base_dir-only
            // rule that answered differently from every other lane.
            std::string resolved = eshkol::platform::resolve_module_source_path(
                import_path, base_dir);
            if (resolved.empty()) {
                eshkol_error("Import file not found: %s", import_path.c_str());
                g_module_load_failed = true;
                continue;
            }
            std::filesystem::path resolved_path(resolved);

            // Load the imported file
            std::vector<eshkol_ast_t> file_asts;
            load_file_asts(resolved_path.string(), file_asts, debug_mode);

            // Recursively process imports in the loaded file
            std::string import_dir = resolved_path.parent_path().string();
            process_imports(file_asts, import_dir, debug_mode);

            // Add imported ASTs (definitions from the imported file)
            for (auto& imported_ast : file_asts) {
                imported_asts.push_back(imported_ast);
            }

            // Don't add the import statement itself to new_asts
        } else {
            // Not an import, keep the AST
            new_asts.push_back(ast);
        }
    }

    // Prepend imported ASTs before the current file's ASTs
    asts.clear();
    for (auto& ast : imported_asts) {
        asts.push_back(ast);
    }
    for (auto& ast : new_asts) {
        asts.push_back(ast);
    }
}

// The `-L<dir>` directories, in command-line order, as search roots.
static std::vector<std::string> explicit_library_dirs(const std::vector<char*>& lib_paths)
{
    std::vector<std::string> dirs;
    dirs.reserve(lib_paths.size());
    for (const auto* lib_path : lib_paths) {
        if (!lib_path || lib_path[0] == '\0') {
            continue;
        }
        dirs.emplace_back(lib_path);
    }
    return dirs;
}

// Print a resolution note when the artifact did not come from this compiler's
// own install, or when its embedded build stamp disagrees with this build. A
// version disagreement is the dangerous case — the archive can satisfy every
// symbol and still have been built against a different tagged-value/arena
// layout — so it is a warning, not a note.
static void report_artifact_resolution(
    std::string_view label,
    const eshkol::platform::ResolvedInstallArtifact& artifact,
    bool verify_version = true)
{
    const auto note = eshkol::platform::describe_install_artifact(
        label, artifact, verify_version);
    if (note.text.empty()) {
        return;
    }
    // Resolution runs from several call sites (module tree lookups in
    // particular); the user needs the note once, not once per lookup.
    static std::set<std::string> already_reported;
    if (!already_reported.insert(note.text).second) {
        return;
    }
    if (note.severe) {
        eshkol_warn("%s", note.text.c_str());
    } else {
        eshkol_notice("%s", note.text.c_str());
    }
}

// Find the pre-compiled stdlib.o file
static llvm::Error validate_stdlib_object_file(const std::string& path)
{
    auto buffer = llvm::MemoryBuffer::getFile(path);
    if (!buffer) {
        return llvm::createStringError(
            llvm::errc::io_error,
            "rejecting precompiled stdlib object %s: could not read object (%s)",
            path.c_str(), buffer.getError().message().c_str());
    }
    std::string found_identity;
    if (!eshkol::stdlib_identity::matches_object(
            (*buffer)->getMemBufferRef(), found_identity)) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib object %s: %s; expected %s. Rebuild or reinstall the matching Eshkol package",
            path.c_str(), found_identity.c_str(),
            static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
    }
    g_verified_stdlib_artifact_identity = true;
    return llvm::Error::success();
}

static llvm::Expected<std::string> find_stdlib_object(
    const std::vector<char*>& lib_paths)
{
    const auto resolved = eshkol::stdlib_identity::resolve_artifact(
        eshkol::platform::install_library_roots(explicit_library_dirs(lib_paths)),
        "stdlib.o");
    if (resolved.found()) {
        if (llvm::Error error = validate_stdlib_object_file(resolved.path))
            return error;
    }
    // Origin is still useful after identity validation; foreign artifacts are
    // rejected above before they can enter the link command.
    report_artifact_resolution("precompiled stdlib object", resolved,
                               /*verify_version=*/false);
    return resolved.path;
}

static llvm::Error validate_stdlib_bitcode_file(const std::string& path)
{
    auto buffer = llvm::MemoryBuffer::getFile(path);
    if (!buffer) {
        return llvm::createStringError(
            buffer.getError(), "rejecting precompiled stdlib bitcode %s: cannot read",
            path.c_str());
    }
    llvm::LLVMContext context;
    auto module = llvm::getLazyBitcodeModule(
        (*buffer)->getMemBufferRef(), context, /*ShouldLazyLoadMetadata=*/true);
    if (!module) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib bitcode %s: cannot parse (%s)",
            path.c_str(), llvm::toString(module.takeError()).c_str());
    }
    std::string found_identity;
    if (!eshkol::stdlib_identity::matches_module(**module, found_identity)) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib bitcode %s: %s; expected %s",
            path.c_str(), found_identity.c_str(), static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
    }
    g_verified_stdlib_artifact_identity = true;
    return llvm::Error::success();
}

static llvm::Error validate_resolved_stdlib_artifacts(
    const std::vector<char*>& lib_paths)
{
    const auto roots = eshkol::platform::install_library_roots(
        explicit_library_dirs(lib_paths));
    const auto bitcode = eshkol::stdlib_identity::resolve_artifact(
        roots, "stdlib.bc");
    if (bitcode.found()) {
        if (llvm::Error error = validate_stdlib_bitcode_file(bitcode.path))
            return error;
    }
    const auto object = eshkol::stdlib_identity::resolve_artifact(
        roots, "stdlib.o");
    if (object.found()) {
        if (llvm::Error error = validate_stdlib_object_file(object.path))
            return error;
    }
    return llvm::Error::success();
}

// Find the runtime library. Prefer the split runtime archive; fall back to the
// historical aggregate archive for older build/install layouts.
//
// Location-major (see platform_runtime.h): BOTH names are tried in a root
// before the next root is opened, so `libeshkol-static.a` sitting beside the
// compiler outranks a `libeshkol-runtime.a` in /usr/local/lib. The reverse
// order — every location for `eshkol-runtime` first — is what let a stale
// system archive win over the compiler's own (RC B3): an install that ships
// only the legacy aggregate name silently linked someone else's runtime.
/* Object inputs include cached compiler output and user-supplied .o files.
 * An undefined evaluator entry requires the same runtime as the JIT host. */
static llvm::Expected<bool> aot_requires_evaluator(const std::vector<char*>& objects) {
    llvm::LLVMContext context;
    for (const char* path : objects) {
        auto buffer = llvm::MemoryBuffer::getFile(path);
        if (!buffer) return llvm::errorCodeToError(buffer.getError());
        auto symbols = llvm::object::SymbolicFile::createSymbolicFile(
            (*buffer)->getMemBufferRef(), llvm::file_magic::unknown, &context);
        if (!symbols) {
            // The platform linker also accepts native formats LLVM cannot inspect.
            llvm::consumeError(symbols.takeError());
            continue;
        }
        for (const auto& symbol : (*symbols)->symbols()) {
            auto flags = symbol.getFlags();
            if (!flags) return flags.takeError();
            if (!(*flags & llvm::object::BasicSymbolRef::SF_Undefined)) continue;
            std::string spelling;
            llvm::raw_string_ostream writer(spelling);
            if (auto error = symbol.printName(writer)) return error;
            llvm::StringRef name(spelling);
            name.consume_front("__imp_");
            name.consume_front("_");
            if (name == "eshkol_eval" || name.starts_with("eshkol_eval_") ||
                name == "eshkol_compile" || name == "eshkol_compile_with_env" ||
                name == "eshkol_compile_sret")
                return true;
        }
    }
    return false;
}

static bool append_aot_evaluator_archives(std::vector<std::string>& args,
                                          const std::filesystem::path& directory) {
    using eshkol::platform::static_library_name;
    auto compiler = directory / static_library_name("eshkol-evaluator-compiler");
    if (!std::filesystem::is_regular_file(compiler))
        compiler = directory / static_library_name("eshkol-static");
    const auto repl = directory / static_library_name("eshkol-repl-lib");
    if (!std::filesystem::is_regular_file(compiler) || !std::filesystem::is_regular_file(repl)) {
        eshkol_error("Runtime eval requires the matching evaluator compiler and REPL archives in %s",
                     directory.string().c_str());
        return false;
    }
#ifdef _WIN32
    auto exports = directory / "eshkol-evaluator-runtime.def";
    if (!std::filesystem::is_regular_file(exports))
        exports = directory / "eshkol-run_runtime_exports.def";
    if (!std::filesystem::is_regular_file(exports))
        exports = directory.parent_path() / "eshkol-run_runtime_exports.def";
    if (!std::filesystem::is_regular_file(exports)) {
        eshkol_error("Runtime eval requires the matching Windows runtime export definition");
        return false;
    }
#endif
#ifdef __APPLE__
    args.insert(args.end(), {"-Xlinker", "-force_load", "-Xlinker", compiler.string(),
                             "-Xlinker", "-force_load", "-Xlinker", repl.string(),
                             "-Xlinker", "-export_dynamic"});
#elif defined(_WIN32) && defined(_MSC_VER)
    // The same bounded PE exports used by the compiler retain the runtime.
    args.insert(args.end(), {compiler.string(), repl.string(), "-Xlinker", "/DEF:" + exports.string(),
                             "-Xlinker", "/INCLUDE:eshkol_eval_bridge_linked"});
#else
    args.insert(args.end(), {"-Wl,--whole-archive", compiler.string(), repl.string(),
                             "-Wl,--no-whole-archive"});
#ifdef _WIN32
    args.push_back(exports.string());
#else
    args.push_back("-Wl,--export-dynamic");
#endif
#endif
    return true;
}

static eshkol::platform::ResolvedInstallArtifact resolve_runtime_archive(
    const std::vector<char*>& lib_paths)
{
    return eshkol::platform::resolve_install_artifact(
        eshkol::platform::install_library_roots(explicit_library_dirs(lib_paths)),
        {
            eshkol::platform::static_library_name("eshkol-runtime"),
            eshkol::platform::static_library_name("eshkol-static"),
        });
}

// ─── --shared-lib artifact naming ──────────────────────────────────────────
//
// `--shared-lib` promises a shared library (docs/API_REFERENCE.md: "Compile as
// shared library (LinkOnceODR linkage)").  Historically it only ever raised
// `compile_only`, so the driver wrote `<name>.o` + `<name>.bc` and exited 0 —
// a documented capability that silently produced no library at all.  The flag
// now links a real, loadable shared library; the relocatable-object flavour
// (which the precompiled-stdlib build and cmake/EshkolCompile.cmake want) is
// selected by ALSO passing -c/--compile-only/--emit-object, or by naming an
// output that already ends in `.o`.
//
// Returns true when the request is for the object flavour.
static bool shared_lib_object_flavour_requested(bool object_output_requested,
                                                const char* requested_output)
{
    if (object_output_requested) {
        return true;
    }
    if (requested_output && *requested_output) {
        const std::filesystem::path path(requested_output);
        if (path.extension() == ".o" || path.extension() == ".obj") {
            return true;
        }
    }
    return false;
}

// Build the platform-native shared-library path for a --shared-lib build.
// `libfns.dylib` / `libfns.so` / `fns.dll` from `-o fns`; an output that
// already carries the platform suffix is honoured verbatim so callers can
// name the artifact exactly.
static std::string shared_library_output_path(const char* requested_output,
                                              const std::string& module_name)
{
    const std::string prefix = ESHKOL_HOST_SHARED_LIBRARY_PREFIX;
    const std::string suffix = ESHKOL_HOST_SHARED_LIBRARY_SUFFIX;

    std::filesystem::path path = (requested_output && *requested_output)
                                     ? std::filesystem::path(requested_output)
                                     : std::filesystem::path(module_name);

    std::string name = path.filename().string();
    if (name.empty()) {
        name = module_name;
    }

    const bool already_suffixed =
        !suffix.empty() && name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    if (!already_suffixed) {
        if (!prefix.empty() && name.rfind(prefix, 0) != 0) {
            name = prefix + name;
        }
        name += suffix;
    }

    const auto parent = path.parent_path();
    return parent.empty() ? name : (parent / name).generic_string();
}

// An explicitly required installed module can itself require the precompiled
// stdlib. Make the object available to that module's dependencies.
static bool requires_stdlib(const std::vector<eshkol_ast_t>& asts)
{
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                std::string module_name = ast.operation.require_op.module_names[i];
                if (eshkol_stdlib_module_path(module_name.c_str())) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ESH-0220: Check if any AST contains an EXPLICIT `(require stdlib)` —
// as opposed to requires_stdlib() above, which also matches any dotted
// `core.*` require. This narrower check gates whether we still need to
// synthesize a top-of-module `(require stdlib)`.
//
// stdlib.esk itself defines top-level helpers (__keyword-arg,
// __keyword-args-validate, __keyword-member? — the desugaring targets
// for keyword-formal parameters, see parser.cpp wrap_keyword_formal_body)
// that are NOT re-exported by any individual core.* submodule. Loading
// a core.* module directly (e.g. `(require core.list.search)`) only
// pulls in THAT module's own provided declarations — it does not pull
// in stdlib.esk's own top-level definitions. Previously the synthetic
// `(require stdlib)` insertion was gated on requires_stdlib(asts), so
// any file that explicitly required a dotted core.* module (without
// ALSO explicitly requiring "stdlib") skipped the synthetic require
// entirely, silently losing __keyword-arg/__keyword-args-validate (and
// any other stdlib.esk-local helper) for the rest of the compilation
// unit — surfacing as "Unknown function: __keyword-arg" only when a
// keyword-arg-formal function happened to be defined in the same file.
static bool requires_stdlib_module_explicitly(const std::vector<eshkol_ast_t>& asts)
{
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                const char* path = eshkol_stdlib_module_path(ast.operation.require_op.module_names[i]);
                if (path && std::string_view(path) == "stdlib.esk") {
                    return true;
                }
            }
        }
    }
    return false;
}

// Agent-FFI native-link discovery (#248 / transitive-load fix).
//
// When a program (transitively) needs an agent.* module, the AOT link step
// splices ESHKOL_HOST_AGENT_FFI_LINK_ARGS into the link command so symbols like
// qllm_http_get / eshkol_sqlite_* / qllm_process_* resolve in the produced
// binary; programs that don't touch agent.* don't pay the libcurl/sqlite/pcre2
// link cost.
//
// The requirement is discovered by walking the SAME canonical transitive source
// closure the compiler splices at build time — (load "path"), (import "path"),
// and (require module), nested, at any depth — via collectTransitiveSources().
// See transitiveClosureRequiresAgentFfi() (defined just below that walker).
// The single-traversal design closes the class of bug where a helper reached
// only through (load ...)/(import ...) — not a top-level (require agent.*) —
// silently dropped its agent-FFI link requirement, producing an executable with
// unresolved qllm_process_* / eshkol_sqlite_* symbols.

// Resolve a module name / path literal to a source file.
//
// Thin forwarder onto platform::resolve_module_source_path(), which is the
// single authority shared with the in-process JIT. The AOT lane and the JIT
// lane used to carry separate copies of the search order and disagreed about
// what a relative `(load "…")` means — see the header for the full contract.
static std::string resolve_module_path(const std::string& module_name, const std::string& base_dir)
{
    return eshkol::platform::resolve_module_source_path(module_name, base_dir);
}

// Is `module_name` an agent.* module whose native symbols actually live in
// the optional eshkol-agent-ffi archive (and its libcurl/sqlite3/pcre2/
// ncurses deps)? `agent.crypto` is a deliberate exception (2026-07,
// Noesis bug report #2): its four native symbols (eshkol_sha256/
// eshkol_hmac_sha256/eshkol_random_bytes/eshkol_random_hex) were moved to
// lib/core/crypto_primitives.c, part of the always-linked core eshkol-runtime
// archive, precisely so they no longer need this splice at all. If
// `(require agent.crypto)` still forced ESHKOL_HOST_AGENT_FFI_LINK_ARGS in
// (in particular the `-Wl,-force_load,libeshkol-agent-ffi.a` / whole-archive
// clause), a program that ONLY uses agent.crypto — directly or transitively
// via e.g. core.memory — would still race a concurrent rebuild of that much
// larger, more-frequently-rebuilt archive despite crypto no longer needing
// anything from it. Excluding it here closes that gap for real, rather than
// just moving where the race can happen.
static bool agent_module_needs_ffi_archive(const std::string& module_name)
{
    return module_name.rfind("agent.", 0) == 0 && module_name != "agent.crypto";
}

static bool agent_runtime_identifier_char(char c)
{
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '-' || c == '_' || c == '!' || c == '?' ||
           c == '*' || c == '+' || c == '/' || c == '<' || c == '>' ||
           c == '=' || c == ':';
}

/* These language-level builtins are implemented by the production agent
 * archive even when no `(require agent.*)` form appears in the source.  AOT
 * must therefore splice the same immutable dependency closure as an agent
 * module.  The scan is deliberately conservative: a name in a comment or
 * string only adds harmless libraries; missing one would create an unresolved
 * or, worse, reduced runtime. */
static bool source_mentions_agent_runtime_builtin(const std::string& text)
{
    static const char* names[] = {
        "compression-available", "deflate", "inflate", "gzip", "gunzip",
        "yoga-node-create", "yoga-node-set!", "yoga-node-add-child!",
        "yoga-node-calculate!", "yoga-node-get-computed", "yoga-node-free!",
        "ts-parser-new", "ts-parser-free", "ts-parse", "ts-tree-free",
        "ts-node-type", "ts-node-text", "ts-node-children", "ts-query-new",
        "ts-query-matches", "ts-query-free", "ts-available", "ts-tree-root",
    };
    for (const char* name : names) {
        const size_t length = std::strlen(name);
        size_t pos = 0;
        while ((pos = text.find(name, pos)) != std::string::npos) {
            const bool left_ok = pos == 0 || !agent_runtime_identifier_char(text[pos - 1]);
            const size_t end = pos + length;
            const bool right_ok = end == text.size() || !agent_runtime_identifier_char(text[end]);
            if (left_ok && right_ok) return true;
            pos = end;
        }
    }
    return false;
}

// A path-style `(load "lib/agent/subprocess.esk")` / `(import "…")` does not
// carry the dotted `agent.subprocess` name that agent_module_needs_ffi_archive()
// matches. Recognise a resolved source PATH that lives in an `agent/` module
// directory (the archive's module home), excluding `agent/crypto.esk` whose
// native symbols now ship in the always-linked core runtime (see
// agent_module_needs_ffi_archive()). A false positive merely links a few extra
// libs; a false negative would leave qllm_process_* unresolved.
static bool agent_module_path_needs_ffi_archive(const std::string& resolved_path)
{
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(resolved_path, ec);
    if (p.empty()) p = std::filesystem::path(resolved_path);
    if (p.parent_path().filename() != "agent") return false;
    return p.stem() != "crypto";
}

// Per-file agent-FFI predicate (NON-recursive). The transitive recursion is
// owned by collectTransitiveSources(), which already walks the full
// load/import/require closure; this only answers "does THIS one file, on its
// own, pull the agent-FFI archive in?" — via a bare agent-runtime builtin, a
// `(require agent.*)` clause, or a path-style `(load "…/agent/…")`. It is
// invoked once per file in the collected closure by
// transitiveClosureRequiresAgentFfi(), so no per-file recursion (the old
// "third scanner") is needed. A false positive merely links a few extra libs;
// correctness is preserved.
static bool fileTextRequiresAgentFfi(const std::string& text,
                                     const std::string& path)
{
    if (text.empty()) return false;
    if (source_mentions_agent_runtime_builtin(text)) return true;
    std::string base_dir = std::filesystem::path(path).parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    // Same source-pulling forms collectTransitiveSources() follows.
    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t form_len = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += form_len;
            size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise the clause on whitespace; strip stray quote/paren chars.
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                if (agent_module_needs_ffi_archive(tok)) return true;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty() && agent_module_path_needs_ffi_archive(mp))
                    return true;
            }
        }
    }
    return false;
}

// ESH-0183: recursively collect the content of every source file the compile
// will read, so the persistent run-cache key invalidates on ANY source edit —
// not merely an edit to the entry file.  Reachability follows the same three
// forms the compiler splices at build time: (load "path"), (import "path"),
// and (require module).  The scan is intentionally GENEROUS: over-collection
// only forfeits a cache hit (a re-compile), whereas under-collection would
// resurrect the stale-output bug.  Results are keyed by canonical path in a
// std::map so the eventual digest is order-independent.
static void collectTransitiveSources(
    const std::filesystem::path& path,
    const std::vector<char*>& include_paths,
    std::map<std::string, std::string>& out)
{
    std::error_code ec;
    std::string canon = std::filesystem::weakly_canonical(path, ec).string();
    if (canon.empty()) canon = path.string();
    if (!out.emplace(canon, std::string()).second) {
        return;  // already visited
    }

    std::string text = readFileBytes(path);
    out[canon] = text;  // record bytes (empty string keeps "seen" marker)
    if (text.empty()) return;

    std::string base_dir = path.parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t flen = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += flen;
            const size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise; strip stray quote/paren/quasiquote chars (mirrors the
            // require scan used by file_requires_agent_ffi).
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty())
                    collectTransitiveSources(mp, include_paths, out);
            }
        }
    }
}

static std::string transitiveSourceDigest(
    const std::filesystem::path& entry_source,
    const std::vector<char*>& include_paths)
{
    std::map<std::string, std::string> sources;  // canonical path -> bytes
    collectTransitiveSources(entry_source, include_paths, sources);
    llvm::SHA256 hash;
    for (const auto& entry : sources) {
        hashUpdate(hash, "dep-path", entry.first);
        hashUpdate(hash, "dep-bytes", entry.second);
    }
    return sha256Hex(hash);
}

// Native-link requirement discovery, unified with source collection (#248 /
// transitive-load FFI fix). Walk the SAME canonical transitive source closure
// as compilation — collectTransitiveSources() already follows (load "path"),
// (import "path"), and (require module) at every depth — and report whether ANY
// file in that closure pulls in the agent-FFI archive. Because the one
// traversal produces both the source list (the map it fills) and the
// requirement (derived here from that same closure), a dependency reachable
// only through (load ...)/(import ...) can no longer be seen by the compiler
// yet missed by the linker-flag discovery. Over-collection only forfeits a few
// harmless link libraries; under-collection would leave qllm_process_* /
// eshkol_sqlite_* unresolved in the produced binary.
static bool transitiveClosureRequiresAgentFfi(
    const std::filesystem::path& entry_source,
    const std::vector<char*>& include_paths)
{
    std::map<std::string, std::string> sources;  // canonical path -> bytes
    collectTransitiveSources(entry_source, include_paths, sources);
    for (const auto& entry : sources) {
        if (fileTextRequiresAgentFfi(entry.second, entry.first)) return true;
    }
    return false;
}

// ESH-0215: collect the canonical path of the entry file plus every source
// file reachable from it via (load "…") / (import "…") / (require module),
// for --emit-depfile. This walks the SAME graph — through the same
// resolve_module_path search order (referring dir, -I include paths, cwd,
// lib dir, $ESHKOL_PATH) — as transitiveSourceDigest() (fix/aot-stale-output,
// ESH-0183) uses to invalidate the `-r` run-cache; the two exist for
// different consumers (a build-system depfile vs. a persistent-cache key) so
// only the path is retained here, not the file bytes. The scan is
// deliberately generous: over-collection only adds a harmless extra
// prerequisite, whereas under-collection would resurrect the stale-object
// bug (Noesis BUGS-2026-07-04 #3/#5).
static void collectTransitiveSourcePaths(
    const std::filesystem::path& path,
    const std::vector<char*>& include_paths,
    std::vector<std::string>& order,
    std::set<std::string>& seen)
{
    std::error_code ec;
    std::string canon = std::filesystem::weakly_canonical(path, ec).string();
    if (canon.empty()) canon = path.string();
    if (!seen.insert(canon).second) {
        return;  // already visited
    }
    order.push_back(canon);

    std::string text = readFileBytes(path);
    if (text.empty()) return;

    std::string base_dir = path.parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t flen = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += flen;
            const size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise; strip stray quote/paren/quasiquote chars (mirrors the
            // require scan used by file_requires_agent_ffi / transitiveSourceDigest).
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty())
                    collectTransitiveSourcePaths(mp, include_paths, order, seen);
            }
        }
    }
}

// Escape a path for a Makefile-format depfile: Make treats a bare space as a
// prerequisite separator and '#' as a comment start, so both must be
// backslash-escaped; '$' begins a variable reference, so it is doubled.
static std::string escapeDepfilePath(const std::string& path) {
    std::string out;
    out.reserve(path.size());
    for (char c : path) {
        switch (c) {
        case ' ':
        case '#':
            out.push_back('\\');
            out.push_back(c);
            break;
        case '$':
            out.push_back('$');
            out.push_back('$');
            break;
        default:
            out.push_back(c);
        }
    }
    return out;
}

// ESH-0215: write a Makefile-format depfile (`target: prereq1 prereq2 …`,
// consumable via ninja's `DEPFILE` build-edge attribute or `make`'s
// `-include foo.d`) so a build system recompiles the emitted object when the
// entry source OR any file it transitively (load …)s / (import …)s /
// (require …)s changes. Without this, editing a (load …)ed dependency left
// the object's only tracked prerequisite (the entry file) unchanged, so
// ninja treated the object as up to date — the exact staleness Noesis
// BUGS-2026-07-04 items #3/#5 reported ("must rm the object and run ninja
// 2-3x, or silently ship a stale binary").
static bool writeDepfile(const std::string& depfile_path,
                         const std::string& target_path,
                         const std::string& entry_source,
                         const std::vector<char*>& include_paths) {
    std::vector<std::string> order;
    std::set<std::string> seen;
    collectTransitiveSourcePaths(entry_source, include_paths, order, seen);

    std::ofstream out(depfile_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        eshkol_error("Failed to write depfile: %s", depfile_path.c_str());
        return false;
    }

    // The left-hand target spelling is conventional (ninja documents that it
    // ignores the depfile's own target field and attaches the listed
    // prerequisites to the OUTPUT of the owning build edge instead), so the
    // caller-provided path is used verbatim rather than canonicalized.
    out << escapeDepfilePath(target_path) << ":";
    for (const auto& dep : order) {
        out << " \\\n  " << escapeDepfilePath(dep);
    }
    out << "\n";
    if (!out.good()) {
        eshkol_error("Failed to write depfile: %s", depfile_path.c_str());
        return false;
    }
    return true;
}

// ===== SYMBOL VISIBILITY HELPERS =====

// Collect exported symbols from provide declarations in ASTs
static std::set<std::string> collect_module_exports(const std::vector<eshkol_ast_t>& asts) {
    std::set<std::string> exports;
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_PROVIDE_OP) {
            for (uint64_t i = 0; i < ast.operation.provide_op.num_exports; i++) {
                exports.insert(ast.operation.provide_op.export_names[i]);
            }
        }
    }
    return exports;
}

// Collect all defined symbols from ASTs
static std::set<std::string> collect_defined_symbols(const std::vector<eshkol_ast_t>& asts) {
    std::set<std::string> defined;
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                defined.insert(ast.operation.define_op.name);
            }
        }
    }
    return defined;
}

static void register_r7rs_import_bindings(const eshkol_ast_t& require_ast,
                                          uint64_t module_index,
                                          const std::set<std::string>& exports) {
    const auto& require_op = require_ast.operation.require_op;
    if (module_index >= require_op.num_modules) return;
    std::set<std::string> excepts;
    if (require_op.import_except_names &&
        require_op.num_import_except_names &&
        require_op.import_except_names[module_index]) {
        for (uint64_t i = 0; i < require_op.num_import_except_names[module_index]; i++) {
            const char* name = require_op.import_except_names[module_index][i];
            if (name) {
                excepts.insert(name);
            }
        }
    }

    std::set<std::string> selected;
    if (require_op.import_only_names && require_op.num_import_only_names &&
        require_op.import_only_names[module_index]) {
        for (uint64_t i = 0; i < require_op.num_import_only_names[module_index]; ++i) {
            const char* name = require_op.import_only_names[module_index][i];
            if (name && exports.count(name)) selected.insert(name);
        }
    } else {
        selected = exports;
    }
    const std::string prefix = require_op.import_prefixes &&
        require_op.import_prefixes[module_index]
        ? require_op.import_prefixes[module_index] : std::string();
    for (const auto& exported : selected) {
        if (excepts.count(exported) > 0) continue;
        std::string imported = exported;
        if (require_op.import_rename_from && require_op.import_rename_to &&
            require_op.num_import_renames && require_op.import_rename_from[module_index]) {
            for (uint64_t i = 0; i < require_op.num_import_renames[module_index]; ++i) {
                if (require_op.import_rename_from[module_index][i] &&
                    std::string(require_op.import_rename_from[module_index][i]) == exported) {
                    imported = require_op.import_rename_to[module_index][i];
                    break;
                }
            }
        }
        const std::string alias = prefix + imported;
        if (alias != exported) g_import_bindings[alias] = exported;
    }
}

/**
 * @brief Resolves the module entries of one lowered `import`/`require` against
 *        the current compilation unit's own libraries, before any filesystem search.
 *
 * R7RS-small 5.6.1 makes a `define-library` form define its library for the
 * forms that follow it, so an `(import (my lib))` whose library was written
 * above it in this same unit must not be looked for on disk. Every entry the
 * frontend library registry already knows is dropped from @p require_ast in
 * place — the surviving entries are compacted to the front and `num_modules`
 * shrinks — leaving only the modules that really do have to come from a file.
 * A require whose entries were all satisfied this way ends up with zero
 * modules and loads nothing.
 *
 * Because the unit's library bodies are spliced into the top level of the same
 * program, importing one needs no code: the bindings are already there. The
 * only thing an import can still owe is its `prefix` aliases, which are
 * appended to @p aliases so the caller can place them at the import's own
 * position — after the definitions they name.
 *
 * @param require_ast An `ESHKOL_REQUIRE_OP` node, mutated in place.
 * @param aliases Receives `(define <prefix><name> <name>)` forms for any
 *   prefix import of a same-unit library.
 * @return The number of module entries left for the filesystem/precompiled path.
 */
static uint64_t resolve_unit_libraries_in_require(eshkol_ast_t& require_ast)
{
    auto& require_op = require_ast.operation.require_op;
    uint64_t kept = 0;

    for (uint64_t i = 0; i < require_op.num_modules; i++) {
        const char* raw_name = require_op.module_names[i];
        const std::set<std::string>* unit_exports =
            raw_name && !eshkol_stdlib_module_path(raw_name)
                ? eshkol::library_registry::exports(raw_name) : nullptr;

        if (unit_exports) {
            // Record the surface so a later duplicate import of the same
            // library sees the same exports a file-backed module would.
            g_symbol_table.registerModuleExports(raw_name, *unit_exports);
            register_r7rs_import_bindings(require_ast, i, *unit_exports);
            continue;
        }

        if (kept != i) {
            require_op.module_names[kept] = require_op.module_names[i];
            if (require_op.import_prefixes) {
                require_op.import_prefixes[kept] = require_op.import_prefixes[i];
            }
            if (require_op.import_except_names) {
                require_op.import_except_names[kept] = require_op.import_except_names[i];
            }
            if (require_op.num_import_except_names) {
                require_op.num_import_except_names[kept] = require_op.num_import_except_names[i];
            }
        }
        kept++;
    }

    require_op.num_modules = kept;
    return kept;
}

/**
 * @brief Registers this compilation unit's libraries and resolves its imports
 *        against them, for one top-level form.
 *
 * Walks @p form, descending through sequences because a lowered
 * `define-library` is a sequence whose own `import` clause must be resolved
 * against the libraries established before it. Registration and resolution
 * happen in the order the forms were written, which is what makes a library
 * usable below its definition and unusable above it.
 */
static void resolve_unit_libraries_in_form(eshkol_ast_t& form)
{
    if (form.type != ESHKOL_OP) return;

    if (form.operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < form.operation.sequence_op.num_expressions; i++) {
            resolve_unit_libraries_in_form(form.operation.sequence_op.expressions[i]);
        }
        return;
    }
    if (form.operation.op == ESHKOL_PROVIDE_OP) {
        eshkol::library_registry::define(form);
        return;
    }
    if (form.operation.op == ESHKOL_REQUIRE_OP) {
        resolve_unit_libraries_in_require(form);
    }
}

// Forward declaration for recursive reference updating
static void update_ast_references(eshkol_ast_t* ast,
                                  const std::map<std::string, std::string>& rename_map);

// Renaming carries a SCOPED rename map at each level (a binder shadows the
// names below it), so this walk stays recursive while the readers do not.  It
// therefore states its own budget: it consults the shared pass-depth budget
// and the native stack headroom at every level and reports an ordinary
// diagnostic instead of descending further.  Reading, and quoted data, have no
// depth limit at all (inc/eshkol/core/reader_limits.h).
static size_t g_update_ast_references_depth = 0;
static bool   g_update_ast_references_reported = false;

static bool update_ast_references_within_budget() {
    const size_t budget = eshkol_reader_max_pass_depth();
    const bool over_budget = (budget != 0 && g_update_ast_references_depth >= budget);
    if (!over_budget && eshkol_stack_headroom_ok()) return true;
    if (!g_update_ast_references_reported) {
        g_update_ast_references_reported = true;
        char message[320];
        eshkol_reader_depth_message("renaming references in a form",
                                    budget != 0 ? budget : g_update_ast_references_depth,
                                    message, sizeof(message));
        eshkol_error("%s", message);
    }
    return false;
}

namespace {
struct UpdateAstReferencesDepth {
    UpdateAstReferencesDepth() { ++g_update_ast_references_depth; }
    ~UpdateAstReferencesDepth() { --g_update_ast_references_depth; }
};
}  // namespace

// One node's worth of reference updating.  Children that inherit the SAME
// rename map are handed to the caller's worklist rather than descended into,
// so a chain of calls, a sequence or a quoted datum -- which is where nesting
// actually gets deep -- costs one worklist entry per level and no native stack
// at all.  Only a child that needs a SCOPED map (a definition's body, a
// lambda's body, a let's bindings and body: a binder shadows the names below
// it) is descended into, and that nesting is lexical.
static void update_ast_references_node(eshkol_ast_t* ast,
                                       const std::map<std::string, std::string>& rename_map,
                                       std::vector<eshkol_ast_t*>& pending) {

    switch (ast->type) {
        case ESHKOL_VAR: {
            if (ast->variable.id) {
                auto it = rename_map.find(ast->variable.id);
                if (it != rename_map.end()) {
                    ast->variable.id = eshkol_ast_string_copy(it->second);
                }
            }
            break;
        }

        case ESHKOL_OP: {
            switch (ast->operation.op) {
                case ESHKOL_CALL_OP:
                case ESHKOL_COND_OP:  // cond uses call_op structure
                case ESHKOL_IF_OP:    // if uses call_op structure
                    if (ast->operation.call_op.func) {
                        pending.push_back(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_AND_OP:
                case ESHKOL_OR_OP:
                    // NOTE: AND_OP/OR_OP use sequence_op structure, NOT call_op!
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        pending.push_back(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;

                case ESHKOL_DEFINE_OP: {
                    // Don't rename the definition name itself - that's handled separately
                    // But do update references in the body
                    const auto& def = ast->operation.define_op;
                    auto scoped_renames = rename_map;
                    if (def.is_function) {
                        for (uint64_t i = 0; def.parameters && i < def.num_params; i++) {
                            if (def.parameters[i].type == ESHKOL_VAR &&
                                def.parameters[i].variable.id) {
                                scoped_renames.erase(def.parameters[i].variable.id);
                            }
                        }
                        if (def.is_variadic && def.rest_param) {
                            scoped_renames.erase(def.rest_param);
                        }
                    }
                    update_ast_references(def.value, scoped_renames);
                    break;
                }

                case ESHKOL_LAMBDA_OP: {
                    const auto& lambda = ast->operation.lambda_op;
                    auto scoped_renames = rename_map;
                    for (uint64_t i = 0; lambda.parameters && i < lambda.num_params; i++) {
                        if (lambda.parameters[i].type == ESHKOL_VAR &&
                            lambda.parameters[i].variable.id) {
                            scoped_renames.erase(lambda.parameters[i].variable.id);
                        }
                    }
                    if (lambda.is_variadic && lambda.rest_param) {
                        scoped_renames.erase(lambda.rest_param);
                    }
                    update_ast_references(lambda.body, scoped_renames);
                    break;
                }

                case ESHKOL_LET_OP:
                case ESHKOL_LET_STAR_OP:
                case ESHKOL_LETREC_OP:
                case ESHKOL_LETREC_STAR_OP: {  // R7RS letrec* - used for internal defines
                    const auto& let = ast->operation.let_op;
                    auto body_renames = rename_map;
                    auto erase_binding_name = [](auto& scoped, const eshkol_ast_t& binding) {
                        if (binding.type == ESHKOL_CONS && binding.cons_cell.car &&
                            binding.cons_cell.car->type == ESHKOL_VAR &&
                            binding.cons_cell.car->variable.id) {
                            scoped.erase(binding.cons_cell.car->variable.id);
                        }
                    };
                    const bool recursive = ast->operation.op == ESHKOL_LETREC_OP ||
                                           ast->operation.op == ESHKOL_LETREC_STAR_OP;
                    const bool sequential = ast->operation.op == ESHKOL_LET_STAR_OP;

                    if (recursive) {
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            erase_binding_name(body_renames, let.bindings[i]);
                        }
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                update_ast_references(binding->cons_cell.cdr, body_renames);
                            } else {
                                update_ast_references(binding, body_renames);
                            }
                        }
                    } else if (sequential) {
                        auto initializer_renames = rename_map;
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                update_ast_references(binding->cons_cell.cdr,
                                                      initializer_renames);
                            } else {
                                update_ast_references(binding, initializer_renames);
                            }
                            erase_binding_name(initializer_renames, *binding);
                        }
                        body_renames = std::move(initializer_renames);
                    } else {
                        // Ordinary and named LET initializers are outside the new scope.
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                pending.push_back(binding->cons_cell.cdr);
                            } else {
                                pending.push_back(binding);
                            }
                            erase_binding_name(body_renames, *binding);
                        }
                    }
                    if (let.name) body_renames.erase(let.name);
                    if (let.body) update_ast_references(let.body, body_renames);
                    break;
                }

                case ESHKOL_SEQUENCE_OP:
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        pending.push_back(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;

                case ESHKOL_SET_OP:
                    // Update the target variable name
                    if (ast->operation.set_op.name) {
                        auto it = rename_map.find(ast->operation.set_op.name);
                        if (it != rename_map.end()) {
                            ast->operation.set_op.name = eshkol_ast_string_copy(it->second);
                        }
                    }
                    pending.push_back(ast->operation.set_op.value);
                    break;

                // Calculus operations - function + point (or expression)
                case ESHKOL_GRADIENT_OP:
                    if (ast->operation.gradient_op.function) {
                        pending.push_back(ast->operation.gradient_op.function);
                    }
                    if (ast->operation.gradient_op.point) {
                        pending.push_back(ast->operation.gradient_op.point);
                    }
                    break;

                case ESHKOL_DERIVATIVE_OP:
                    if (ast->operation.derivative_op.function) {
                        pending.push_back(ast->operation.derivative_op.function);
                    }
                    if (ast->operation.derivative_op.point) {
                        pending.push_back(ast->operation.derivative_op.point);
                    }
                    break;

                case ESHKOL_DIRECTIONAL_DERIV_OP:
                    if (ast->operation.directional_deriv_op.function) {
                        pending.push_back(ast->operation.directional_deriv_op.function);
                    }
                    if (ast->operation.directional_deriv_op.point) {
                        pending.push_back(ast->operation.directional_deriv_op.point);
                    }
                    if (ast->operation.directional_deriv_op.direction) {
                        pending.push_back(ast->operation.directional_deriv_op.direction);
                    }
                    break;

                case ESHKOL_JACOBIAN_OP:
                    if (ast->operation.jacobian_op.function) {
                        pending.push_back(ast->operation.jacobian_op.function);
                    }
                    if (ast->operation.jacobian_op.point) {
                        pending.push_back(ast->operation.jacobian_op.point);
                    }
                    break;

                case ESHKOL_HESSIAN_OP:
                    if (ast->operation.hessian_op.function) {
                        pending.push_back(ast->operation.hessian_op.function);
                    }
                    if (ast->operation.hessian_op.point) {
                        pending.push_back(ast->operation.hessian_op.point);
                    }
                    break;

                case ESHKOL_DIVERGENCE_OP:
                    if (ast->operation.divergence_op.function) {
                        pending.push_back(ast->operation.divergence_op.function);
                    }
                    if (ast->operation.divergence_op.point) {
                        pending.push_back(ast->operation.divergence_op.point);
                    }
                    break;

                case ESHKOL_CURL_OP:
                    if (ast->operation.curl_op.function) {
                        pending.push_back(ast->operation.curl_op.function);
                    }
                    if (ast->operation.curl_op.point) {
                        pending.push_back(ast->operation.curl_op.point);
                    }
                    break;

                case ESHKOL_LAPLACIAN_OP:
                    if (ast->operation.laplacian_op.function) {
                        pending.push_back(ast->operation.laplacian_op.function);
                    }
                    if (ast->operation.laplacian_op.point) {
                        pending.push_back(ast->operation.laplacian_op.point);
                    }
                    break;

                case ESHKOL_DIFF_OP:
                    if (ast->operation.diff_op.expression) {
                        pending.push_back(ast->operation.diff_op.expression);
                    }
                    break;

                // call_op structure operations (same as CALL_OP handler)
                case ESHKOL_WHEN_OP:
                case ESHKOL_UNLESS_OP:
                case ESHKOL_DO_OP:
                case ESHKOL_CASE_OP:
                case ESHKOL_QUASIQUOTE_OP:
                case ESHKOL_UNQUOTE_OP:
                case ESHKOL_UNQUOTE_SPLICING_OP:
                    if (ast->operation.call_op.func) {
                        pending.push_back(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_QUOTE_OP:
                    // Quoted symbols are data and must retain their spelling.
                    break;

                // Control flow operations
                case ESHKOL_DYNAMIC_WIND_OP:
                    if (ast->operation.dynamic_wind_op.before) {
                        pending.push_back(ast->operation.dynamic_wind_op.before);
                    }
                    if (ast->operation.dynamic_wind_op.thunk) {
                        pending.push_back(ast->operation.dynamic_wind_op.thunk);
                    }
                    if (ast->operation.dynamic_wind_op.after) {
                        pending.push_back(ast->operation.dynamic_wind_op.after);
                    }
                    break;

                case ESHKOL_CALL_CC_OP:
                    if (ast->operation.call_cc_op.proc) {
                        pending.push_back(ast->operation.call_cc_op.proc);
                    }
                    break;

                case ESHKOL_GUARD_OP: {
                    for (uint64_t i = 0; i < ast->operation.guard_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.guard_op.body[i]);
                    }
                    for (uint64_t i = 0; i < ast->operation.guard_op.num_clauses; i++) {
                        pending.push_back(&ast->operation.guard_op.clauses[i]);
                    }
                    break;
                }

                case ESHKOL_RAISE_OP:
                    if (ast->operation.raise_op.exception) {
                        pending.push_back(ast->operation.raise_op.exception);
                    }
                    break;

                case ESHKOL_VALUES_OP:
                    for (uint64_t i = 0; i < ast->operation.values_op.num_values; i++) {
                        pending.push_back(&ast->operation.values_op.expressions[i]);
                    }
                    break;

                case ESHKOL_CALL_WITH_VALUES_OP:
                    if (ast->operation.call_with_values_op.producer) {
                        pending.push_back(ast->operation.call_with_values_op.producer);
                    }
                    if (ast->operation.call_with_values_op.consumer) {
                        pending.push_back(ast->operation.call_with_values_op.consumer);
                    }
                    break;

                case ESHKOL_MATCH_OP: {
                    if (ast->operation.match_op.expr) {
                        pending.push_back(ast->operation.match_op.expr);
                    }
                    for (uint64_t i = 0; i < ast->operation.match_op.num_clauses; i++) {
                        if (ast->operation.match_op.clauses[i].guard) {
                            pending.push_back(ast->operation.match_op.clauses[i].guard);
                        }
                        if (ast->operation.match_op.clauses[i].body) {
                            pending.push_back(ast->operation.match_op.clauses[i].body);
                        }
                    }
                    break;
                }

                // Memory management operations - FIXED: with_region_op.body is an array
                case ESHKOL_WITH_REGION_OP:
                    for (uint64_t i = 0; i < ast->operation.with_region_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.with_region_op.body[i]);
                    }
                    break;

                case ESHKOL_OWNED_OP:
                    pending.push_back(ast->operation.owned_op.value);
                    break;

                case ESHKOL_MOVE_OP:
                    pending.push_back(ast->operation.move_op.value);
                    break;

                // FIXED: borrow_op.body is an array
                case ESHKOL_BORROW_OP:
                    if (ast->operation.borrow_op.value) {
                        pending.push_back(ast->operation.borrow_op.value);
                    }
                    for (uint64_t i = 0; i < ast->operation.borrow_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.borrow_op.body[i]);
                    }
                    break;

                case ESHKOL_SHARED_OP:
                    pending.push_back(ast->operation.shared_op.value);
                    break;

                case ESHKOL_WEAK_REF_OP:
                    pending.push_back(ast->operation.weak_ref_op.value);
                    break;

                // Logic/consciousness operations use call_op structure
                case ESHKOL_UNIFY_OP:
                case ESHKOL_MAKE_SUBST_OP:
                case ESHKOL_WALK_OP:
                case ESHKOL_MAKE_FACT_OP:
                case ESHKOL_MAKE_KB_OP:
                case ESHKOL_KB_ASSERT_OP:
                case ESHKOL_KB_QUERY_OP:
                case ESHKOL_LOGIC_VAR_PRED_OP:
                case ESHKOL_SUBSTITUTION_PRED_OP:
                case ESHKOL_KB_PRED_OP:
                case ESHKOL_FACT_PRED_OP:
                case ESHKOL_FACTOR_GRAPH_PRED_OP:
                case ESHKOL_WORKSPACE_PRED_OP:
                case ESHKOL_MAKE_FACTOR_GRAPH_OP:
                case ESHKOL_FG_ADD_FACTOR_OP:
                case ESHKOL_FG_INFER_OP:
                case ESHKOL_FG_UPDATE_CPT_OP:
                case ESHKOL_FREE_ENERGY_OP:
                case ESHKOL_EXPECTED_FREE_ENERGY_OP:
                case ESHKOL_MAKE_WORKSPACE_OP:
                case ESHKOL_WS_REGISTER_OP:
                case ESHKOL_WS_STEP_OP:
                case ESHKOL_DNC_MAKE_OP:
                case ESHKOL_DNC_CONTENT_ADDR_OP:
                case ESHKOL_DNC_LOC_ADDR_OP:
                case ESHKOL_DNC_READ_OP:
                case ESHKOL_DNC_WRITE_OP:
                case ESHKOL_DNC_ALLOC_WEIGHTS_OP:
                case ESHKOL_DNC_READ_GRAD_OP:
                case ESHKOL_DNC_PRED_OP:
                case ESHKOL_SDNC_PROGRAM_OP:
                case ESHKOL_SDNC_RUN_OP:
                case ESHKOL_SDNC_WEIGHT_GRAD_OP:
                case ESHKOL_SDNC_PARAMS_OP:
                case ESHKOL_SDNC_SET_PARAMS_OP:
                case ESHKOL_SDNC_IMPROVE_OP:
                case ESHKOL_SDNC_PRED_OP:
                    // Consciousness-engine ops use call_op semantics — they
                    // codegen as direct function calls with the same arg
                    // shape as ESHKOL_CALL_OP.
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_EXTERN_OP:
                    // ESHKOL_EXTERN_OP uses `extern_op` in the union (name /
                    // real_name / return_type / parameters / num_params),
                    // NOT `call_op`. Reading call_op.num_vars here dereferenced
                    // extern_op.return_type (a char*) as a uint64_t length and
                    // walked off into uninitialised memory — SIGSEGV in every
                    // private-extern-bearing module under process_requires +
                    // rename_private_symbols.
                    for (uint64_t i = 0; i < ast->operation.extern_op.num_params; i++) {
                        pending.push_back(&ast->operation.extern_op.parameters[i]);
                    }
                    break;

                default:
                    eshkol_debug("update_ast_references: unhandled op type %d", ast->operation.op);
                    break;
            }
            break;
        }

        case ESHKOL_CONS:
            // Traverse cons cells
            if (ast->cons_cell.car) {
                pending.push_back(ast->cons_cell.car);
            }
            if (ast->cons_cell.cdr) {
                pending.push_back(ast->cons_cell.cdr);
            }
            break;

        default:


            // Literals, etc. - no update needed
            break;
    }
}

// Update references throughout an AST.  Same-scope children are drained from
// an explicit worklist; scoped children re-enter here with their own map, and
// that lexical nesting is what the budget above governs.
static void update_ast_references(eshkol_ast_t* ast,
                                  const std::map<std::string, std::string>& rename_map) {
    if (!ast) return;
    if (!update_ast_references_within_budget()) return;
    UpdateAstReferencesDepth depth_level;
    std::vector<eshkol_ast_t*> pending;
    pending.push_back(ast);
    while (!pending.empty()) {
        eshkol_ast_t* node = pending.back();
        pending.pop_back();
        if (node) update_ast_references_node(node, rename_map, pending);
    }
}

// Rename private (non-exported) symbols in module ASTs
static void rename_private_symbols(std::vector<eshkol_ast_t>& asts,
                                   const std::string& module_name,
                                   const std::set<std::string>& exports,
                                   bool debug_mode) {
    // Build rename map: private_name -> mangled_name
    std::map<std::string, std::string> rename_map;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                std::string name = ast.operation.define_op.name;
                // Only rename if not exported
                if (exports.count(name) == 0) {
                    std::string mangled = ModuleSymbolTable::getPrivateName(module_name, name);
                    rename_map[name] = mangled;

                    if (debug_mode) {
                        eshkol_debug("  Renaming private symbol '%s' -> '%s'",
                                    name.c_str(), mangled.c_str());
                    }
                }
            }
        }
    }

    if (rename_map.empty()) {
        return;  // No private symbols to rename
    }

    // Apply renames: first rename definitions, then update all references
    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                auto it = rename_map.find(ast.operation.define_op.name);
                if (it != rename_map.end()) {
                    ast.operation.define_op.name = eshkol_ast_string_copy(it->second);
                }
            }
        }
        // Update all references in this AST
        update_ast_references(&ast, rename_map);
    }
}

// ===== END SYMBOL VISIBILITY HELPERS =====

// Process require statements (new module system)
static void process_requires(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode)
{

    flatten_top_level_sequences(asts);

    // Note every library this unit is going to define but has not defined yet,
    // so an import that precedes its `define-library` can be reported as the
    // forward reference it is instead of as a missing file.
    eshkol::library_registry::planUnit(asts);

    std::vector<eshkol_ast_t> new_asts;
    std::vector<eshkol_ast_t> required_asts;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            // Resolution order, step 1: libraries this compilation unit defines
            // itself (R7RS-small 5.6.1). Entries satisfied here are removed from
            // the node, so the loop below only ever sees modules that genuinely
            // have to come from the precompiled set or the search path. Their
            // prefix aliases land in `new_asts`, i.e. at the import's own
            // position, which is below the library body they name.
            resolve_unit_libraries_in_require(ast);

            // Process each required module
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                std::string module_name = ast.operation.require_op.module_names[i];

                // Eshkol OS Phase U3: enforce three-tier stdlib partition
                // admission before any module is resolved or loaded. Under
                // freestanding profiles, only freestanding-pure stdlib modules
                // and user modules are admitted; os-userspace-oalr and
                // hosted-os modules are rejected fail-closed.
                const auto partition =
                    eshkol::stdlib_partition::classify_stdlib_module(module_name);
                if (!eshkol::stdlib_partition::partition_allowed_for_profile(
                        partition, g_active_execution_profile)) {
                    const char* admission_hint =
                        (g_active_execution_profile ==
                         eshkol::profile::ExecutionProfile::EshkolOsUser)
                            ? "profile 'eshkol-os-user' admits 'freestanding-pure', 'os-userspace-oalr', and user modules"
                            : "freestanding profiles admit only 'freestanding-pure' and user modules";
                    eshkol_error(
                        "Module '%s' belongs to stdlib partition '%s', which is forbidden under execution profile '%s' (%s)",
                        module_name.c_str(),
                        eshkol::stdlib_partition::partition_name(partition),
                        eshkol::profile::get(g_active_execution_profile).name,
                        admission_hint);
                    g_module_load_failed = true;
                    continue;
                }

                // Check if this module is pre-compiled (e.g., from stdlib.o)
                bool is_precompiled = using_precompiled_stdlib &&
                                      eshkol_module_is_precompiled(module_name.c_str());

                if (is_precompiled) {
                    // For pre-compiled modules, we parse to get function declarations
                    // but strip the bodies. The actual code comes from the .o file.
                    std::string module_path = resolve_module_path(module_name, base_dir);
                    if (module_path.empty()) {
                        if (debug_mode) {
                            eshkol_info("Using precompiled module %s without source declarations",
                                        module_name.c_str());
                        }
                        continue;
                    }
                    recordStrictSourceIdentity(module_path);

                    if (debug_mode) {
                        eshkol_info("Module %s is pre-compiled - loading declarations from %s", module_name.c_str(), module_path.c_str());
                    }

                    // Load the module to get function declarations
                    std::vector<eshkol_ast_t> module_asts;
                    load_file_asts(module_path, module_asts, debug_mode);

                    if (module_asts.empty()) {
                        continue;
                    }

                    // These name pointers originate in declarations belonging
                    // to the identity-validated precompiled stdlib closure.
                    // Only the closed scalar-primitive allowlist may use this
                    // provenance to avoid a false UNKNOWN effect summary.
                    recordVerifiedStdlibScalarPrimitives(module_asts);

                    // Collect module exports BEFORE processing requires (process_requires may modify ASTs)
                    std::set<std::string> module_exports = collect_module_exports(module_asts);
                    // A precompiled object can execute a body different from
                    // the parsed declarations, so source identity cannot
                    // authenticate its runtime effects.
                    recordOpaqueResourceModule(module_name);
                    std::set<std::string> module_defined_symbols = collect_defined_symbols(module_asts);
                    std::set<std::string> r7rs_alias_sources =
                        module_exports.empty() ? module_defined_symbols : module_exports;
                    // Register the importable surface for later duplicate import sets.
                    g_symbol_table.registerModuleExports(module_name, r7rs_alias_sources);
                    if (debug_mode) {
                        std::string exp_str;
                        for (const auto& e : module_exports) {
                            if (!exp_str.empty()) exp_str += ", ";
                            exp_str += e;
                        }
                        eshkol_debug("Module provides: %s (count=%zu)", exp_str.c_str(), module_exports.size());
                    }

                    // Recursively process requires in the module (they're also pre-compiled)
                    std::string module_dir = std::filesystem::path(module_path).parent_path().string();
                    process_requires(module_asts, module_dir, debug_mode);

                    // Extract function/variable definitions for external linkage
                    // After process_requires, module_asts contains:
                    //   - ASTs from sub-required modules (already marked external)
                    //   - This module's ASTs (need to check against module_exports)
                    // The actual code/data will come from stdlib.o at link time
                    for (auto& module_ast : module_asts) {
                        if (module_ast.type == ESHKOL_OP &&
                            module_ast.operation.op == ESHKOL_DEFINE_OP) {
                            const char* sym_name = module_ast.operation.define_op.name;
                            if (!sym_name) continue;

                            // Only export if symbol is public (in provides list) OR already external
                            // Already-external symbols come from sub-required modules
                            // Private symbols have been/will be renamed with module prefix
                            bool already_external = module_ast.operation.define_op.is_external;
                            bool is_public = already_external || module_exports.empty() || module_exports.count(sym_name) > 0;
                            if (debug_mode) {
                                eshkol_debug("  Check symbol %s: exports_empty=%d, in_exports=%d, is_public=%d",
                                            sym_name, (int)module_exports.empty(),
                                            (int)(module_exports.count(sym_name) > 0), (int)is_public);
                            }
                            if (!is_public) {
                                if (debug_mode) {
                                    eshkol_debug("  Skipping private symbol: %s", sym_name);
                                }
                                continue;
                            }

                            if (module_ast.operation.define_op.is_function) {
                                // Mark as external function (body will come from .o file)
                                module_ast.operation.define_op.is_external = 1;
                                required_asts.push_back(module_ast);
                                if (debug_mode) {
                                    eshkol_info("  External function: %s", sym_name);
                                }
                            } else {
                                // Export PUBLIC variable as external
                                // Only public variables (in provides) need external declarations
                                module_ast.operation.define_op.is_external = 1;
                                required_asts.push_back(module_ast);
                                if (debug_mode) {
                                    eshkol_info("  External variable: %s", sym_name);
                                }
                            }
                        }
                    }
                    register_r7rs_import_bindings(ast, i, r7rs_alias_sources);
                    continue;
                }

                std::string module_path = resolve_module_path(module_name, base_dir);

                if (module_path.empty()) {
                    uint32_t defined_at = 0;
                    if (eshkol::library_registry::plannedLater(module_name, &defined_at)) {
                        // The library exists in this unit but below the import.
                        // R7RS-small 5.6.1 defines a library by its
                        // `define-library` form, so nothing is defined until
                        // that form has been read: importing it earlier is a
                        // forward reference, not a search-path problem.
                        eshkol_error("Module '%s' not found: its define-library form is at "
                                     "line %u, below this import", module_name.c_str(),
                                     defined_at);
                        eshkol_error("  A library must be defined before it is imported "
                                     "(R7RS-small 5.6.1); move the define-library above "
                                     "the import, or put the library in its own file.");
                        g_module_load_failed = true;
                        continue;
                    }
                    eshkol_error("Module '%s' not found", module_name.c_str());
                    eshkol_error("  Referring directory: %s", base_dir.c_str());
                    // ESH-0361: record the unresolved dependency so the driver can
                    // refuse to emit a program that silently dropped it. Keep the
                    // `continue` so every missing module is listed, not just the
                    // first.
                    g_module_load_failed = true;
                    continue;
                }
                recordStrictSourceIdentity(module_path);

                if (debug_mode) {
                    eshkol_info("Requiring module '%s' from: %s", module_name.c_str(), module_path.c_str());
                }

                // Normalize path for cycle detection
                std::string norm_path = std::filesystem::canonical(module_path).string();

                // Circular dependency detection: if this module is currently being loaded
                // higher up the call stack AND hasn't been fully loaded yet, we have a cycle.
                // If it's already in imported_files, it's fully loaded — not a cycle.
                if (g_loading_modules.count(norm_path) && !imported_files.count(norm_path)) {
                    eshkol_error("Circular dependency detected: module '%s' requires itself (directly or indirectly)",
                                module_name.c_str());
                    continue;
                }
                g_loading_modules.insert(norm_path);

                // Load the module file
                std::vector<eshkol_ast_t> module_asts;
                load_file_asts(module_path, module_asts, debug_mode);

                // Skip if module was already loaded (detected by load_file_asts)
                if (module_asts.empty()) {
                    register_r7rs_import_bindings(
                        ast, i, g_symbol_table.exportsFor(module_name));
                    g_loading_modules.erase(norm_path);
                    continue;
                }

                // Collect exports from this module BEFORE processing sub-modules
                std::set<std::string> exports = collect_module_exports(module_asts);
                if (const sr::ModuleContract* resource_contract =
                        recordResourceModuleIdentity(module_name, module_path, exports))
                    recordTrustedResourceDefinitions(module_asts, *resource_contract);
                std::set<std::string> defined_symbols = collect_defined_symbols(module_asts);
                const bool inline_load = ast.operation.require_op.is_load;
                std::set<std::string> r7rs_alias_sources =
                    inline_load ? defined_symbols
                                : (exports.empty() ? defined_symbols : exports);

                // Register the importable surface for later duplicate import sets.
                g_symbol_table.registerModuleExports(module_name, r7rs_alias_sources);

                if (debug_mode && !exports.empty()) {
                    std::string exp_str;
                    for (const auto& e : exports) {
                        if (!exp_str.empty()) exp_str += ", ";
                        exp_str += e;
                    }
                    eshkol_info("Module '%s' exports: [%s]", module_name.c_str(), exp_str.c_str());
                }

                // Establish the documented module boundary before recursively
                // loading dependencies. The module's own references are then
                // rewritten while they are still separate from dependency ASTs.
                if (!inline_load && !exports.empty()) {
                    eshkol::rename_private_symbols(module_asts, module_name,
                                                   exports);
                }

                // Recursively process requires in the loaded module
                std::string module_dir = std::filesystem::path(module_path).parent_path().string();
                process_requires(module_asts, module_dir, debug_mode);

                // Also process legacy imports
                process_imports(module_asts, module_dir, debug_mode);

                // Add module ASTs
                for (auto& module_ast : module_asts) {
                    required_asts.push_back(module_ast);
                }
                register_r7rs_import_bindings(ast, i, r7rs_alias_sources);

                // Remove from loading stack (module fully processed)
                g_loading_modules.erase(norm_path);
            }
            // Don't add the require statement itself to new_asts
        } else if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_PROVIDE_OP) {
            // A lowered `define-library` ends in a marker provide carrying the
            // library's name: reaching it here is what establishes the library
            // for every import processed after this point. A plain
            // `(provide ...)` carries no name and registers nothing.
            eshkol::library_registry::define(ast);

            // For now, we just skip provide statements
            // Full symbol visibility will be implemented later
            if (debug_mode) {
                std::string exports;
                for (uint64_t i = 0; i < ast.operation.provide_op.num_exports; i++) {
                    if (i > 0) exports += ", ";
                    exports += ast.operation.provide_op.export_names[i];
                }
                eshkol_debug("Module provides: %s", exports.c_str());
            }
            // Don't add provide to final ASTs
        } else {
            update_ast_references(&ast, g_import_bindings);
            new_asts.push_back(ast);
        }
    }

    // Prepend required modules before the current file's ASTs
    asts.clear();
    for (auto& ast : required_asts) {
        asts.push_back(ast);
    }
    g_module_ast_prefix_count = required_asts.size();
    for (auto& ast : new_asts) {
        asts.push_back(ast);
    }
}

/* `(command-line)` reads these globals from libeshkol-static.
 * They default to zero/null (weak linkage in arena_memory.cpp) since
 * the runtime supports being embedded with no real main. eshkol-run
 * is a real main, so we publish argc/argv here at startup so user
 * scripts under `-e`, `-r`, or compile-and-link see the actual
 * command line instead of an empty list. The full argv is published
 * (including argv[0] = the eshkol-run binary path); user-script args
 * begin at argv[optind+1] after argument parsing. */
extern "C" {
    extern int32_t __eshkol_argc;
    extern char**  __eshkol_argv;
}

/* LeakSanitizer policy for eshkol-run.
 *
 * eshkol-run is a one-shot batch compiler: parse → typecheck → codegen
 * → emit object → exit. AST node arrays (every `new eshkol_ast_t[N]` in
 * lib/frontend/parser.cpp) are owned by the AST tree and intentionally
 * never freed — process exit reaps them, the convention clang, rustc and
 * gcc use for their internal IRs. AST *string payloads* are different:
 * they have one owner, the rooted arena in inc/eshkol/frontend/ast_strings.h
 * (ADR-0021), which main() tears down on return, so none of them is a leak
 * or needs a suppression.
 *
 * This hook USED TO return "exitcode=0", which made LeakSanitizer print
 * exit-time leaks without failing on them. The intent was to keep the
 * known AST retention above from turning the ASan lane red. The effect
 * was that NO leak could ever turn it red: measured on this branch, a
 * hello-world `eshkol-run hello.esk -o hello` reported 248 387 bytes
 * leaked in 28 748 allocations and still exited 0. Arming detect_leaks=1
 * in CI (ADR-0010 gap A12) did not change that by itself — the detector
 * ran, printed, and was overruled here, inside the binary, where no CI
 * configuration could see it. A gate that cannot fail is not a gate.
 *
 * exitcode is therefore no longer overridden: a leak now fails the
 * process, and the known-acceptable retention is named site-by-site,
 * with a reason per entry, in .icc/lsan-suppressions.txt. Adding a new
 * unfreed allocation outside those named sites now turns the lane red,
 * which is the whole purpose of running the detector.
 *
 * report_objects is likewise no longer forced on: it expanded a single
 * hello-world report from ~2 800 lines to 148 231, which is what a CI
 * log has to carry before anyone can read the one stack that matters.
 *
 * The remaining suppression entries retire when the AST gains a proper
 * destructor (epic #182 / the arena-backed AST refactor). */
/* clang exposes __has_feature; gcc does not (and using it as
 * `defined(__has_feature)` works on clang but mis-parses on gcc).
 * Detect each compiler's sanitizer macro independently. */
#ifndef ESHKOL_HAS_ASAN
# if defined(__SANITIZE_ADDRESS__)
#  define ESHKOL_HAS_ASAN 1
# elif defined(__clang__)
#  if defined(__has_feature)
#   if __has_feature(address_sanitizer) || __has_feature(leak_sanitizer)
#    define ESHKOL_HAS_ASAN 1
#   endif
#  endif
# endif
#endif

#ifdef ESHKOL_HAS_ASAN
/**
 * LeakSanitizer options hook, picked up automatically by the LSan runtime.
 *
 * Quiets suppression-list echoing only. It deliberately does NOT set
 * `exitcode` (a leak must fail the process) and does NOT set
 * `report_objects` (the per-object address dump is unreadable in CI logs);
 * see the block comment above for the measurements behind both. Anything
 * set here is still overridable by LSAN_OPTIONS in the environment.
 */
extern "C" const char* __lsan_default_options(void) {
    return "print_suppressions=0";
}
#endif

/* ---------------------------------------------------------------------------
 * Driver-lifetime string storage.
 *
 * `compiled_files` and `output` hold `char*` of MIXED ownership: some entries
 * are `argv[]`/`optarg` slices the driver must not free, others were
 * `strdup()`ed here. That mix is why nothing ever freed them — you cannot free
 * a vector half of whose elements belong to the C runtime — so every
 * driver-synthesised path string leaked, unreachable, for the process lifetime.
 *
 * These strings genuinely ARE needed until the driver exits (they name the
 * objects handed to the linker at the very end of main). The fix is therefore
 * not to free them earlier but to give them a real owner: a function-local
 * static deque. `std::deque` is required rather than `std::vector` because
 * push_back on a vector may reallocate and move its elements, and a short
 * std::string keeps its bytes INSIDE the string object (SSO) — so a vector
 * regrow would dangle every `c_str()` already handed out. deque::push_back
 * never invalidates references to existing elements.
 *
 * The store is reachable from a static root, so this retention is visible to
 * LeakSanitizer as live memory rather than as a leak. That is the point: the
 * memory is intentionally process-lifetime, and it should be *rooted*, not
 * *suppressed*. No suppression entry is needed for any of these sites.
 * ------------------------------------------------------------------------- */
static const char* intern_driver_string(const std::string& s) {
    static std::deque<std::string> storage;
    storage.push_back(s);
    return storage.back().c_str();
}

/* Same idea for the one `char**` the driver synthesises: the implicit
 * `(require stdlib)` AST node needs a stable array-of-one module name. */
static char** intern_driver_module_name_array(const std::string& name) {
    static std::deque<std::vector<char*>> storage;
    // The element is an AST string payload, so its text comes from the AST
    // string owner like every other name on a node; only the array is here.
    storage.push_back({eshkol_ast_string_copy(name)});
    return storage.back().data();
}

// Whether a native artifact is linked in a staging directory and renamed onto
// its output. A Windows debug build is linked in place: its debug database is
// named and located from the link's own output path.
static bool native_output_uses_staging(bool debug_info) {
#ifdef _WIN32
    return !debug_info;
#else
    (void)debug_info;
    return true;
#endif
}

// Own only the files this driver creates for a native build: the scratch
// object it compiles before the link and the staging directory the linker
// writes into. Entries in compiled_files may be caller-owned object files.
// Naming, liveness and reclaim rules live in driver_output_ownership.h.
struct OwnedLinkTemporaryObjects {
    std::vector<std::string> paths;
    eshkol::driver::OutputClaim claim;
    eshkol::driver::StagedOutput staged;

    // False once a build is known to have no claim and no staging: the output
    // is a device or other non-regular file, written in place.
    bool owns_output = true;

    // How long a compile waits for another live compile of the same output.
    // ESHKOL_OUTPUT_CLAIM_WAIT_SECONDS overrides the bound; 0 does not wait.
    static unsigned claim_wait_seconds() {
        if (const char* text = std::getenv("ESHKOL_OUTPUT_CLAIM_WAIT_SECONDS")) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(text, &end, 10);
            if (end != text && *end == '\0' && value <= 86400ul) {
                return static_cast<unsigned>(value);
            }
        }
        return 30;
    }

    // Take ownership of @p output for this build and clear what a driver that
    // no longer exists left beside it. Another live compile of the same output
    // is waited for, up to the bound; answers false, with the reason logged,
    // when it still owns the output after that.
    bool claim_output(const std::string& output) {
        using Result = eshkol::driver::OutputClaim::Result;
        if (!eshkol::driver::output_admits_ownership(output)) {
            owns_output = false;
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(claim_wait_seconds());
        Result result = claim.acquire(output);
        bool announced = false;
        while ((result == Result::HeldElsewhere || result == Result::TryAgain) &&
               std::chrono::steady_clock::now() < deadline) {
            if (!announced && result == Result::HeldElsewhere) {
                eshkol_info("Waiting for another compile that is producing %s", output.c_str());
                announced = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            result = claim.acquire(output);
        }
        if (result == Result::HeldElsewhere) {
            eshkol_error("Another compile is producing %s; it owns that output until it finishes",
                         output.c_str());
            return false;
        }
        if (result == Result::TryAgain) {
            eshkol_error("Cannot claim output %s: the system had no file lock to give within the wait",
                         output.c_str());
            return false;
        }
        if (result == Result::NotSupported) {
            // Staging and the single rename still apply: the artifact is whole.
            eshkol_info("No file lock is available beside %s; compiling without an output claim",
                        output.c_str());
            eshkol::driver::reclaim_abandoned(output);
            return true;
        }
        if (result == Result::Unavailable) {
            eshkol_error("Cannot claim output %s: its directory does not admit a new file",
                         output.c_str());
            return false;
        }
        eshkol::driver::reclaim_abandoned(output);
        return true;
    }

    // Create this process's scratch object for @p output. Answers its path,
    // or an empty string when the directory does not admit a new file.
    std::string reserve_for(const std::string& output) {
        const std::filesystem::path out(output);
        for (int attempt = 0; attempt < 16; ++attempt) {
            std::filesystem::path candidate = out;
            candidate.replace_filename(eshkol::driver::scratch_object_name(
                out.filename().string(), eshkol::driver::current_process_id(),
                eshkol::driver::detail::next_sequence()));
            const std::string path = candidate.generic_string();
            // Exclusive creation: an existing file of this name is not ours.
            FILE* file = std::fopen(path.c_str(), "wbx");
            if (file) {
                paths.push_back(path);
                std::fclose(file);
                return path;
            }
            if (errno != EEXIST) break;
        }
        return {};
    }

    // Where the linker should write so that @p output appears in one step.
    // Answers @p output itself when staging is not used for this build.
    std::string stage_for(const std::string& output, bool use_staging) {
        if (!use_staging || !owns_output) return output;
        staged = eshkol::driver::stage_output(output);
        if (!staged.valid()) return {};
        paths.push_back(staged.directory.generic_string());
        return staged.artifact.generic_string();
    }

    // Move the staged artifact onto its output. True when nothing was staged.
    bool publish() {
        if (!staged.valid()) return true;
        const bool ok = eshkol::driver::publish_staged_output(staged);
        staged = {};
        return ok;
    }

    // Remove the scratch files. The claim stays until the driver is done with
    // the output; the destructor gives it up on every return path.
    void cleanup() {
        for (const auto& path : paths) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
        paths.clear();
        staged = {};
    }

    ~OwnedLinkTemporaryObjects() { cleanup(); }
};



/* The compiler's own body; main() below gives it an allocation boundary. */
static int eshkol_run_main(int argc, char **argv);

/**
 * @brief Entry point.
 *
 * Reading has no depth limit, so a datum nests until memory runs out; when it
 * does, that is reported as an ordinary error with a nonzero exit status
 * rather than ending the process abruptly. The reader has its own boundary
 * (eshkol_parse_next_ast_from_stream); this one covers every later pass, so
 * the compiler always leaves a diagnostic behind.
 */
int main(int argc, char **argv)
{
    // LLVM reports an allocation it cannot satisfy through its own fatal-error
    // path, which ends the process rather than raising. Routing it here makes
    // running out of memory inside code generation the same ordinary,
    // positioned diagnostic it is inside the reader.
    llvm::install_bad_alloc_error_handler(
        [](void*, const char* reason, bool) {
            eshkol_error("out of memory generating code (%s): this program "
                         "needs more memory than this process has. Nesting "
                         "depth is bounded by memory, not by a limit; the "
                         "input-size cap is configurable with "
                         "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N",
                         reason ? reason : "allocation failed");
            std::exit(1);
        },
        nullptr);
    llvm::install_fatal_error_handler(
        [](void*, const char* reason, bool) {
            eshkol_error("code generation could not continue: %s",
                         reason ? reason : "no reason given");
            std::exit(1);
        },
        nullptr);

    try {
        return eshkol_run_main(argc, argv);
    } catch (const std::bad_alloc&) {
        eshkol_error("out of memory: this program needs more memory than this "
                     "process has. Nesting depth is bounded by memory, not by "
                     "a limit; the input-size cap is configurable with "
                     "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N");
        return 1;
    }
}

static int eshkol_run_main(int argc, char **argv)
{
    g_verified_resource_modules.clear();
    g_resource_contracts.untrusted_modules.clear();
    g_resource_contracts.definitions.clear();
    g_verified_stdlib_artifact_identity = false;
    g_resource_contracts.scalar_primitives.clear();
    g_resource_contracts.stdlib_contracts.clear();
    g_strict_source_identities.clear();
    g_strict_source_identity_conflict = false;
    g_capture_strict_source_identity = false;
#ifdef ESHKOL_SELF_HOSTED_INCREMENTAL
    eshkol::frontend::enable_self_hosted_incremental();
#endif
#ifdef ESHKOL_SELF_HOSTED_SCALAR_LOWERING
    eshkol::frontend::enable_self_hosted_scalar_lowering();
#endif
    // First local, so it is destroyed last: every AST consumer in main() has
    // finished before the AST string owner is released (ADR-0021).
    eshkol::frontend::AstStringsTeardownOnReturn ast_strings_teardown;

    __eshkol_argc = (int32_t)argc;
    __eshkol_argv = argv;

    // Engine parity for the linear (no-cloning) rule. The `--emit-eskb` route
    // hands source to the bytecode VM's own compiler, which has an independent
    // reader and never builds a TypeChecker — so it used to write bytecode for
    // a qubit clone this same binary refuses to compile natively. Installing
    // the real judgment here means both routes out of this driver enforce ONE
    // rule; see inc/eshkol/backend/vm.h for why the VM takes it as a hook.
    eshkol_vm_install_linear_check(eshkol_linear_check_source);
    // Refinement types (ADR-0044) take the same route to the VM.
    eshkol_vm_install_refinement_check(eshkol_refinement_check_source);
    // The same cubical kernel for HoTT forms on the VM route (ADR-0043).
    eshkol_vm_install_hott_form(eshkol_hott_form_source);
    eshkol_vm_install_dependent_check(eshkol_dependent_check_source);

    // Baseline for the artifact-emission gate below. Sampled before anything
    // can report a diagnostic, so the gate covers every compilation stage —
    // option handling, module resolution, parsing, type checking and codegen
    // alike — rather than only the stage it happens to sit next to.
    const unsigned long diagnostics_at_startup = eshkol_diagnostic_error_count();

    // Let the shared module resolver explain a skipped search-path entry under
    // -d. The resolver cannot call the logger itself — it has to keep linking
    // standalone (see set_module_search_diagnostic) — so the driver, which is
    // what owns -d in the first place, supplies the sink.
    eshkol::platform::set_module_search_diagnostic(
        [](const char* message, const char* detail) {
            eshkol_debug("%s: %s", message, detail);
        });

    int ch = 0;

    uint8_t debug_mode = 0;
    uint8_t dump_ast = 0;
    uint8_t dump_hir = 0;
    uint8_t hir_verify = 0;
    const char* hir_lower_ll_path = nullptr;
    const char* hir_lower_eskb_path = nullptr;
    uint8_t dump_ir = 0;
    uint8_t compile_only = 0;
    uint8_t shared_lib = 0;
    // True only when the user asked for a relocatable OBJECT explicitly
    // (-c/--compile-only/--emit-object).  --shared-lib also raises
    // compile_only (library codegen has always routed through the object
    // emitter), so compile_only alone can no longer tell "the user wants an
    // object" from "the user wants a shared library".  Keep the user's real
    // request separate — it selects the artifact --shared-lib produces.
    uint8_t object_output_requested = 0;
    uint8_t wasm_output = 0;
    uint8_t no_stdlib = 0;
    uint8_t strict_types = 0;
    uint8_t strict_resources = 0;
    uint8_t unsafe_mode = 0;
    uint8_t debug_info = 0;  // -g flag: emit DWARF debug info for lldb/gdb
    int opt_level = 0;       // -O flag: LLVM optimization level (0-3)
    bool opt_level_explicit = false;  // true once the user passes an explicit -O

    std::vector<char*> source_files;
    std::vector<char*> compiled_files;
    OwnedLinkTemporaryObjects owned_link_temp_objects;
    std::vector<char*> linked_libs;
    std::vector<char*> lib_paths;
    std::vector<char*> include_paths;
    std::vector<std::string> compile_defines;

    std::vector<eshkol_ast_t> asts;

    char *output = nullptr;
    char *eval_expr = nullptr;  // For -e/--eval flag
    bool specialize_known_procs = false;
    std::string lto_mode;       // --lto[=thin|full] whole-program optimization
    uint8_t run_mode = 0;       // For -r/--run flag (JIT run file)
    const char* profile_name = nullptr;
    const char* target_triple = nullptr;
    bool freestanding_native_profile = false;
    bool vm_only_profile = false;
    bool embedded_vm_profile = false;
    std::vector<std::string> required_vm_entries;
    std::vector<std::string> required_zero_arg_vm_entries;
    const char* depfile_path = nullptr;  // --emit-depfile PATH (ESH-0215)
    const char* stdlib_identity_symbol = nullptr;

    if (argc == 1) print_help(1);

    const char* eskb_output_path = nullptr;
    while ((ch = getopt_long(argc, argv, "hdaio:cswl:L:ne:rgO:B:f:I:D:", long_options, nullptr)) != -1) {
        switch (ch) {
        case 'h':
            print_help(0);
            break;
        case 272:
            specialize_known_procs = true;
            break;
        case 273: {
            std::string mode = (optarg && *optarg) ? std::string(optarg) : "thin";
            if (mode != "thin" && mode != "full") {
                eshkol_error("--lto expects 'thin' or 'full' (got '%s')", mode.c_str());
                return 1;
            }
            lto_mode = mode;
            break;
        }
        case 274:
            dump_hir = 1;
            break;
        case 275:
            hir_verify = 1;
            break;
        case 276:
            hir_lower_ll_path = optarg;
            hir_verify = 1;
            break;
        case 277:
            hir_lower_eskb_path = optarg;
            hir_verify = 1;
            break;
        case 'd':
            debug_mode = 1;
            eshkol_set_logger_level(ESHKOL_DEBUG);
            break;
        case 'a':
            dump_ast = 1;
            break;
        case 'i':
            dump_ir = 1;
            break;
        case 'o':
            output = optarg;
            break;
        case 'c':
            compile_only = 1;
            object_output_requested = 1;
            break;
        case 's':
            shared_lib = 1;
            // Library-mode codegen is emitted through the object writer; the
            // shared-library link (when one is requested) consumes that
            // object.  See the emit_shared_library resolution below.
            compile_only = 1;
            break;
        case 'w':
            wasm_output = 1;
            break;
        case 'l':
            linked_libs.push_back(optarg);
            break;
        case 'L':
            lib_paths.push_back(optarg);
            break;
        case 'I':
            include_paths.push_back(optarg);
            break;
        case 'D':
            if (!optarg || !*optarg) {
                fprintf(stderr, "-D requires NAME or NAME=VALUE\n");
                return 1;
            }
            {
                std::string define(optarg);
                const size_t equals = define.find('=');
                const std::string name = define.substr(0, equals);
                if (name.empty()) {
                    fprintf(stderr, "-D requires a non-empty feature name\n");
                    return 1;
                }
                for (unsigned char c : name) {
                    if (std::isspace(c) || c == ',') {
                        fprintf(stderr, "invalid -D feature name: %s\n", name.c_str());
                        return 1;
                    }
                }
                compile_defines.push_back(name);
            }
            break;
        case 'n':
            no_stdlib = 1;
            break;
        case 'e':
            eval_expr = optarg;
            break;
        case 'r':
            run_mode = 1;
            break;
        case 'g':
            debug_info = 1;
            break;
        case 'O':
            opt_level = atoi(optarg);
            if (opt_level < 0 || opt_level > 3) {
                fprintf(stderr, "Invalid optimization level: %s (must be 0-3)\n", optarg);
                return 1;
            }
            opt_level_explicit = true;
            break;
        case 256:
            strict_types = 1;
            break;
        case 269:
            // --types=gradual|strict (ADR-0042). gradual is the default:
            // nominal type mismatches warn and compilation continues; strict
            // makes every type error fatal (the same as --strict-types). In
            // both, a failed dependent-type obligation and a linearity
            // violation are fatal.
            if (optarg && std::string(optarg) == "strict") {
                strict_types = 1;
            } else if (optarg && std::string(optarg) == "gradual") {
                strict_types = 0;
            } else {
                eshkol_error("--types takes gradual or strict, got '%s'", optarg ? optarg : "");
                return 1;
            }
            break;
        case 270: {
            size_t bytes = 0;
            if (!optarg || !eshkol_reader_parse_size(optarg, &bytes)) {
                eshkol_error("--max-source-bytes takes a byte count "
                             "(N, NK, NM, NG); 0 removes the cap");
                return 1;
            }
            eshkol_reader_set_max_source_bytes(bytes);
            break;
        }
        case 271: {
            size_t depth = 0;
            if (!optarg || !eshkol_reader_parse_size(optarg, &depth)) {
                eshkol_error("--max-pass-depth takes a level count; "
                             "0 removes the count");
                return 1;
            }
            eshkol_reader_set_max_pass_depth(depth);
            break;
        }
        case 257:
            unsafe_mode = 1;
            break;
        case 268:
            strict_resources = 1;
            break;
        case 258:
            printf("Eshkol Compiler v%s\n", ESHKOL_VER);
            return 0;
        case 264: {
            /* Authoritative capability introspection (GPU-LLM brief §5).
             * Machine-parseable KEY=VALUE lines so a mesh deploy can assert
             * a build has the capabilities a workload needs BEFORE scheduling
             * it — the version-drift failure (a mesh node shipped a build
             * without gpu-matmul) becomes a one-line precondition check:
             *   eshkol-run --features | grep -q '^gpu=on'
             * Values are compile-time facts about THIS binary. */
            printf("version=%s\n", ESHKOL_VER);
#if defined(ESHKOL_LLVM_BACKEND_ENABLED)
            printf("llvm-backend=on\n");
#else
            printf("llvm-backend=off\n");
#endif
#if defined(ESHKOL_GPU_ENABLED)
            printf("gpu=on\n");
#else
            printf("gpu=off\n");
#endif
#if defined(ESHKOL_GPU_METAL_ENABLED)
            printf("gpu-metal=on\n");
#else
            printf("gpu-metal=off\n");
#endif
#if defined(ESHKOL_GPU_CUDA_ENABLED) || defined(ESHKOL_GPU_CUDA)
            printf("gpu-cuda=on\n");
#else
            printf("gpu-cuda=off\n");
#endif
#if defined(ESHKOL_BLAS_ENABLED)
            printf("blas=on\n");
#else
            printf("blas=off\n");
#endif
#if defined(ESHKOL_XLA_ENABLED)
            printf("xla=on\n");
#else
            printf("xla=off\n");
#endif
#if defined(ESHKOL_LTO_ENABLED)
            printf("lto=on\n");
#else
            printf("lto=off\n");
#endif
            /* Tensor element dtypes this build supports (brief §1, ESH-0020).
             * Storage is f64 bit patterns; dtype records logical precision and
             * tensor-cast applies precision reduction. Deploys can gate on
             * e.g. 'tensor-dtypes=.*f16'. */
            printf("tensor-dtypes=f64,f32,f16,bf16,i8\n");
            return 0;
        }
        case 259:
            compile_only = 1;
            object_output_requested = 1;
            break;
        case 266: {
            /* ADR-0012: the object-ABI fingerprint (inc/eshkol/abi_fingerprint.h)
             * was previously readable only via `nm` on a built binary or the two
             * C accessors it exposes. Surface it on the CLI so a deploy/mesh
             * check can compare two binaries without a debugger. */
            printf("symbol=%s\n", eshkol_abi_fingerprint_name());
            printf("version=%d\n", ESHKOL_OBJECT_ABI_VERSION);
            printf("header_size=%d\n", ESHKOL_OBJECT_ABI_HEADER_SIZE);
            printf("subtype_offset=%d\n", ESHKOL_OBJECT_ABI_SUBTYPE_OFF);
            printf("payload_align=%d\n", ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN);
            printf("runtime_header_size=%zu\n", eshkol_abi_runtime_header_size());
            return 0;
        }
        case 267:
            stdlib_identity_symbol = optarg;
            break;
        case 'f':
            /* Native AOT object emission is configured with Reloc::PIC_. */
            break;
        case 'B':
            eskb_output_path = optarg;
            break;
        case 260:
            profile_name = optarg;
            break;
        case 261:
            target_triple = optarg;
            break;
        case 262:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--require-vm-entry requires a non-empty name\n");
                return 1;
            }
            required_vm_entries.emplace_back(optarg);
            break;
        case 263:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--require-vm-entry-zero-arg requires a non-empty name\n");
                return 1;
            }
            required_zero_arg_vm_entries.emplace_back(optarg);
            break;
        case 265:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--emit-depfile requires a non-empty path\n");
                return 1;
            }
            depfile_path = optarg;
            break;
        default:
            print_help(1);
        }
    }

    // Default optimization level for GENERATED code.
    //
    // A CMake Release build of the compiler does NOT imply optimized *emitted*
    // Eshkol code: the backend optimization plane is independent of how the
    // compiler itself was built (ADR 0007, "Generated code has an independent
    // optimization plane"). Historically this defaulted to O0, so even
    // `eshkol-run file.esk -o bin` produced unoptimized artifacts.
    //
    // Optimize the paths that PRODUCE a persisted artifact (-o AOT binary,
    // -c object, --shared-lib), where the user is building something to keep
    // and run repeatedly, so the "sleeper" O0 default no longer ships
    // unoptimized binaries. Leave the ephemeral/interactive paths (plain run,
    // -r JIT, -e eval, REPL) and debug builds (-g) at O0 for fast turnaround:
    // for those, whole-module optimization (which folds in referenced stdlib)
    // costs far more compile time than a single ephemeral execution saves.
    // An explicit -O<n> always wins on every path, including -O0 to opt out
    // and -O3 for a performance artifact.
    //
    // AD/gradient correctness is unaffected: the default pipeline enables no
    // fast-math or reassociation; only inlining/DCE/vectorization change.
    if (!opt_level_explicit) {
        const bool builds_artifact =
            (output != nullptr) || compile_only || shared_lib;
        bool is_windows_arm64_target = false;
        if (target_triple) {
            std::string triple_str(target_triple);
            std::transform(triple_str.begin(), triple_str.end(), triple_str.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            is_windows_arm64_target =
                (triple_str.find("aarch64") != std::string::npos ||
                 triple_str.find("arm64") != std::string::npos) &&
                triple_str.find("windows") != std::string::npos;
        } else {
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
            is_windows_arm64_target = true;
#endif
        }
        // Windows ARM64 skips even the O0 cleanup pipeline in llvm_codegen.cpp
        // to stay within compile budgets on stdlib-heavy modules; keep default
        // AOT compiles at -O0 there unless the caller explicitly passes -O<n>.
        opt_level = (builds_artifact && !debug_info && !is_windows_arm64_target) ? 2 : 0;
    }

    {
        eshkol::profile::Selection selection;

        if (profile_name) {
            const auto* profile = eshkol::profile::find(profile_name);
            if (!profile) {
                fprintf(stderr,
                        "Unknown execution profile: %s\nSupported profiles: %s\n",
                        profile_name,
                        eshkol::profile::supported_names().c_str());
                return 1;
            }
            selection.requested = profile->id;
            selection.explicit_request = true;
        } else if (wasm_output) {
            selection.requested = eshkol::profile::ExecutionProfile::HostedWasm;
        }

        selection.explicit_target_triple = target_triple;
        selection.compile_only = compile_only != 0;
        selection.shared_lib = shared_lib != 0;
        selection.wasm_flag = wasm_output != 0;
        selection.no_stdlib = no_stdlib != 0;
        selection.eval_mode = eval_expr != nullptr;
        selection.run_mode = run_mode != 0;
        selection.has_eskb_output = eskb_output_path != nullptr;
        selection.has_linked_libs = !linked_libs.empty();

        const auto resolved = eshkol::profile::resolve(selection);
        if (!resolved.error.empty()) {
            fprintf(stderr, "%s\n", resolved.error.c_str());
            return 1;
        }

        compile_only = resolved.compile_only ? 1 : 0;
        no_stdlib = resolved.no_stdlib ? 1 : 0;
        wasm_output = resolved.wasm_output ? 1 : 0;
        freestanding_native_profile =
            resolved.profile &&
            resolved.profile->freestanding &&
            resolved.profile->backend == eshkol::profile::Backend::Native;
        vm_only_profile = resolved.vm_only;
        embedded_vm_profile = resolved.embedded_vm;
        const bool freestanding_kernel_profile =
            resolved.profile &&
            resolved.profile->id == eshkol::profile::ExecutionProfile::FreestandingKernelNative;
        if (resolved.profile) {
            g_active_execution_profile = resolved.profile->id;
        }
        eshkol_set_target(resolved.target_triple);
        eshkol_set_freestanding_codegen(freestanding_native_profile ? 1 : 0);
        eshkol_set_freestanding_kernel_codegen(freestanding_kernel_profile ? 1 : 0);
    }

    // ─── --shared-lib: which artifact? ─────────────────────────────────────
    //
    // `--shared-lib` used to raise compile_only and stop there, so the flag
    // that documents itself as "Compile as shared library" wrote a `.o`/`.bc`
    // pair and exited 0 with no library anywhere — a silent non-delivery of a
    // documented capability.  Resolve the request explicitly:
    //
    //   --shared-lib -c / --emit-object / -o <name>.o  → library-mode OBJECT
    //                                                    (precompiled stdlib,
    //                                                     EshkolCompile.cmake)
    //   --shared-lib (anything else)                   → linked SHARED LIBRARY
    //
    // `--shared-lib --wasm` is the contradiction the profile resolver already
    // rejects for `--profile hosted-wasm`; reject the bare flag pair the same
    // way instead of quietly emitting one of the two.
    bool emit_shared_library = false;
    std::string shared_library_path;
    if (shared_lib) {
        if (wasm_output) {
            fprintf(stderr, "--shared-lib cannot be combined with --wasm\n");
            return 1;
        }
        emit_shared_library =
            !shared_lib_object_flavour_requested(object_output_requested != 0, output);
        if (emit_shared_library) {
            // The module is still emitted through the object writer; the link
            // step below turns that object into the shared library, so the
            // object-only short circuit must not fire.
            compile_only = 0;

            // A LINKED shared library is called by a C host across the real
            // platform ABI, so its exported functions need the platform C
            // calling convention for `eshkol_tagged_value_t` rather than
            // Eshkol's internal first-class-struct convention — the two are
            // not the same and the difference silently corrupted every return
            // value and every tagged argument. See
            // eshkol_set_shared_library_exports().
            //
            // Deliberately NOT set for the relocatable object flavour: those
            // objects are linked into other Eshkol modules that call with the
            // internal convention (the precompiled stdlib, and
            // cmake/EshkolCompile.cmake consumers).
            eshkol_set_shared_library_exports(1);
        }
    }

    // Validate every positional input before opening sources or reserving any
    // output artifact. Silently skipping an unknown suffix can otherwise turn
    // `eshkol-run bad.eskb -o app` into a successful empty executable.
    for (int i = optind; i < argc; ++i) {
        const std::filesystem::path input(argv[i]);
        const std::string ext = input.extension().string();
        const bool source_input = ext == ".esk";
        const bool object_input = ext == ".o";
        if (!source_input && !object_input) {
            eshkol_error("Unsupported input file type '%s' (expected .esk source%s)",
                         argv[i], run_mode ? "" : " or .o object");
            return 1;
        }
        if (run_mode && object_input) {
            eshkol_error("--run accepts .esk source files; object input '%s' is not runnable", argv[i]);
            return 1;
        }
    }

    // -g on a JIT path has no artifact to carry DWARF: `-r`/`-e`/the REPL
    // execute in memory and eshkol_enable_debug_info() is only reached on the
    // AOT codegen path.  Say so instead of accepting the flag and doing
    // nothing — a silently-ignored debug flag is indistinguishable from a
    // debugger that cannot find the source.  JIT DWARF (ORC
    // registerJITEventListener / GDBRegistrationListener) is tracked as a
    // build item; it is not implemented here.
    if (debug_info && (run_mode || eval_expr)) {
        eshkol_warn(
            "-g/--debug-info has no effect under %s: the JIT executes in "
            "memory and emits no DWARF. Build an artifact instead "
            "(`eshkol-run -g -o <out> <file.esk>`) and debug that with "
            "lldb/gdb.",
            run_mode ? "-r/--run" : "-e/--eval");
    }

    if (specialize_known_procs && (run_mode || eval_expr || !output || optind == argc ||
            vm_only_profile || eskb_output_path || shared_lib || wasm_output ||
            compile_only || freestanding_native_profile)) {
        eshkol_error("--specialize-known-procs requires native executable AOT compilation");
        return 1;
    }

    if (!required_vm_entries.empty() && !vm_only_profile) {
        fprintf(stderr, "--require-vm-entry requires a VM profile with --emit-eskb\n");
        return 1;
    }
    if (!required_zero_arg_vm_entries.empty() && !vm_only_profile) {
        fprintf(stderr, "--require-vm-entry-zero-arg requires a VM profile with --emit-eskb\n");
        return 1;
    }
    if (strict_resources && vm_only_profile) {
        eshkol_error("--strict-resources is currently supported only by native compilation "
                     "(JIT -r and AOT); the bytecode VM profile is refused rather than run unchecked");
        return 1;
    }
    if (strict_resources && eval_expr) {
        eshkol_error("--strict-resources cannot certify dynamic --eval expressions");
        return 1;
    }
    if (strict_resources && wasm_output) {
        eshkol_error("--strict-resources currently supports native CPU artifacts only");
        return 1;
    }
    if (strict_resources && !linked_libs.empty()) {
        eshkol_error("Strict resource error: opaque -l libraries are unsupported with --strict-resources");
        return 1;
    }
    // Every unit this driver compiles under --strict-resources passes the
    // strict verdict first; code generation applies no second verdict.
    if (strict_resources) eshkol::setStrictVerdictApplied(true);

    if (!include_paths.empty()) {
        std::string merged;
        const char* existing_path = std::getenv("ESHKOL_PATH");
        if (existing_path && *existing_path) {
            merged = existing_path;
        }
        for (char* path : include_paths) {
            if (!path || !*path) continue;
            if (!merged.empty()) merged.push_back(eshkol_path_separator);
            merged += path;
        }
#ifdef _WIN32
        _putenv_s("ESHKOL_PATH", merged.c_str());
#else
        setenv("ESHKOL_PATH", merged.c_str(), 1);
#endif
    }

    /* Expose command-line feature presence to both frontends, including the
     * AOT child used by a cold persistent-JIT cache build. Values are accepted
     * by the CLI but cond-expand observes the symbol's presence. */
    {
        std::string encoded;
        for (const auto& name : compile_defines) {
            if (!encoded.empty()) encoded.push_back(',');
            encoded += name;
        }
#ifdef _WIN32
        _putenv_s("ESHKOL_COMMAND_DEFINES", encoded.c_str());
#else
        if (encoded.empty()) unsetenv("ESHKOL_COMMAND_DEFINES");
        else setenv("ESHKOL_COMMAND_DEFINES", encoded.c_str(), 1);
#endif
    }

    // Apply the type-system flags to the global config for EVERY mode.
    //
    // This used to live in the AOT branch alone, which the -r and -e branches
    // return before ever reaching, so --strict-types was silently ignored
    // whenever compilation happened in-process: the type checker stayed in
    // gradual mode and reported warnings, the JIT gate below therefore saw no
    // error, and the program the user asked to have strictly checked ran
    // anyway. The flags describe how to compile, not which output mode to
    // produce, so they are applied here, once, ahead of the mode dispatch.
    if (strict_types || unsafe_mode) {
        eshkol_config_t cfg = *eshkol_config_get();
        cfg.strict_types = strict_types;
        cfg.unsafe_mode = unsafe_mode;
        eshkol_config_set(&cfg);
    }

    // If we have an eval expression, use JIT mode
    if (eval_expr) {
        // Initialize runtime system
        if (eshkol_runtime_init() != 0) {
            eshkol_error("Failed to initialize runtime system");
            return 1;
        }
        eshkol_init_limits_from_env();

        // Plumb -O<n> into JIT codegen (defaults to -O0 for fast interactive eval)
        eshkol_set_optimization_level(opt_level);

        // Create JIT context
        eshkol::ReplJITContext jit_ctx;

        // Load stdlib for eval mode
        if (!no_stdlib) {
            if (llvm::Error error = jit_ctx.loadStdlib()) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        // Parse the expression using istringstream (no temp file needed)
        std::string eval_input = std::string(eval_expr) + "\n";
        std::istringstream eval_stream(eval_input);

        // Parse and execute ALL expressions from the input (not just one)
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(eval_stream);
        bool parsed_any = false;

        while (ast.type != ESHKOL_INVALID) {
            parsed_any = true;

            if (debug_mode) {
                printf("=== AST ===\n");
                eshkol_ast_pretty_print(&ast, 0);
                printf("===========\n");
            }

            // Execute the AST (definitions don't print, expressions do via display)
            bool is_define = (ast.type == ESHKOL_OP &&
                (ast.operation.op == ESHKOL_DEFINE_OP ||
                 ast.operation.op == ESHKOL_REQUIRE_OP ||
                 ast.operation.op == ESHKOL_IMPORT_OP));

            // Check if it's a display/print call (don't wrap these)
            bool is_output_call = false;
            if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_CALL_OP &&
                ast.operation.call_op.func && ast.operation.call_op.func->type == ESHKOL_VAR) {
                const char* name = ast.operation.call_op.func->variable.id;
                if (name && (strcmp(name, "display") == 0 || strcmp(name, "newline") == 0 ||
                             strcmp(name, "print") == 0 || strcmp(name, "write") == 0)) {
                    is_output_call = true;
                }
            }

            // Execute directly (don't auto-wrap with display - let user control output)
            //
            // execute() throws when the form cannot be compiled, or when the
            // JIT gate refuses it because compiling it reported an error. That
            // has to become an ordinary non-zero exit: an uncaught exception
            // here reached std::terminate, so a diagnosed compile failure under
            // -e looked to the shell like a crash of the compiler rather than a
            // rejection of the program.
            try {
                /* execute() returns the form's result as a heap-allocated
                 * int64_t and the contract is caller-owns (every eshkol-repl
                 * call site deletes it). These two driver call sites dropped
                 * it on the floor instead, leaking 8 bytes per top-level form
                 * evaluated -- measured at exactly n+1 allocations for n
                 * definitions under `-e`, so it grew with program length. */
                delete static_cast<int64_t*>(jit_ctx.execute(&ast));
            } catch (const std::exception& e) {
                eshkol_error("Evaluation failed: %s", e.what());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            // Parse next expression
            ast = eshkol_parse_next_ast_from_stream(eval_stream);
        }

        if (!parsed_any) {
            eshkol_error("Failed to parse expression: %s", eval_expr);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

    // If run mode, JIT execute all expressions from file(s)
    if (run_mode) {
        if (optind == argc) {
            eshkol_error("No input file specified for --run mode");
            print_help(1);
        }

        const char* language_coverage_trace_dir =
            std::getenv("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR");
        const bool language_coverage_tracing =
            language_coverage_trace_dir && *language_coverage_trace_dir;
        if (!no_stdlib) {
            if (llvm::Error error = validate_resolved_stdlib_artifacts(lib_paths)) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                return 1;
            }
        }
        if (argc - optind == 1 && !strict_resources && !debug_mode && !dump_ast && !dump_ir &&
            !language_coverage_tracing && compile_defines.empty()) {
            if (auto cached_status = tryRunFromPersistentJitCache(
                    argv[0], argv[optind], no_stdlib, strict_types, unsafe_mode,
                    opt_level, target_triple, linked_libs, lib_paths, include_paths)) {
                return *cached_status;
            }
        } else {
            jitCacheTrace("bypass", language_coverage_tracing
                                        ? "language-coverage-tracing"
                                        : "multi-file-or-debug");
        }

        // Initialize runtime system
        if (eshkol_runtime_init() != 0) {
            eshkol_error("Failed to initialize runtime system");
            return 1;
        }
        eshkol_init_limits_from_env();

        // Plumb -O<n> into JIT codegen (defaults to -O0 for fast turnaround)
        eshkol_set_optimization_level(opt_level);

        // Create JIT context
        eshkol::ReplJITContext jit_ctx;

        // Load stdlib for run mode
        if (!no_stdlib) {
            if (llvm::Error error = jit_ctx.loadStdlib()) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        // Process each input file
        for (int i = optind; i < argc; i++) {
            std::string filepath = argv[i];

            if (!std::filesystem::exists(filepath)) {
                // A missing input under -r must be fatal: `continue`-ing past it
                // and returning 0 at the end of the loop reported a failed run
                // as success (same masked-failure class as the link fallback).
                eshkol_error("File not found: %s", filepath.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::ifstream file(filepath);
            if (!file.is_open()) {
                eshkol_error("Failed to open file: %s", filepath.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            const std::string file_source_bytes = readFileBytes(filepath);

            if (debug_mode) {
                eshkol_info("JIT running: %s", filepath.c_str());
            }

            // Tier 1 of the module search path for everything this file
            // loads. Without it the in-process JIT resolved a relative
            // `(load "sib.esk")` against the process's working directory
            // while the AOT lane (and therefore the persistent -r run cache)
            // resolved it beside the source file — the same command giving
            // two answers depending only on whether the cache was in play.
            eshkol::platform::ScopedRequiringFile requiring_file(filepath);

            // Runtime diagnostics and both strict-analysis parses share the
            // same source bytes, so a file edit cannot change the checked AST.
            eshkol_set_source_context(filepath.c_str(), file_source_bytes.c_str());

            // Architectural fix for the per-form JIT module boundary class:
            //
            // Previously this loop compiled and executed each top-level form
            // as its own LLVM module, matching REPL interactive semantics.
            // That forced cross-module references for every define-then-use
            // pattern (e.g. (define hw ...) then (parallel-map hw ...)),
            // which tripped thread-pool/closure-capture state issues and
            // hung benches that work cleanly in compiled mode.
            //
            // For file execution the right architectural choice is a single
            // module containing every top-level form — identical to what
            // compiled mode does — then one executeBatch call. require/
            // import forms are still processed inline by the batch path
            // (they load submodules synchronously).
            std::vector<eshkol_ast_t> file_asts;
            file_asts.reserve(64);
            eshkol_reset_parse_errors();
            {
                std::istringstream parse_stream(file_source_bytes);
                eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(parse_stream);
                while (ast.type != ESHKOL_INVALID) {
                    if (debug_mode) {
                        printf("=== AST ===\n");
                        eshkol_ast_pretty_print(&ast, 0);
                        printf("===========\n");
                    }
                    file_asts.push_back(ast);
                    ast = eshkol_parse_next_ast_from_stream(parse_stream);
                }
            }
            // ESH-0361: a hard parse error (e.g. an unbalanced paren →
            // "unexpected end of input in list") stops the parse loop at the
            // ESHKOL_INVALID sentinel — which is ALSO the EOF marker — so without
            // consulting the parser's error flag the -r path ran whatever prefix
            // parsed and exited 0, masking the syntax error from any build step
            // that trusts $?. Mirror the AOT path's post-load parse-error check
            // and make it fatal after the diagnostic. Found by the P8
            // escape-closure fault-injection matrix.
            if (eshkol_parse_had_error()) {
                eshkol_error("Source parsing failed; refusing to run a truncated program");
                file.close();
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::vector<eshkol_ast_t> strict_checked_user_asts;
            if (strict_resources) {
                if (argc - optind != 1) {
                    eshkol_error("--strict-resources currently requires one source file in --run mode");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                std::string base_dir = std::filesystem::path(filepath).parent_path().string();
                if (base_dir.empty()) base_dir = ".";
                g_strict_source_identities.clear();
                g_capture_strict_source_identity = true;
                recordStrictSourceIdentityBytes(filepath, file_source_bytes);
                // Analyze a fresh parse copy so the normal in-process JIT
                // still executes its established per-module require path.
                // process_requires rewrites AST bindings while flattening
                // modules, so sharing the original AST here would make the
                // subsequent JIT import execute a different program.
                std::vector<eshkol_ast_t> strict_asts;
                eshkol_reset_parse_line_counter();
                eshkol_reset_parse_errors();
                {
                    std::istringstream strict_parse_stream(file_source_bytes);
                    eshkol_ast_t strict_ast = eshkol_parse_next_ast_from_stream(strict_parse_stream);
                    while (strict_ast.type != ESHKOL_INVALID) {
                        strict_asts.push_back(strict_ast);
                        strict_ast = eshkol_parse_next_ast_from_stream(strict_parse_stream);
                    }
                }
                if (eshkol_parse_had_error()) {
                    eshkol_error("Strict resource analysis parse failed; refusing to run");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                g_module_load_failed = false;
                process_requires(strict_asts, base_dir, debug_mode);
                process_imports(strict_asts, base_dir, debug_mode);
                if (g_module_load_failed) {
                    eshkol_error("Unresolved module dependency; refusing strict resource analysis");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                if (!checkStrictOwnership(strict_asts)) {
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                std::string changed_source;
                if (!strictSourceIdentitiesUnchanged(&changed_source)) {
                    eshkol_error("A source module changed after strict resource analysis; refusing to run: %s",
                                 changed_source.c_str());
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                g_capture_strict_source_identity = false;
                const size_t module_prefix = std::min(g_module_ast_prefix_count,
                                                       strict_asts.size());
                strict_checked_user_asts.insert(strict_checked_user_asts.end(),
                    strict_asts.begin() + static_cast<std::ptrdiff_t>(module_prefix),
                    strict_asts.end());
                // The resource pass used the AOT resolver on an isolated AST
                // parse. Restore the JIT compilation-unit registry before the
                // original ASTs enter their normal module-load path.
                eshkol::library_registry::reset();
                g_module_load_failed = false;
            }

            // Process require/import up front so their module contents are
            // available as externally-resolvable symbols before batch codegen.
            // Everything else gets batched into a single module.
            std::vector<eshkol_ast_t> batch;
            batch.reserve(file_asts.size());

            // The requires are hoisted out of the batch, but *resolving* them
            // is a compile-time decision that has to follow the order the forms
            // were written in — otherwise a `define-library` could not be
            // established before the `import` below it. So the walk registers
            // this unit's libraries and settles each import against them here,
            // in textual order, and only what is left over is handed to the JIT
            // module loader. Same rule as the AOT lane in process_requires().
            eshkol::library_registry::planUnit(file_asts);

            for (auto& ast : file_asts) {
                resolve_unit_libraries_in_form(ast);

                bool is_load = (ast.type == ESHKOL_OP &&
                    (ast.operation.op == ESHKOL_REQUIRE_OP ||
                     ast.operation.op == ESHKOL_IMPORT_OP));

                // Fully satisfied by this compilation unit: the library's
                // bindings are already among the batched forms above. Import
                // modifiers are binding metadata, not generated definitions.
                if (is_load && ast.operation.op == ESHKOL_REQUIRE_OP &&
                    ast.operation.require_op.num_modules == 0) {
                    continue;
                }

                if (is_load) {
                    try {
                        /* Caller-owns; see the -e call site above. */
                        delete static_cast<int64_t*>(jit_ctx.execute(&ast));
                    } catch (const std::exception& e) {
                        eshkol_error("JIT dependency load failed: %s", e.what());
                        file.close();
                        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                        return 1;
                    }
                } else {
                    if (!strict_resources) {
                        update_ast_references(&ast, g_import_bindings);
                        batch.push_back(ast);
                    }
                }
            }

            if (strict_resources) {
                // Execute the exact expanded user forms that the analyzer
                // checked, after the ordinary JIT require path has loaded the
                // source modules into this JIT context.
                batch = std::move(strict_checked_user_asts);
            }

            if (!batch.empty()) {
                try {
                    /* Caller-owns; see the -e call site above. */
                    delete static_cast<int64_t*>(
                        jit_ctx.executeBatch(batch, /*silent=*/false));
                } catch (const std::exception& e) {
                    eshkol_error("JIT batch execution failed: %s", e.what());
                    // Quirk #6 (2026-04-23): surface the failure in the
                    // exit status. The -r path used to return 0 even
                    // when batch codegen failed (LLVM verification
                    // error, module unwrap, etc.), which made compile
                    // failures look like "program ran but printed
                    // nothing" to the user. executeBatch now throws
                    // on codegen failure; signal the caller via non-
                    // zero exit so CI / bench / scripts see it.
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
                    return 1;
                }
            }

            file.close();
        }

        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

    if (optind == argc) print_help(1);

    // Initialize runtime system (signal handlers, shutdown hooks)
    if (eshkol_runtime_init() != 0) {
        eshkol_error("Failed to initialize runtime system");
        return 1;
    }

    // Initialize resource limits from environment variables
    // Supported: ESHKOL_MAX_HEAP, ESHKOL_TIMEOUT_MS, ESHKOL_MAX_STACK, etc.
    eshkol_init_limits_from_env();

    // Helper function to check string suffix (C++17 compatible)
    auto ends_with = [](const std::string& str, const std::string& suffix) {
        if (suffix.size() > str.size()) return false;
        return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    for (; optind < argc; ++optind) {
        std::string tmp = (const char*) argv[optind];
        if (ends_with(tmp, ".esk"))
            source_files.push_back(argv[optind]);
        else if (ends_with(tmp, ".o"))
            compiled_files.push_back(argv[optind]);
    }

    if (strict_resources && !compiled_files.empty()) {
        eshkol_error("Strict resource error: opaque .o inputs cannot be certified by --strict-resources");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    if (vm_only_profile) {
        if (source_files.empty()) {
            eshkol_error("VM profile requires an input .esk source file");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        if (source_files.size() != 1 || !compiled_files.empty()) {
            eshkol_error("VM profiles currently support exactly one .esk source file and no .o inputs");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        std::ifstream eskb_src(source_files[0]);
        if (!eskb_src.is_open()) {
            eshkol_error("Failed to open file: %s", source_files[0]);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        std::string eskb_source((std::istreambuf_iterator<char>(eskb_src)),
                                std::istreambuf_iterator<char>());
        int eskb_result = embedded_vm_profile
                              ? eshkol_emit_eskb_embedded_with_source_path(
                                  eskb_source.c_str(), eskb_output_path, source_files[0])
                              : eshkol_emit_eskb_with_source_path(
                                  eskb_source.c_str(), eskb_output_path, source_files[0]);
        if (eskb_result != 0) {
            eshkol_error("ESKB emission failed for profile %s",
                         profile_name ? profile_name : "hosted-vm");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        const bool require_vm_admission =
            !required_vm_entries.empty() || !required_zero_arg_vm_entries.empty();
        if (require_vm_admission) {
            std::ifstream emitted_eskb(eskb_output_path, std::ios::binary);
            if (!emitted_eskb.is_open()) {
                eshkol_error("Failed to open emitted ESKB for admission: %s",
                             eskb_output_path);
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::vector<uint8_t> emitted_bytes(
                (std::istreambuf_iterator<char>(emitted_eskb)),
                std::istreambuf_iterator<char>());
            if (emitted_bytes.empty()) {
                eshkol_error("ESKB admission failed: emitted bytecode is empty");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            EshkolVmLoadOptions admission_options;
            if (eshkol_vm_default_load_options(&admission_options) != 0) {
                eshkol_error("ESKB admission failed: could not initialize VM load options");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (embedded_vm_profile) {
                admission_options.native_policy = ESHKOL_VM_NATIVE_POLICY_HOST_ONLY;
                admission_options.reject_string_constants = 1;
                admission_options.reject_desktop_native_calls = 1;
            }

            std::vector<EshkolVmFunctionRequirement> required_zero_arg_entries;
            required_zero_arg_entries.reserve(required_zero_arg_vm_entries.size());
            for (const std::string& entry : required_zero_arg_vm_entries) {
                EshkolVmFunctionRequirement requirement;
                requirement.name = entry.c_str();
                requirement.n_params = 0;
                requirement.max_locals = -1;
                requirement.max_code_len = -1;
                requirement.require_no_upvalues = 1;
                required_zero_arg_entries.push_back(requirement);
            }
            if (!required_zero_arg_entries.empty()) {
                admission_options.required_function_metadata =
                    required_zero_arg_entries.data();
                admission_options.required_function_metadata_count =
                    static_cast<int>(required_zero_arg_entries.size());
            }

            EshkolVmHandle* admission_vm =
                eshkol_vm_load_chunk_with_options(emitted_bytes.data(),
                                                  emitted_bytes.size(),
                                                  &admission_options);
            if (!admission_vm) {
                eshkol_error("ESKB admission failed for profile %s",
                             profile_name ? profile_name : "hosted-vm");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            for (const std::string& entry : required_vm_entries) {
                if (eshkol_vm_has_function(admission_vm, entry.c_str()) != 1) {
                    eshkol_error("ESKB admission failed: missing required VM entry '%s'",
                                 entry.c_str());
                    eshkol_vm_destroy(admission_vm);
                    std::error_code remove_ec;
                    std::filesystem::remove(eskb_output_path, remove_ec);
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
            }
            eshkol_vm_destroy(admission_vm);
        }

        printf("[ESKB] Emitted bytecode to %s\n", eskb_output_path);
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

    // First pass: Load source files to check for stdlib requirements
    // (We'll process requires after potentially adding stdlib.o)
    //
    // ESH-0361: verify every entry source exists and is readable BEFORE loading
    // or compiling anything. load_file_asts() only prints "File not found" and
    // returns void, so the AOT path then compiled the resulting EMPTY program to
    // a ~5MB stdlib-only binary and exited 0 — shipping an executable that never
    // contained the user program (the most harmful masked-failure cell). A
    // missing/unreadable entry file is fatal here and nothing is written,
    // symmetric with the -r path's top-level existence check. Found by the P8
    // escape-closure fault-injection matrix.
    if (strict_resources) {
        g_strict_source_identities.clear();
        g_strict_source_identity_conflict = false;
        g_capture_strict_source_identity = true;
    }
    for (const auto &source_file : source_files) {
        if (!std::filesystem::exists(source_file)) {
            eshkol_error("File not found: %s", source_file);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        std::ifstream probe(source_file);
        if (!probe.is_open()) {
            eshkol_error("Failed to open file: %s", source_file);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }
    eshkol_reset_parse_errors();
    for (const auto &source_file : source_files) {
        load_file_asts(source_file, asts, debug_mode);
    }
    if (g_source_parse_failed || eshkol_parse_had_error()) {
        eshkol_error("Source parsing failed; refusing to compile a truncated program");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    if (strict_resources) {
        std::string changed_source;
        if (!strictSourceIdentitiesUnchanged(&changed_source)) {
            eshkol_error("A source module changed during strict resource compilation; refusing to compile: %s",
                         changed_source.c_str());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }

    // Bug Y (Noesis 2026-04-30): stdlib auto-loading was previously
    // gated on `(require stdlib)` appearing in the source.  JIT mode
    // (`eshkol-run -r`) auto-loads stdlib regardless — the REPL JIT
    // discovers symbols from `stdlib.bc` at startup — so the same
    // file would print correct output under JIT and fail with
    // "Unknown function: length / reverse / append / assoc / filter
    // / for-each / …" under AOT.  Anyone running plain
    // `eshkol-run foo.esk` was getting the worst-of-both-worlds
    // surprise: JIT-flavoured semantics in the docs, AOT-flavoured
    // brittleness on the command line.
    //
    // Restore the documented behaviour: `--no-stdlib` opts OUT of
    // auto-load; the default IS auto-load.  `(require stdlib)`
    // remains valid (and idempotent — has_stdlib check below).
    //
    // ESH-0220: this gate MUST use requires_stdlib_module_explicitly(),
    // not requires_stdlib(). The latter also matches any dotted
    // `(require core.*)`, which meant a file that required a core.*
    // submodule directly (without ALSO explicitly requiring "stdlib")
    // never got the synthetic `(require stdlib)` below — silently
    // losing stdlib.esk's own top-level definitions (__keyword-arg,
    // __keyword-args-validate, __keyword-member?, …) for the rest of
    // the compilation unit. See requires_stdlib_module_explicitly()'s
    // doc comment for the full story.
    bool need_stdlib = !no_stdlib && (!shared_lib);
    if (need_stdlib && !source_files.empty() && !requires_stdlib_module_explicitly(asts)) {
        // The source didn't `(require stdlib)` explicitly, but the
        // user expects stdlib to be available.  Synthesize a top-of-
        // module require so process_requires() handles it
        // identically to a user-written `(require stdlib)`.
        eshkol_ast_t req_ast = {};
        req_ast.type = ESHKOL_OP;
        req_ast.operation.op = ESHKOL_REQUIRE_OP;
        req_ast.operation.require_op.num_modules = 1;
        req_ast.operation.require_op.module_names =
            intern_driver_module_name_array("stdlib");
        req_ast.operation.require_op.import_prefixes = nullptr;
        req_ast.operation.require_op.import_except_names = nullptr;
        req_ast.operation.require_op.num_import_except_names = nullptr;
        req_ast.operation.require_op.import_only_names = nullptr;
        req_ast.operation.require_op.num_import_only_names = nullptr;
        req_ast.operation.require_op.import_rename_from = nullptr;
        req_ast.operation.require_op.import_rename_to = nullptr;
        req_ast.operation.require_op.num_import_renames = nullptr;
        req_ast.line = 0;
        req_ast.column = 0;
        asts.insert(asts.begin(), req_ast);
    }

    // Auto-link stdlib.o if the source requires stdlib (or we are linking
    // precompiled object files into an executable without --no-stdlib) and
    // we're not in library mode.
    //
    // WASM: never auto-link the native stdlib.o. It is a wasm-incompatible
    // native object, and treating it as "pre-compiled" turns every stdlib
    // function into an `env.*` import that no JS glue can satisfy — the module
    // then fails to instantiate the moment the program actually uses a stdlib
    // function. For wasm we instead inline the stdlib source (below) and let
    // the wasm dead-strip (internalize + globalDCE in the emit path) drop
    // whatever the program does not reach, yielding a small self-contained module.
    const bool object_link_needs_stdlib =
        source_files.empty() && !compiled_files.empty() && !no_stdlib && !compile_only;
    if (!shared_lib && !wasm_output && (requires_stdlib(asts) || object_link_needs_stdlib)) {
        // Check if stdlib.o is already in compiled_files
        bool has_stdlib = false;
        for (const auto& obj_file : compiled_files) {
            std::string filename = std::filesystem::path(obj_file).filename().string();
            if (filename == "stdlib.o" || filename == "libstdlib.o") {
                has_stdlib = true;
                break;
            }
        }

        if (!has_stdlib) {
            // Try to find stdlib.o automatically
            auto stdlib_path = find_stdlib_object(lib_paths);
            if (!stdlib_path) {
                std::cerr << llvm::toString(stdlib_path.takeError()) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (!stdlib_path->empty()) {
                eshkol_info("Auto-linking pre-compiled stdlib: %s",
                            stdlib_path->c_str());
                compiled_files.push_back(
                    const_cast<char*>(intern_driver_string(*stdlib_path)));
            }
        }
    }

    // Explicitly named stdlib objects bypass automatic artifact resolution, so
    // validate them at the same admission boundary before any output is emitted.
    for (const auto& obj_file : compiled_files) {
        const std::string filename = std::filesystem::path(obj_file).filename().string();
        if (filename != "stdlib.o" && filename != "libstdlib.o") continue;
        if (llvm::Error error = validate_stdlib_object_file(obj_file)) {
            std::cerr << llvm::toString(std::move(error)) << std::endl;
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }

    // Detect pre-compiled libraries and discover ALL their sub-modules.
    // Every module recursively required by a pre-compiled library is also pre-compiled.
    // Skipped for wasm: see the auto-link comment above — wasm inlines stdlib
    // from source and dead-strips it rather than importing a native .o.
    for (const auto& obj_file : compiled_files) {
        if (wasm_output) break;
        std::string filename = std::filesystem::path(obj_file).filename().string();
        if (filename == "stdlib.o" || filename == "libstdlib.o") {
            eshkol_info("Detected pre-compiled stdlib: %s", obj_file);
            using_precompiled_stdlib = true;
            // Tell codegen that stdlib is being used (for homoiconic display support)
            eshkol_set_uses_stdlib(1);
        }
        // Future: detect other pre-compiled libraries by naming convention
    }

    // Second pass: Process require statements now that we know about precompiled modules
    // #248 / transitive-load FFI fix: decide whether the produced binary needs
    // the agent-FFI archive by walking the SAME transitive source closure the
    // compiler splices — (load "path"), (import "path"), (require module),
    // nested at any depth — rather than inspecting only the post-parse top-level
    // ASTs. Driving detection from the source files (not `asts`) is what lets a
    // helper reached solely through (load ...)/(import ...) still propagate its
    // qllm_process_* / eshkol_sqlite_* link requirement. This runs BEFORE
    // process_requires() inlines the module ASTs, but the walk reads the source
    // files directly so it is independent of that expansion state.
    bool needs_agent_ffi = false;
    for (const auto& source_file : source_files) {
        if (transitiveClosureRequiresAgentFfi(source_file, include_paths)) {
            needs_agent_ffi = true;
            break;
        }
    }

    for (const auto &source_file : source_files) {
        std::filesystem::path source_path(source_file);
        std::string base_dir = source_path.parent_path().string();
        if (base_dir.empty()) base_dir = ".";

        // Process require statements (new module system)
        process_requires(asts, base_dir, debug_mode);

        // Process imports in the loaded ASTs (legacy)
        process_imports(asts, base_dir, debug_mode);
    }

    // ESH-0361: a required module that did not resolve is a hard dependency
    // failure — refuse to emit a program that silently dropped it (process_requires
    // already named every missing module). Fatal BEFORE any codegen, so no binary
    // is written; symmetric with the missing-source and parse-error gates above.
    if (g_module_load_failed) {
        eshkol_error("Unresolved module dependency; refusing to compile an incomplete program");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    // Handle AST dumping if requested
    if (dump_ast && !source_files.empty()) {
        std::string ast_filename;
        if (output) {
            ast_filename = std::string(output) + ".ast";
        } else {
            std::string first_source = source_files[0];
            size_t last_slash = first_source.find_last_of("/\\");
            size_t last_dot = first_source.find_last_of('.');
            std::string base_name;
            if (last_slash != std::string::npos) {
                if (last_dot != std::string::npos && last_dot > last_slash) {
                    base_name = first_source.substr(last_slash + 1, last_dot - last_slash - 1);
                } else {
                    base_name = first_source.substr(last_slash + 1);
                }
            } else {
                if (last_dot != std::string::npos) {
                    base_name = first_source.substr(0, last_dot);
                } else {
                    base_name = first_source;
                }
            }
            ast_filename = base_name + ".ast";
        }

        std::ofstream ast_file(ast_filename);
        if (ast_file.is_open()) {
            for (const auto& ast : asts) {
                ast_file << "=== AST Node ===\n";
                eshkol_ast_pretty_print(&ast, 0);
                ast_file << "=================\n\n";
            }
            ast_file.close();
            eshkol_info("AST dumped to: %s", ast_filename.c_str());
        } else {
            eshkol_error("Failed to open AST file: %s", ast_filename.c_str());
        }
    }

    // ESH-0103 phase timing (gated on ESHKOL_PHASE_TIME)
    const bool esh0103_phase_time = (std::getenv("ESHKOL_PHASE_TIME") != nullptr);
    auto esh0103_now = []() { return std::chrono::steady_clock::now(); };
    auto esh0103_report = [&](const char* name, std::chrono::steady_clock::time_point a,
                              std::chrono::steady_clock::time_point b) {
        if (esh0103_phase_time) {
            double ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(b - a).count();
            fprintf(stderr, "[PHASE] %-22s %10.2f ms\n", name, ms);
        }
    };
    auto esh0103_t_own0 = esh0103_now();

    if (strict_resources && !checkStrictOwnership(asts)) return 1;

    if (strict_resources) {
        std::string changed_source;
        if (!strictSourceIdentitiesUnchanged(&changed_source)) {
            eshkol_error("A source module changed after strict resource analysis; refusing code generation: %s",
                         changed_source.c_str());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        g_capture_strict_source_identity = false;
    }

    auto esh0103_t_own1 = esh0103_now();
    esh0103_report("ownership", esh0103_t_own0, esh0103_t_own1);

    // Run escape analysis for allocation decisions
    if (!asts.empty()) {
        eshkol_info("Running escape analysis...");
        g_escape_analyzer.analyze(asts);
        if (debug_mode) {
            g_escape_analyzer.printAnalysis();
        }
    }
    auto esh0103_t_escape1 = esh0103_now();
    esh0103_report("escape", esh0103_t_own1, esh0103_t_escape1);

    // ADR-0004 Typed HIR elaboration, verification, erasure, and optional direct lowering
    if (!asts.empty() && (dump_hir || hir_verify || hir_lower_ll_path || hir_lower_eskb_path || strict_resources)) {
        auto t_hir0 = esh0103_now();
        eshkol::hir::HirElaborator hir_elab;
        eshkol::hir::HirModule typed_hir = hir_elab.elaborate(asts);
        eshkol::hir::HirVerifier hir_verifier;
        eshkol::hir::VerificationResult hir_res = hir_verifier.verify(typed_hir);
        if (dump_hir) {
            std::string hir_text = eshkol::hir::print_hir_module(typed_hir);
            if (!source_files.empty()) {
                std::string hir_path = output ? (std::string(output) + ".hir") : (std::string(source_files[0]) + ".hir");
                std::ofstream hf(hir_path);
                if (hf.is_open()) {
                    hf << hir_text;
                    hf.close();
                    eshkol_info("Typed HIR dumped to: %s", hir_path.c_str());
                }
            } else {
                std::fwrite(hir_text.data(), 1, hir_text.size(), stdout);
            }
        }
        if (!hir_res.ok && hir_verify) {
            eshkol_error("Typed HIR verification failed (%zu error(s)):", hir_res.errors.size());
            for (const auto& d : hir_res.errors) {
                eshkol_error("  [HIR] %s", d.message.c_str());
            }
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        eshkol::hir::HirEraser hir_eraser;
        eshkol::hir::HirModule erased_hir = hir_eraser.erase(typed_hir);
        if (opt_level > 0) {
            eshkol::hir::HirOptimizer hir_opt;
            eshkol::hir::HirOptStats hstats{};
            erased_hir = hir_opt.optimize(erased_hir, &hstats);
            eshkol_debug("HIR opt: nodes %zu->%zu (folded=%zu, br=%zu, reg=%zu, dce=%zu)",
                         hstats.nodes_before, hstats.nodes_after,
                         hstats.constants_folded, hstats.branches_eliminated,
                         hstats.regions_elided, hstats.dead_stmts_eliminated);
        }
        if (hir_lower_ll_path) {
            eshkol::hir::HirLowerLLVM ll_lower;
            eshkol::hir::HirLowerLLVMResult lres = ll_lower.lower_to_ir(erased_hir, "eshkol_hir_unit");
            if (!lres.ok) {
                eshkol_error("HIR -> LLVM lowering failed: %s", lres.error.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            std::ofstream lf(hir_lower_ll_path);
            if (!lf.is_open()) {
                eshkol_error("Failed to open --hir-lower-ll output: %s", hir_lower_ll_path);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            lf << lres.ir_text;
            lf.close();
            eshkol_info("HIR lowered directly to verified LLVM IR: %s (%zu insts)",
                        hir_lower_ll_path, lres.instructions_emitted);
        }
        if (hir_lower_eskb_path) {
            eshkol::hir::HirLowerVM vm_lower;
            eshkol::hir::HirLowerVMResult vres = vm_lower.lower_to_eskb(erased_hir);
            if (!vres.ok) {
                eshkol_error("HIR -> ESKB lowering failed: %s", vres.error.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            std::ofstream vf(hir_lower_eskb_path, std::ios::binary);
            if (!vf.is_open()) {
                eshkol_error("Failed to open --hir-lower-eskb output: %s", hir_lower_eskb_path);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            vf.write(reinterpret_cast<const char*>(vres.eskb_bytes.data()),
                     static_cast<std::streamsize>(vres.eskb_bytes.size()));
            vf.close();
            eshkol_info("HIR lowered directly to ESKB v2 bytecode: %s (%zu bytes, crc=0x%08x)",
                        hir_lower_eskb_path, vres.eskb_bytes.size(), vres.crc32);
        }
        auto t_hir1 = esh0103_now();
        esh0103_report("typed_hir", t_hir0, t_hir1);
    }

    // Generate LLVM IR if we have ASTs and need compilation or IR output
    // Default behavior is to compile to executable unless only AST dump is requested
    if (!asts.empty()) {
        // Determine module name from first source file or use default
        std::string module_name = "eshkol_module";
        if (!source_files.empty()) {
            std::string source_file = source_files[0];
            size_t last_slash = source_file.find_last_of("/\\");
            size_t last_dot = source_file.find_last_of('.');
            if (last_slash != std::string::npos) {
                if (last_dot != std::string::npos && last_dot > last_slash) {
                    module_name = source_file.substr(last_slash + 1, last_dot - last_slash - 1);
                } else {
                    module_name = source_file.substr(last_slash + 1);
                }
            } else {
                if (last_dot != std::string::npos) {
                    module_name = source_file.substr(0, last_dot);
                } else {
                    module_name = source_file;
                }
            }
        }
        
        // (Type-system flags were applied ahead of the mode dispatch, so that
        // -r and -e honor them too.)

        eshkol_info("Generating LLVM IR for module: %s", module_name.c_str());

        // LLVM OPTIMIZATION: Set optimization level before compilation
        if (opt_level > 0) {
            eshkol_set_optimization_level(opt_level);
        }

        // DWARF DEBUG INFO: Enable debug info before IR generation if -g flag was set
        if (debug_info && !source_files.empty()) {
            // Resolve the source file to an absolute path for DWARF
            std::filesystem::path abs_source = std::filesystem::absolute(source_files[0]);
            eshkol_enable_debug_info(abs_source.string().c_str());
        }

        // Set source context for structured error messages
        if (!source_files.empty()) {
            std::ifstream src_stream(source_files[0]);
            if (src_stream.is_open()) {
                std::string src_text((std::istreambuf_iterator<char>(src_stream)),
                                     std::istreambuf_iterator<char>());
                eshkol_set_source_context(source_files[0], src_text.c_str());
            }
        }

        // Generate LLVM IR (use library mode if --shared-lib flag is set)
        auto esh0103_t_irgen0 = esh0103_now();
        LLVMModuleRef llvm_module;
        const bool library_codegen = shared_lib || freestanding_native_profile;
        if (library_codegen) {
            eshkol_info("Using library mode (no main function)");
            llvm_module = eshkol_generate_llvm_ir_library(
                asts.data(),
                asts.size(),
                module_name.c_str()
            );
        } else {
            llvm_module = eshkol_generate_llvm_ir(
                asts.data(),
                asts.size(),
                module_name.c_str()
            );
        }
        
        auto esh0103_t_irgen1 = esh0103_now();
        esh0103_report("irgen", esh0103_t_irgen0, esh0103_t_irgen1);

        if (!llvm_module) {
            eshkol_error("Failed to generate LLVM IR");
            return 1;
        }

        // THE ARTIFACT-EMISSION GATE.
        //
        // Everything below this point writes something a later build step or a
        // user will trust: an object file, a static/shared library, a WASM
        // module, ESKB bytecode, an .ll dump, or a linked executable. None of
        // that may be produced once any stage has reported an error, because a
        // compiler that prints "ERROR:" and still emits a runnable artifact
        // turns every diagnostic into a silent wrong answer at run time — the
        // reported program computes something, just not what its source says.
        //
        // Individual stages cannot be relied on to enforce this themselves.
        // Reporting an error is a single eshkol_error() call at any of several
        // hundred sites; propagating one is a return path through every
        // enclosing frame, and the codegen frames in particular routinely
        // recover by substituting a placeholder value and carrying on. So the
        // authority is the diagnostic tally rather than a returned status:
        // if the count grew while we were compiling, there is no artifact.
        //
        // One gate, sited above every output mode, is the point: each new
        // emission path inherits it instead of having to remember it.
        if (eshkol_diagnostic_error_count() != diagnostics_at_startup) {
            eshkol_error("compilation reported %lu error(s); no artifact was written",
                         eshkol_diagnostic_error_count() - diagnostics_at_startup);
            eshkol_dispose_llvm_module(llvm_module);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            // Tell a `-r` parent that this is a verdict about the source, so it
            // does not fall back to the in-process JIT and run the program we
            // just refused; see kCacheBuildDiagnosticRejectExit.
            return running_as_cache_build_child() ? kCacheBuildDiagnosticRejectExit : 1;
        }

        if (specialize_known_procs && !running_as_cache_build_child())
            eshkol::builder_specialize::run(*llvm::unwrap(llvm_module));

        if (stdlib_identity_symbol) {
            const bool stdlib_source = source_files.size() == 1 &&
                std::filesystem::path(source_files[0]).filename() == "stdlib.esk";
            if (!library_codegen || !compile_only || wasm_output || !stdlib_source ||
                eshkol_add_stdlib_identity(llvm_module, stdlib_identity_symbol) != 0) {
                eshkol_error("--embed-stdlib-identity is valid only while compiling the standard library object");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        }

        // Handle different output modes
        if (dump_ir) {
            // Dump IR to file
            std::string ir_filename;
            if (output) {
                ir_filename = std::string(output) + ".ll";
            } else {
                ir_filename = module_name + ".ll";
            }
            
            eshkol_info("Dumping LLVM IR to: %s", ir_filename.c_str());
            if (eshkol_dump_llvm_ir_to_file(llvm_module, ir_filename.c_str()) != 0) {
                eshkol_error("Failed to dump LLVM IR to file");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        }
        
        if (debug_mode) {
            eshkol_info("Generated LLVM IR:");
            eshkol_print_llvm_ir(llvm_module);
        }
        
        /* Emit ESKB bytecode if requested */
        if (eskb_output_path) {
            /* Read source file for bytecode compilation */
            FILE* eskb_src_f = source_files.empty() ? NULL : fopen(source_files[0], "r");
            if (eskb_src_f) {
                fseek(eskb_src_f, 0, SEEK_END);
                long eskb_len = ftell(eskb_src_f);
                fseek(eskb_src_f, 0, SEEK_SET);
                /* P1: ftell returns -1 on a pipe/FIFO/error; malloc(-1+1)=malloc(0)
                   then fread(.., (size_t)-1, ..) is a massive heap overflow. Guard
                   the length and NUL-terminate at the actual bytes read. */
                if (eskb_len < 0) { fclose(eskb_src_f); eskb_src_f = NULL; }
                char* eskb_source = eskb_src_f ? (char*)malloc((size_t)eskb_len + 1) : NULL;
                if (eskb_source) {
                    size_t eskb_nread = fread(eskb_source, 1, (size_t)eskb_len, eskb_src_f);
                    eskb_source[eskb_nread] = 0;
                    fclose(eskb_src_f);
                    int eskb_result = eshkol_emit_eskb_with_source_path(
                        eskb_source, eskb_output_path, source_files[0]);
                    if (eskb_result == 0) {
                        printf("[ESKB] Emitted bytecode to %s\n", eskb_output_path);
                    } else {
                        fprintf(stderr, "WARNING: ESKB emission failed\n");
                    }
                    free(eskb_source);
                } else {
                    fclose(eskb_src_f);
                }
            }
        }

        if (compile_only) {
            // Compile to object file
            std::string obj_filename;
            if (output) {
                obj_filename = std::string(output);
                if (obj_filename.size() < 2 ||
                    obj_filename.substr(obj_filename.size() - 2) != ".o") {
                    obj_filename += ".o";
                }
            } else {
                obj_filename = module_name + ".o";
            }
            const std::string bc_filename = output
                ? std::string(output) + ".bc"
                : module_name + ".bc";

            const bool module_cache_enabled =
                !debug_mode && !debug_info && !dump_ir && !dump_ast;
            const auto module_cache_root = module_cache_enabled
                ? aotModuleCacheRoot() : std::filesystem::path();
            const auto module_cache_key = module_cache_enabled && source_files.size() == 1
                ? aotModuleCacheKey(
                    std::filesystem::path(source_files[0]),
                    resolveSelfPath(argv[0]), no_stdlib, strict_types,
                    unsafe_mode, opt_level, target_triple, linked_libs,
                    lib_paths, include_paths, llvm_module)
                : std::string();
            const auto cached_object = module_cache_root.empty() ||
                                       module_cache_key.empty()
                ? std::filesystem::path()
                : module_cache_root / ("module-" + module_cache_key + ".o");
            const auto cached_bitcode = module_cache_root.empty() ||
                                        module_cache_key.empty()
                ? std::filesystem::path()
                : module_cache_root / ("module-" + module_cache_key + ".bc");
            std::error_code cache_ec;
            const bool cached_object_ready =
                !cached_object.empty() && !cached_bitcode.empty() &&
                std::filesystem::is_regular_file(cached_object, cache_ec) &&
                std::filesystem::file_size(cached_object, cache_ec) > 0 &&
                !cache_ec;
            cache_ec.clear();
            const bool cached_bitcode_ready = cached_object_ready &&
                std::filesystem::is_regular_file(cached_bitcode, cache_ec) &&
                std::filesystem::file_size(cached_bitcode, cache_ec) > 0 &&
                !cache_ec;
            if (cached_bitcode_ready &&
                copyNonEmptyFileAtomically(cached_object, obj_filename) &&
                copyNonEmptyFileAtomically(cached_bitcode, bc_filename)) {
                aotModuleCacheTrace("hit", module_cache_key);
                eshkol_info("AOT module cache hit: %s", module_cache_key.c_str());
                if (depfile_path && !source_files.empty() &&
                    !writeDepfile(depfile_path, obj_filename, source_files[0],
                                  include_paths)) {
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                eshkol_dispose_llvm_module(llvm_module);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
                return 0;
            }
            aotModuleCacheTrace("miss", module_cache_key);

            eshkol_info("Compiling to object file: %s", obj_filename.c_str());
            auto esh0103_t_obj0 = esh0103_now();
            if (eshkol_compile_llvm_ir_to_object(llvm_module, obj_filename.c_str()) != 0) {
                eshkol_error("Object file compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
            esh0103_report("emit-object", esh0103_t_obj0, esh0103_now());

            // Also emit bitcode for REPL JIT loading (avoids ABI mismatch with addObjectFile)
            if (eshkol_compile_llvm_ir_to_bitcode(llvm_module, bc_filename.c_str()) != 0) {
                eshkol_error("Bitcode file compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            if (!cached_object.empty() && !cached_bitcode.empty()) {
                copyNonEmptyFileAtomically(obj_filename, cached_object);
                copyNonEmptyFileAtomically(bc_filename, cached_bitcode);
            }

            // ESH-0215: --emit-depfile PATH — write a Makefile-format depfile
            // so a build system (ninja DEPFILE, make -include) recompiles this
            // object when the entry file or any transitively load/import/
            // require-reached dependency changes (Noesis BUGS-2026-07-04 #3/#5).
            if (depfile_path) {
                if (source_files.empty()) {
                    eshkol_error("--emit-depfile requires a source file");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (!writeDepfile(depfile_path, obj_filename, source_files[0], include_paths)) {
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                eshkol_info("Wrote depfile: %s", depfile_path);
            }
        } else if (wasm_output) {
            // Compile to WebAssembly
            std::string wasm_filename;
            if (output) {
                wasm_filename = std::string(output);
                // Add .wasm extension if not present
                if (wasm_filename.size() < 5 || wasm_filename.substr(wasm_filename.size() - 5) != ".wasm") {
                    wasm_filename += ".wasm";
                }
            } else {
                wasm_filename = module_name + ".wasm";
            }

            eshkol_info("Compiling to WebAssembly: %s", wasm_filename.c_str());
            if (eshkol_compile_llvm_ir_to_wasm_file(llvm_module, wasm_filename.c_str()) != 0) {
                eshkol_error("WebAssembly compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        } else if (emit_shared_library) {
            // --shared-lib: emit the library-mode module to a relocatable
            // object, then hand it to the shared link below.  The library is
            // self-contained (it carries the Eshkol runtime archive) so a host
            // can dlopen()/LoadLibrary() it with no further link arguments:
            // dlsym `__eshkol_lib_init__`, call it with an arena
            // (`get_global_arena()` is exported by the library itself), then
            // call the exported Eshkol functions.
            const std::string library_path =
                shared_library_output_path(output, module_name);
            shared_library_path = library_path;
            if (!owned_link_temp_objects.claim_output(library_path)) {
                return 1;
            }
            const std::string temp_obj = owned_link_temp_objects.reserve_for(library_path);
            if (temp_obj.empty()) {
                eshkol_error("Cannot create a temporary object beside %s", library_path.c_str());
                return 1;
            }

            eshkol_info("Compiling shared-library object: %s", temp_obj.c_str());
            auto esh0103_t_shared0 = esh0103_now();
            if (eshkol_compile_llvm_ir_to_object(llvm_module, temp_obj.c_str()) != 0) {
                eshkol_error("Shared library object compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
            esh0103_report("emit-object", esh0103_t_shared0, esh0103_now());
            compiled_files.push_back(
                const_cast<char*>(intern_driver_string(temp_obj)));
            output = const_cast<char*>(intern_driver_string(library_path));

            // ESH-0215 parity with the object path: a build system driving
            // `--shared-lib --emit-depfile` needs the same prerequisite list.
            if (depfile_path) {
                if (source_files.empty()) {
                    eshkol_error("--emit-depfile requires a source file");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (!writeDepfile(depfile_path, library_path, source_files[0],
                                  include_paths)) {
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                eshkol_info("Wrote depfile: %s", depfile_path);
            }
        } else if (!compile_only) {
            // Default behavior: compile to executable
            // If we have object files to link (like stdlib.o), compile to temp .o first
            // then link everything together
            std::string exe_name = eshkol::platform::with_executable_suffix(
                output ? std::filesystem::path(output) : std::filesystem::path("a.out")
            ).generic_string();

            if (!owned_link_temp_objects.claim_output(exe_name)) {
                return 1;
            }

            if (!compiled_files.empty()) {
                // Compile main program to temp .o, then link with stdlib.o etc.
                std::string temp_obj = owned_link_temp_objects.reserve_for(exe_name);
                if (temp_obj.empty()) {
                    eshkol_error("Cannot create a temporary object beside %s", exe_name.c_str());
                    return 1;
                }
                eshkol_info("Compiling to temp object: %s", temp_obj.c_str());
                if (eshkol_compile_llvm_ir_to_object(llvm_module, temp_obj.c_str()) != 0) {
                    eshkol_error("Object file compilation failed");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                compiled_files.push_back(
                    const_cast<char*>(intern_driver_string(temp_obj)));
                // Normalize the final output path now so the later link step
                // uses the platform executable suffix on Windows as well.
                output = const_cast<char*>(intern_driver_string(exe_name));
            } else {
                // No object files to link, compile directly to executable
                eshkol_info("Compiling to executable: %s", exe_name.c_str());

                // Prepare C-style arrays for library paths and libraries
                const char** lib_path_ptrs = nullptr;
                const char** linked_lib_ptrs = nullptr;

                if (!lib_paths.empty()) {
                    lib_path_ptrs = const_cast<const char**>(lib_paths.data());
                }
                if (!linked_libs.empty()) {
                    linked_lib_ptrs = const_cast<const char**>(linked_libs.data());
                }

                // Build in this process's staging directory and move the
                // finished executable onto its name in one step.
                // A debug build is linked in place: this backend writes the
                // debug companion beside the path it links.
                const std::string staged_exe = owned_link_temp_objects.stage_for(
                    exe_name, !debug_info && native_output_uses_staging(debug_info));
                if (staged_exe.empty()) {
                    eshkol_error("Cannot create a staging directory beside %s", exe_name.c_str());
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (eshkol_compile_llvm_ir_to_executable(llvm_module, staged_exe.c_str(),
                                                       lib_path_ptrs, lib_paths.size(),
                                                       linked_lib_ptrs, linked_libs.size()) != 0) {
                    eshkol_error("Executable compilation failed");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (!owned_link_temp_objects.publish()) {
                    eshkol_error("Cannot move the finished executable onto %s", exe_name.c_str());
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                owned_link_temp_objects.cleanup();

                if (depfile_path) {
                    if (source_files.empty()) {
                        eshkol_error("--emit-depfile requires a source file");
                        eshkol_dispose_llvm_module(llvm_module);
                        return 1;
                    }
                    if (!writeDepfile(depfile_path, exe_name, source_files[0], include_paths)) {
                        eshkol_dispose_llvm_module(llvm_module);
                        return 1;
                    }
                    eshkol_info("Wrote depfile: %s", depfile_path);
                }

                // Bug X (Noesis 2026-04-30): the link-branch path below
                // already prints "[eshkol-run] compiled to a.out — run
                // it (./a.out) or use eshkol-run -r" so users with the
                // Lisp-shebang expectation aren't silently confused.
                // The single-file LLVM-direct path here used to skip
                // that notice entirely, which made `eshkol-run foo.esk`
                // look like it had silently produced no output.  Print
                // the same notice here when no -o was given.
                if (!output) {
                    const char* basename_of_exe = std::strrchr(exe_name.c_str(), '/');
                    basename_of_exe = basename_of_exe ? basename_of_exe + 1 : exe_name.c_str();
                    bool default_output_name = (std::strcmp(basename_of_exe, "a.out") == 0
#ifdef _WIN32
                                                || std::strcmp(basename_of_exe, "a.exe") == 0
#endif
                                                );
                    if (default_output_name) {
                        fprintf(stderr,
                                "[eshkol-run] compiled to '%s'. Run it (./%s) or use "
                                "`eshkol-run -r %s` to JIT-execute without producing "
                                "a binary.\n",
                                exe_name.c_str(), exe_name.c_str(),
                                source_files.empty() ? "<file>" : source_files[0]);
                    }
                }
            }
        }
        
        // Clean up
        eshkol_dispose_llvm_module(llvm_module);
    }

    // Process compiled object files if we have them and an output target.
    // Don't link in compile-only mode (-c flag) - user can link manually.
    // Don't link in --wasm mode either: the wasm_output branch above has
    // already produced the .wasm file via the LLVM in-memory codegen path
    // (the WebAssembly target emits a self-contained module).  Falling
    // through to native clang++ link would try to relink stdlib.o (an
    // arm64 / x86_64 native object auto-added at line ~2780) into the
    // wasm output, which fails with "_main … referenced from initial
    // undefines" because (a) the user's --wasm test files are typically
    // module-style libraries with no scheme_main, and (b) the host
    // platform linker can't consume native objects when targeting wasm.
    // Reproducer: tests/web/web_canvas_test.esk and web_extern_test.esk
    // succeeded in eshkol_compile_llvm_ir_to_wasm_file() but the run was
    // marked FAIL because the redundant native link below crashed.
    if (!compiled_files.empty() && output && !compile_only && !wasm_output) {
        std::vector<std::string> link_args;
        link_args.push_back(eshkol::platform::cxx_compiler());
        if (emit_shared_library) {
            // A shared library is position-independent and has no entry point,
            // so -fPIE (and the main-executable-only flags further down) do not
            // apply.  Object emission already uses Reloc::PIC_.
#ifndef _WIN32
            link_args.emplace_back("-fPIC");
#endif
#ifdef __APPLE__
            link_args.emplace_back("-dynamiclib");
#else
            link_args.emplace_back("-shared");
#endif
        } else {
#ifndef _WIN32
            link_args.emplace_back("-fPIE");
#endif
        }
        if (!lto_mode.empty()) {
            link_args.emplace_back("-flto=" + lto_mode);
#ifdef __APPLE__
            link_args.emplace_back("-Wl,-dead_strip");
#elif !defined(_WIN32)
            link_args.emplace_back("-Wl,--gc-sections");
#endif
        }

        // Add all object files
        for (const auto &compiled_file : compiled_files) {
            link_args.emplace_back(compiled_file);
        }

        // Add library search paths
        for (const auto &lib_path : lib_paths) {
            link_args.emplace_back("-L" + std::string(lib_path));
        }

        // Locate libeshkol-runtime.a (or legacy libeshkol-static.a).  Append it
        // after the optional agent archive below: agent capability objects call
        // core runtime helpers, and ELF static archives are resolved in a
        // single left-to-right pass.  The old runtime-before-agent order was
        // accepted by Apple/MSVC but left those helper references unresolved
        // in Linux AOT executables.
        const auto runtime_archive = resolve_runtime_archive(lib_paths);
        std::string runtime_lib = runtime_archive.path;
        if (runtime_lib.empty()) {
            eshkol_error("Could not find libeshkol-runtime.a or legacy libeshkol-static.a");
            eshkol_error("Searched, in order: $ESHKOL_LIB_DIR, every -L directory, "
                         "the directory holding this compiler (and its ../lib, "
                         "../lib/eshkol), the working directory's build trees, then "
                         "the system prefixes");
            eshkol_error("Please install Eshkol properly or build from source");
            return 1;
        }
        report_artifact_resolution("runtime archive", runtime_archive);

        auto evaluator = aot_requires_evaluator(compiled_files);
        if (!evaluator) {
            eshkol_error("Cannot inspect AOT input symbols: %s", llvm::toString(evaluator.takeError()).c_str());
            return 1;
        }
        const bool needs_evaluator = *evaluator;
        if (needs_evaluator &&
            !append_aot_evaluator_archives(link_args, std::filesystem::path(runtime_lib).parent_path()))
            return 1;

        if (needs_agent_ffi || needs_evaluator) {
            const auto agent_ffi_path =
                std::filesystem::path(runtime_lib).parent_path() /
                eshkol::platform::static_library_name("eshkol-agent-ffi");
            if (!std::filesystem::is_regular_file(agent_ffi_path)) {
                eshkol_error("Agent module requires %s, but the archive is missing",
                             agent_ffi_path.string().c_str());
                eshkol_error("Reinstall Eshkol with its complete lib directory");
                return 1;
            }
            link_args.emplace_back(agent_ffi_path.generic_string());
            append_host_agent_ffi_dependency_link_args(
                link_args, agent_ffi_path.parent_path());
        }

        // Core runtime is a dependency of both the generated object(s) and
        // eshkol-agent-ffi.  Keeping it after the agent dependency closure is
        // the portable static-link order; no archive repetition or linker-
        // specific rescan group is required.
        if (!needs_evaluator) link_args.emplace_back(runtime_lib);

        // Add linked libraries
        for (const auto &linked_lib : linked_libs) {
            link_args.emplace_back("-l" + std::string(linked_lib));
        }

        // Add BLAS framework/library (required for libeshkol-static.a BLAS functions)
#ifdef __APPLE__
        // Link with Accelerate framework for BLAS (Apple Silicon optimized)
        link_args.emplace_back("-framework");
        link_args.emplace_back("Accelerate");
#endif

        // Add GPU frameworks/libraries (for GPU-accelerated tensor operations)
        // Metal: System framework on macOS, always safe to link (like Accelerate)
        // CUDA: Added from build-config metadata captured by CMake.
#ifdef __APPLE__
        // Metal and MetalPerformanceShaders for GPU on macOS
        link_args.emplace_back("-framework");
        link_args.emplace_back("Metal");
        link_args.emplace_back("-framework");
        link_args.emplace_back("MetalPerformanceShaders");
        link_args.emplace_back("-framework");
        link_args.emplace_back("Foundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreFoundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreGraphics");
        // Add the macOS SDK lib dir so `-lobjc` resolves portably (libobjc.tbd
        // lives in <sdk>/usr/lib). Resolved at runtime, never hardcoded, so a
        // freshly-built binary links on any mac regardless of the builder host.
        {
            const std::string sdk_lib = eshkol::platform::macos_sdk_lib_dir();
            if (!sdk_lib.empty()) {
                link_args.emplace_back("-L" + sdk_lib);
            }
        }
        link_args.emplace_back("-lobjc");  // Objective-C runtime

        // Security framework: required by lib/core/crypto_primitives.c's
        // SecRandomCopyBytes() (eshkol_random_bytes/eshkol_random_hex).
        // CommonCrypto's HMAC/SHA256 calls (eshkol_hmac_sha256/eshkol_sha256)
        // resolve via libSystem with no extra framework needed. This is
        // always linked (not gated behind `(require agent.…)` detection)
        // because crypto_primitives.c is part of the always-linked
        // eshkol-runtime archive now — see Noesis bug report #2 (2026-07-04):
        // previously these symbols lived in the separate, optional
        // eshkol-agent-ffi archive and were only pulled in for programs that
        // required agent.*, which meant a link racing a concurrent rebuild of
        // that (much larger, more frequently rebuilt) archive could see a
        // partial/inconsistent .a and fail with spurious undefined-symbol
        // errors.
        link_args.emplace_back("-framework");
        link_args.emplace_back("Security");
#endif

        if (!append_host_runtime_link_args(link_args)) {
            return 1;
        }
        append_space_separated_link_args(ESHKOL_HOST_TENSORCORE_LINK_ARGS, link_args);

        // libeshkol-runtime is a generated-program-only archive and has no
        // LLVM dependencies. Replaying the compiler process's LLVM closure
        // here pins installed packages to the builder's SDK paths. Only the
        // legacy monolithic eshkol-static fallback needs those libraries.
        const bool uses_legacy_compiler_archive =
            std::filesystem::path(runtime_lib).filename() ==
            eshkol::platform::static_library_name("eshkol-static");
        if (uses_legacy_compiler_archive || needs_evaluator) {
            append_host_llvm_link_args(link_args);
        }

// Set 512 MB main-thread stack so deeply recursive Scheme code
// (e.g. nested letrec / non-tail-recursive helpers in
// tests/tco/nested_tco_test.esk) doesn't overflow the default 8 MB
// macOS / Linux thread stack.  Without this the binary's LC_MAIN
// shows `stacksize 0` (i.e. linker default) on Darwin and the
// recursion-depth check itself segfaults on its own frame push
// once the user stack is exhausted.  llvm_codegen.cpp's parallel
// link path already does this; the path here for pre-compiled
// .o inputs (the common `eshkol-run file.esk -o exe` flow) was
// missing the Darwin branch.
        // -stack_size / /STACK / -z stack-size configure a MAIN EXECUTABLE's
        // thread-0 stack; ld warns and ignores them for a dylib/so, so the
        // shared-library link skips them.  A host that dlopen()s the library
        // owns its own stack sizing.
        if (!emit_shared_library) {
#ifdef _WIN32
        link_args.emplace_back("-fuse-ld=lld");
#ifdef __MINGW32__
        link_args.emplace_back("-Wl,--stack,536870912");
#else
        link_args.emplace_back("-Xlinker");
        link_args.emplace_back("/STACK:536870912");
#endif
#elif defined(__APPLE__)
        link_args.emplace_back("-Wl,-stack_size,0x20000000");
#elif defined(__linux__)
        link_args.emplace_back("-Wl,-z,stack-size=536870912");
        // --export-dynamic: see lib/backend/llvm_codegen.cpp — required
        // for parallel-worker dlsym() fallback.
        link_args.emplace_back("-Wl,--export-dynamic");
        // AArch64 Linux: see lib/backend/llvm_codegen.cpp for rationale —
        // GNU ld 2.38 has bugs handling large user binaries; switch to
        // LLVM's lld which has no such limits. Keep in sync with the
        // JIT link path.
#  if defined(__aarch64__) || defined(__arm64__)
        if (eshkol_lld_on_path()) link_args.emplace_back("-fuse-ld=lld");
#  endif
#endif
        } else {
#ifdef _WIN32
            link_args.emplace_back("-fuse-ld=lld");
#elif defined(__APPLE__)
            // Record the library's own leaf name so a consumer can relocate it
            // beside its host and resolve it through @rpath; dlopen() by path
            // works regardless.
            link_args.emplace_back(
                "-Wl,-install_name,@rpath/" +
                std::filesystem::path(shared_library_path).filename().string());
#elif defined(__linux__)
            link_args.emplace_back(
                "-Wl,-soname," +
                std::filesystem::path(shared_library_path).filename().string());
#  if defined(__aarch64__) || defined(__arm64__)
            if (eshkol_lld_on_path()) link_args.emplace_back("-fuse-ld=lld");
#  endif
#endif
        }

        // Add output. The linker writes into this process's staging
        // directory; the artifact is moved onto its name after the link.
        const std::string link_target = owned_link_temp_objects.stage_for(
            output, native_output_uses_staging(debug_info));
        if (link_target.empty()) {
            eshkol_error("Cannot create a staging directory beside %s", output);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        link_args.emplace_back("-o");
        link_args.emplace_back(link_target);
#if !defined(_WIN32) && !defined(__APPLE__)
        link_args.emplace_back("-lm");
        // libdl: see lib/backend/llvm_codegen.cpp for rationale
        // (dlsym fallback for parallel-worker registration on
        // platforms where the global ctor doesn't fire).
        link_args.emplace_back("-ldl");
#endif

        std::string link_cmd;
        for (const auto& arg : link_args) {
            if (!link_cmd.empty()) {
                link_cmd.push_back(' ');
            }
            link_cmd += eshkol::platform::shell_quote(arg);
        }

        eshkol_info("Linking object files: %s", link_cmd.c_str());
        // Use the shell-free, killable subprocess launcher with a bounded wait.
        // A hung linker (e.g. an unresolved -L search path on a non-builder
        // host) would otherwise block forever via std::system(); the timeout
        // turns that into a reported link failure instead of an infinite hang.
        int result = eshkol::pkg::run_subprocess(
            link_args, nullptr, link_subprocess_timeout_seconds());

        // When this process is the AOT-build child of a `-r` cache miss, report
        // a LINK-stage failure with a distinct sentinel so the parent treats it
        // as fatal (never masks it with a reduced in-process run) while a
        // CODEGEN failure — which returns 1 earlier — falls back to the JIT for
        // its richer diagnostic. Direct users keep exit code 1. See
        // kCacheBuildLinkFailureExit.
        const int link_failure_exit =
            running_as_cache_build_child() ? kCacheBuildLinkFailureExit : 1;
        if (result == eshkol::pkg::SUBPROCESS_TIMEOUT) {
            eshkol_error("Linking timed out after %u seconds and was aborted "
                         "(set ESHKOL_LINK_TIMEOUT_SECONDS to adjust)",
                         link_subprocess_timeout_seconds());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return link_failure_exit;
        }
        if (result != 0) {
            eshkol_error("Linking failed with exit code %d", result);
            // #212(b): distinguish "the library is genuinely missing a
            // symbol" from "the library is mid-rebuild" when the evidence
            // supports it — see warn_if_link_archive_recently_modified().
            warn_if_link_archive_recently_modified(link_args);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return link_failure_exit;
        }

        // A zero exit status from the linker is not proof of delivery: report
        // the artifact only after it is on disk, and treat "linker said OK but
        // wrote nothing" as the failure it is rather than exiting 0 with no
        // output.  This is the shape of failure --shared-lib itself used to
        // have.
        {
            std::error_code artifact_ec;
            if (!std::filesystem::is_regular_file(link_target, artifact_ec)) {
                eshkol_error("Link reported success but no artifact was written "
                             "at '%s'", output);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return link_failure_exit;
            }
            if (!owned_link_temp_objects.publish()) {
                eshkol_error("Cannot move the linked artifact onto '%s'", output);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return link_failure_exit;
            }
        }

        if (debug_info) {
            const int debug_status = eshkol::backend::finishNativeDebugArtifact(
                output, link_subprocess_timeout_seconds());
            if (debug_status != 0) {
                eshkol_error("Debug symbol generation failed with exit code %d "
                             "(macOS requires dsymutil; ESHKOL_DSYMUTIL can select it)",
                             debug_status);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        // Remove only scratch objects this driver created, after debug-map
        // collection. The lifetime guard also cleans them on every error path.
        owned_link_temp_objects.cleanup();

        if (emit_shared_library) {
            eshkol_info("Successfully created shared library: %s", output);
            fprintf(stderr,
                    "[eshkol-run] created shared library '%s'. Load it "
                    "(dlopen/LoadLibrary), call `__eshkol_lib_init__(arena)` "
                    "once, then call its exported functions.\n",
                    output);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
            return 0;
        }

        eshkol_info("Successfully created executable: %s", output);
        if (depfile_path) {
            if (source_files.empty()) {
                eshkol_error("--emit-depfile requires a source file");
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (!writeDepfile(depfile_path, output, source_files[0], include_paths)) {
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            eshkol_info("Wrote depfile: %s", depfile_path);
        }
        // BUG B (Noesis residual audit v3): bare `eshkol-run file.esk`
        // was silently producing a.out with no indication it had
        // compiled (rather than run) the script. Anyone expecting Lisp
        // shebang semantics — `(display …)` to actually display —
        // saw nothing. Print a one-line stderr notice in the default-
        // output case so the surprise is at most one help message
        // long. Skipped when -o was explicitly given (the user knows
        // exactly what they want) and silently absent in -e/-r/
        // --compile paths since they never reach this branch.
        const char* basename_of_output = std::strrchr(output, '/');
        basename_of_output = basename_of_output ? basename_of_output + 1 : output;
        bool default_output_name = (std::strcmp(basename_of_output, "a.out") == 0
#ifdef _WIN32
                                    || std::strcmp(basename_of_output, "a.exe") == 0
#endif
                                    );
        if (default_output_name) {
            fprintf(stderr,
                    "[eshkol-run] compiled to '%s'. Run it (./%s) or use "
                    "`eshkol-run -r %s` to JIT-execute without producing "
                    "a binary.\n",
                    output, output,
                    source_files.empty() ? "<file>" : source_files[0]);
        }
    } else if (!compiled_files.empty() && !compile_only && !wasm_output) {
        // Only warn about unused object files if we're not in
        // compile-only mode and we weren't asked for WASM (the WASM
        // path emits a self-contained module via LLVM in-memory codegen
        // and intentionally bypasses the native link step that would
        // otherwise consume those .o files).
        eshkol_warn("Object files provided but no output specified. Use -o to specify output executable.");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    // Graceful shutdown - calls all registered shutdown hooks
    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
    return 0;
}
