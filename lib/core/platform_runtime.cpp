/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */

#include <eshkol/platform_runtime.h>
#include <eshkol/module_resolver.h>
#include "sha256_internal.h"
#include <eshkol/build_config.h>
#include <eshkol/eshkol.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <system_error>

#ifdef _WIN32
#include <Windows.h>
#include <direct.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern "C" int eshkol_capability_require(const char* capability);

namespace eshkol::platform {

namespace {

/** @brief Resolve @p path to a canonical (symlink-free) absolute path if
 *  it exists on disk.
 *  @return Weakly-canonical form of @p path, falling back to
 *          std::filesystem::absolute() if canonicalization errors; an
 *          empty path if @p path does not exist. */
std::filesystem::path canonical_if_exists(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return {};
    }

    auto canonical = std::filesystem::weakly_canonical(path, ec);
    if (ec) {
        return std::filesystem::absolute(path, ec);
    }
    return canonical;
}

/** @brief Resolve a regular executable while preserving its invocation name.
 *
 * Compiler drivers such as clang++ may be symlinks to clang, and use the
 * invoked basename to select C++ driver behavior. Return an absolute path
 * without resolving symlinks or lexically normalizing its components. */
std::filesystem::path executable_if_available(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        return {};
    }
#ifndef _WIN32
    if (access(path.c_str(), X_OK) != 0) {
        return {};
    }
#endif
    auto absolute = std::filesystem::absolute(path, ec);
    return ec ? path : absolute;
}

/** @brief Search PATH for an executable name. */
std::filesystem::path executable_on_path(std::string_view name) {
    const char* raw_path = std::getenv("PATH");
    if (!raw_path || !*raw_path || name.empty()) {
        return {};
    }

    std::stringstream entries(raw_path);
    std::string entry;
    constexpr char separator =
#ifdef _WIN32
        ';';
#else
        ':';
#endif
    while (std::getline(entries, entry, separator)) {
        if (entry.size() >= 2 && entry.front() == '"' && entry.back() == '"') {
            entry = entry.substr(1, entry.size() - 2);
        }
        std::filesystem::path directory =
            entry.empty() ? current_directory() : std::filesystem::path(entry);
        auto candidate = executable_if_available(directory / std::string(name));
        if (!candidate.empty()) {
            return candidate;
        }
#ifdef _WIN32
        if (std::filesystem::path(name).extension().empty()) {
            candidate = executable_if_available(directory / (std::string(name) + ".exe"));
            if (!candidate.empty()) {
                return candidate;
            }
        }
#endif
    }
    return {};
}

void append_unique_directory(
    std::vector<std::filesystem::path>& directories,
    std::filesystem::path directory
) {
    if (directory.empty()) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec) || ec) {
        return;
    }
    auto canonical = std::filesystem::weakly_canonical(directory, ec);
    if (!ec) {
        directory = std::move(canonical);
    }
    if (std::find(directories.begin(), directories.end(), directory) ==
        directories.end()) {
        directories.emplace_back(std::move(directory));
    }
}

void append_cuda_root_library_directories(
    std::vector<std::filesystem::path>& directories,
    const std::filesystem::path& root
) {
    if (root.empty()) {
        return;
    }
#ifdef _WIN32
    append_unique_directory(directories, root / "lib" / "x64");
#elif defined(__linux__)
    append_unique_directory(directories, root / "lib64");
    append_unique_directory(directories, root / "lib");
#  if defined(__x86_64__) || defined(__amd64__)
    append_unique_directory(directories, root / "lib" / "x86_64-linux-gnu");
    append_unique_directory(
        directories, root / "targets" / "x86_64-linux" / "lib");
#  elif defined(__aarch64__) || defined(__arm64__)
    append_unique_directory(directories, root / "lib" / "aarch64-linux-gnu");
    append_unique_directory(
        directories, root / "targets" / "aarch64-linux" / "lib");
    append_unique_directory(
        directories, root / "targets" / "sbsa-linux" / "lib");
#  endif
#else
    append_unique_directory(directories, root / "lib64");
    append_unique_directory(directories, root / "lib");
#endif
}

void append_environment_library_directories(
    std::vector<std::filesystem::path>& directories,
    const char* variable
) {
    const char* raw = std::getenv(variable);
    if (!raw || !*raw) {
        return;
    }
    std::stringstream entries(raw);
    std::string entry;
    constexpr char separator =
#ifdef _WIN32
        ';';
#else
        ':';
#endif
    while (std::getline(entries, entry, separator)) {
        if (!entry.empty()) {
            append_unique_directory(directories, entry);
        }
    }
}

std::vector<std::filesystem::path> cuda_library_directories() {
    std::vector<std::filesystem::path> directories;

    append_environment_library_directories(
        directories, "ESHKOL_CUDA_LIBRARY_PATH");
    for (const char* variable : {
             "CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"}) {
        if (const char* root = std::getenv(variable); root && *root) {
            append_cuda_root_library_directories(directories, root);
        }
    }

#ifdef _WIN32
    auto nvcc = executable_on_path("nvcc.exe");
#else
    auto nvcc = executable_on_path("nvcc");
#endif
    if (!nvcc.empty()) {
        append_cuda_root_library_directories(
            directories, nvcc.parent_path().parent_path());
    }

    append_environment_library_directories(directories, "LIBRARY_PATH");
#ifndef _WIN32
    append_environment_library_directories(directories, "LD_LIBRARY_PATH");
#endif

#ifdef _WIN32
    for (const char* variable : {"ProgramFiles", "ProgramFiles(x86)"}) {
        const char* program_files = std::getenv(variable);
        if (!program_files || !*program_files) {
            continue;
        }
        const auto cuda_parent = std::filesystem::path(program_files) /
            "NVIDIA GPU Computing Toolkit" / "CUDA";
        std::error_code ec;
        for (std::filesystem::directory_iterator it(cuda_parent, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (it->is_directory(ec) && !ec) {
                append_cuda_root_library_directories(directories, it->path());
            }
        }
    }
#elif defined(__linux__)
    // Distro CUDA packages put development symlinks in the ordinary
    // multiarch directory under /usr, while NVIDIA's repository uses
    // /usr/local/cuda[-M.m]/targets/<arch>-linux/lib.
    append_cuda_root_library_directories(directories, "/usr");
    append_cuda_root_library_directories(directories, "/usr/local/cuda");
    std::error_code ec;
    for (std::filesystem::directory_iterator it("/usr/local", ec), end;
         !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec) || ec) {
            continue;
        }
        const std::string name = it->path().filename().string();
        if (name.rfind("cuda-", 0) == 0) {
            append_cuda_root_library_directories(directories, it->path());
        }
    }
#endif
    return directories;
}

bool cuda_directory_has_libraries(
    const std::filesystem::path& directory,
    const std::vector<std::string>& libraries
) {
#ifdef _WIN32
    if (ESHKOL_HOST_CUDA_MAJOR > 0) {
        // Standard Windows toolkit roots contain a version component such as
        // `v12.4`. Reject a discovered v13.x installation for a CUDA 12
        // package. An explicitly supplied unversioned directory remains a
        // valid escape hatch for custom toolkit layouts.
        for (const auto& component : directory) {
            const std::string text = component.string();
            if (text.size() < 2 ||
                (text.front() != 'v' && text.front() != 'V') ||
                !std::isdigit(static_cast<unsigned char>(text[1]))) {
                continue;
            }
            char* end = nullptr;
            const long major = std::strtol(text.c_str() + 1, &end, 10);
            if (end != text.c_str() + 1 &&
                (*end == '\0' || *end == '.') &&
                major != ESHKOL_HOST_CUDA_MAJOR) {
                return false;
            }
        }
    }
#endif
    for (const auto& library : libraries) {
#ifdef _WIN32
        const auto development_file = directory / (library + ".lib");
#else
        const auto development_file = directory / ("lib" + library + ".so");
#endif
        std::error_code ec;
        if (!std::filesystem::is_regular_file(development_file, ec) || ec) {
            return false;
        }
#if defined(__linux__)
        if (ESHKOL_HOST_CUDA_MAJOR > 0 && library != "cudadevrt") {
            const auto versioned_file = directory /
                ("lib" + library + ".so." +
                 std::to_string(ESHKOL_HOST_CUDA_MAJOR));
            if (!std::filesystem::is_regular_file(versioned_file, ec) || ec) {
                return false;
            }
        }
#endif
    }
    return true;
}

std::string normalize_cxx_driver_path(std::string compiler) {
#ifdef _WIN32
    if (compiler.size() >= 3 &&
        std::isalpha(static_cast<unsigned char>(compiler[0])) &&
        compiler[1] == ':' && compiler[2] == '/') {
        std::replace(compiler.begin(), compiler.end(), '/', '\\');
    }
#endif
    return compiler;
}

#ifdef _WIN32
/** @brief (Windows) Convert a UTF-8 string to UTF-16 for Win32 wide APIs.
 *
 * Tries MultiByteToWideChar with CP_UTF8 first; if that fails (e.g. the
 * bytes are not valid UTF-8), falls back to the active code page (CP_ACP).
 * @return Wide-string conversion of @p value, or an empty wstring on
 *         failure (or if @p value is empty). */
std::wstring widen_utf8(std::string_view value) {
    if (value.empty()) {
        return {};
    }

    const auto* bytes = value.data();
    const int size = static_cast<int>(value.size());

    int required = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, size, nullptr, 0);
    if (required <= 0) {
        required = MultiByteToWideChar(CP_ACP, 0, bytes, size, nullptr, 0);
        if (required <= 0) {
            return {};
        }

        std::wstring wide(required, L'\0');
        if (MultiByteToWideChar(CP_ACP, 0, bytes, size, wide.data(), required) <= 0) {
            return {};
        }
        return wide;
    }

    std::wstring wide(required, L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, size, wide.data(), required) <= 0) {
        return {};
    }
    return wide;
}

/** @brief (Windows) Quote and backslash-escape a single argument per the
 *  Win32 CreateProcess command-line argument convention.
 *
 * Leaves the argument unquoted if it contains no whitespace or quote
 * characters; otherwise wraps it in double quotes, doubling backslashes
 * that immediately precede a quote (or the closing quote) as required by
 * the MSVC/Win32 argv parsing rules.
 * @param argument UTF-8 argument to quote.
 * @return Wide-string, quoted-as-needed form of @p argument (`""` if
 *         @p argument widens to empty). */
std::wstring quote_windows_argument(std::string_view argument) {
    const auto wide = widen_utf8(argument);
    if (wide.empty()) {
        return L"\"\"";
    }

    if (wide.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return wide;
    }

    std::wstring quoted;
    quoted.reserve(wide.size() + 2);
    quoted.push_back(L'"');

    std::size_t backslash_count = 0;
    for (wchar_t ch : wide) {
        if (ch == L'\\') {
            ++backslash_count;
            continue;
        }

        if (ch == L'"') {
            quoted.append(backslash_count * 2 + 1, L'\\');
            quoted.push_back(L'"');
            backslash_count = 0;
            continue;
        }

        quoted.append(backslash_count, L'\\');
        backslash_count = 0;
        quoted.push_back(ch);
    }

    quoted.append(backslash_count * 2, L'\\');
    quoted.push_back(L'"');
    return quoted;
}

/** @brief (Windows) Join and quote a list of arguments into a single
 *  space-separated command line suitable for CreateProcessW.
 *  @param arguments Argument list (first entry is conventionally argv[0]). */
std::wstring build_windows_command_line(const std::vector<std::string>& arguments) {
    std::wstring command_line;
    bool first = true;
    for (const auto& argument : arguments) {
        if (!first) {
            command_line.push_back(L' ');
        }
        first = false;
        command_line += quote_windows_argument(argument);
    }
    return command_line;
}
#endif

} // namespace

/** @brief Return the absolute path of the currently running executable.
 *
 * Platform-specific: uses GetModuleFileNameW on Windows,
 * _NSGetExecutablePath on macOS, and /proc/self/exe on Linux.
 * @return The executable's path, or an empty path if it cannot be
 *         determined (including on unsupported platforms). */
std::filesystem::path executable_path() {
#ifdef _WIN32
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        DWORD len = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (len == 0) {
            return {};
        }
        if (len < buffer.size()) {
            buffer.resize(len);
            return std::filesystem::path(buffer);
        }
        buffer.resize(buffer.size() * 2);
    }
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buffer(size, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
        return {};
    }
    return std::filesystem::path(buffer.c_str());
#elif defined(__linux__)
    std::array<char, 4096> buffer{};
    ssize_t len = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
    if (len <= 0) {
        return {};
    }
    buffer[static_cast<std::size_t>(len)] = '\0';
    return std::filesystem::path(buffer.data());
#else
    return {};
#endif
}

/** Return the directory containing the current executable (the parent of
 *  executable_path()), or empty if that path cannot be determined. */
std::filesystem::path executable_directory() {
    auto path = executable_path();
    if (path.empty()) {
        return {};
    }
    return path.parent_path();
}

/** Return the symlink-resolved directory containing the current executable.
 *  See the header for why co-located resolution must not use the launch
 *  path's parent. */
std::filesystem::path executable_real_directory() {
    auto path = executable_path();
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    auto real = std::filesystem::canonical(path, ec);
    if (ec || real.empty()) {
        // A canonicalization failure (deleted image, permission-denied
        // component) must not lose the co-located tier entirely: fall back to
        // the launch path, which is what the pre-real-path behavior used.
        return path.parent_path();
    }
    return real.parent_path();
}

/** Return the process's current working directory, or an empty path if
 *  it cannot be queried. */
std::filesystem::path current_directory() {
    std::error_code ec;
    auto cwd = std::filesystem::current_path(ec);
    return ec ? std::filesystem::path{} : cwd;
}

/** @brief Return the first of @p candidates that exists on disk, canonicalized.
 *  @return Canonical path string of the first existing candidate, or an
 *          empty string if none exist. */
std::string find_first_existing(const std::vector<std::filesystem::path>& candidates) {
    for (const auto& candidate : candidates) {
        auto resolved = canonical_if_exists(candidate);
        if (!resolved.empty()) {
            return resolved.string();
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Install-artifact resolution
// ---------------------------------------------------------------------------

/** Build stamp embedded in every archive, object and executable that contains
 *  this translation unit — libeshkol-runtime.a and libeshkol-static.a both do.
 *  archive_build_version() scans a candidate archive's bytes for it, which is
 *  how the driver notices that the archive it is about to link was built from
 *  a different Eshkol than the compiler doing the linking (the silent-ABI-skew
 *  case: same symbol set, different tagged-value/arena layout).
 *
 *  External linkage and `volatile`-free const data: the object file keeps the
 *  literal even though nothing in this build references it, and static-archive
 *  members are copied whole, so the stamp survives into every .a. */
extern "C" const char eshkol_runtime_build_stamp[] =
    "ESHKOL-RUNTIME" "-BUILD-STAMP:" ESHKOL_VERSION_STRING ";";

namespace {

/** The stamp's marker prefix, assembled at run time.
 *
 *  Deliberately NOT a single literal: this scanner is itself compiled into
 *  the archives it scans, and a contiguous copy of the marker here would be
 *  a second hit inside libeshkol-runtime.a with no version behind it. */
std::string build_stamp_marker() {
    return std::string("ESHKOL-RUNTIME") + "-BUILD-STAMP:";
}

/** Environment variable value, or nullptr when unset/empty. */
const char* nonempty_env(const char* name) {
    const char* value = std::getenv(name);
    return (value && value[0] != '\0') ? value : nullptr;
}

constexpr char kPathListSeparator =
#ifdef _WIN32
    ';';
#else
    ':';
#endif

/** Split a platform path list ("a:b:c") into its non-empty entries. */
std::vector<std::string> split_path_list(const char* value) {
    std::vector<std::string> entries;
    if (!value) {
        return entries;
    }
    std::stringstream stream(value);
    std::string entry;
    while (std::getline(stream, entry, kPathListSeparator)) {
        if (!entry.empty()) {
            entries.push_back(entry);
        }
    }
    return entries;
}

/** Append @p path at tier @p origin, skipping empties and any directory an
 *  earlier (i.e. higher-precedence) tier already contributed. */
void append_root(std::vector<InstallSearchRoot>& roots,
                 std::filesystem::path path,
                 InstallOrigin origin) {
    if (path.empty()) {
        return;
    }
    path = path.lexically_normal();
    for (const auto& existing : roots) {
        if (existing.path == path) {
            return;
        }
    }
    roots.push_back({std::move(path), origin});
}

/** The system install prefixes searched as a last resort.
 *
 *  $ESHKOL_SYSTEM_PREFIXES replaces the built-in list; it exists so an unusual
 *  install (or a packaging test that must not write to /usr) can describe its
 *  own system locations instead of having them hardcoded. */
std::vector<std::filesystem::path> system_prefixes() {
    if (const char* override_list = nonempty_env("ESHKOL_SYSTEM_PREFIXES")) {
        std::vector<std::filesystem::path> prefixes;
        for (auto& entry : split_path_list(override_list)) {
            prefixes.emplace_back(std::move(entry));
        }
        return prefixes;
    }
#ifdef _WIN32
    return {};
#else
    return {"/usr/local", "/usr", "/opt/homebrew"};
#endif
}

} // namespace

/** @brief Name of a precedence tier, for diagnostics. */
const char* install_origin_name(InstallOrigin origin) {
    switch (origin) {
        case InstallOrigin::EnvOverride:    return "ESHKOL_LIB_DIR";
        case InstallOrigin::ExplicitFlag:   return "-L path";
        case InstallOrigin::CoLocated:      return "compiler install";
        case InstallOrigin::WorkingTree:    return "working directory";
        case InstallOrigin::SystemFallback: return "system location";
        case InstallOrigin::NotFound:       break;
    }
    return "not found";
}

std::vector<InstallSearchRoot> install_library_roots(
    const std::vector<std::string>& explicit_dirs
) {
    std::vector<InstallSearchRoot> roots;

    // 1. The escape hatch. Absolute precedence: whatever the user pointed at
    //    is searched before anything the toolchain infers, so pointing it at
    //    an install always overrides a system copy.
    if (const char* env_lib = nonempty_env("ESHKOL_LIB_DIR")) {
        append_root(roots, env_lib, InstallOrigin::EnvOverride);
        append_root(roots, std::filesystem::path(env_lib) / "eshkol",
                    InstallOrigin::EnvOverride);
    }

    // 2. Explicit -L directories, in command-line order.
    for (const auto& dir : explicit_dirs) {
        append_root(roots, dir, InstallOrigin::ExplicitFlag);
    }

    // 3. The install the running compiler belongs to. The real path comes
    //    first; the launch path is kept as a secondary co-located root so an
    //    install that deliberately keeps its archives beside a symlink still
    //    resolves.
    for (const auto& base : {executable_real_directory(), executable_directory()}) {
        if (base.empty()) {
            continue;
        }
        append_root(roots, base, InstallOrigin::CoLocated);
#ifdef _WIN32
        // Multi-config Windows generators place executables in `<build>/<Config>/`
        // while precompiled stdlib artifacts (`stdlib.o` / `stdlib.bc`) live in
        // `<build>/` one level up.
        const std::string config_leaf = base.filename().string();
        if (config_leaf == "Release" || config_leaf == "Debug" ||
            config_leaf == "RelWithDebInfo" || config_leaf == "MinSizeRel") {
            append_root(roots, base.parent_path(), InstallOrigin::CoLocated);
        }
#endif
        append_root(roots, base / ".." / "lib", InstallOrigin::CoLocated);
        append_root(roots, base / ".." / "lib" / "eshkol", InstallOrigin::CoLocated);
    }

    // 4. Developer convenience: a build tree reachable from the cwd.
    auto cwd = current_directory();
    if (!cwd.empty()) {
        append_root(roots, cwd, InstallOrigin::WorkingTree);
        append_root(roots, cwd / "build", InstallOrigin::WorkingTree);
        append_root(roots, cwd / "build-verify", InstallOrigin::WorkingTree);
        append_root(roots, cwd.parent_path() / "build", InstallOrigin::WorkingTree);
        append_root(roots, cwd.parent_path() / "build-verify", InstallOrigin::WorkingTree);
    }

    // 5. System prefixes, last.
    for (const auto& prefix : system_prefixes()) {
        append_root(roots, prefix / "lib", InstallOrigin::SystemFallback);
        append_root(roots, prefix / "lib" / "eshkol", InstallOrigin::SystemFallback);
    }

    return roots;
}

std::vector<InstallSearchRoot> install_module_roots() {
    std::vector<InstallSearchRoot> roots;

    // $ESHKOL_LIB_DIR is documented for the native artifacts, but an install
    // whose .esk tree sits beside them must still be reachable through the
    // escape hatch. Callers verify the tree's identity (stdlib.esk) before
    // accepting a root, so a build directory named here is simply skipped.
    if (const char* env_lib = nonempty_env("ESHKOL_LIB_DIR")) {
        append_root(roots, env_lib, InstallOrigin::EnvOverride);
        append_root(roots, std::filesystem::path(env_lib) / "lib",
                    InstallOrigin::EnvOverride);
    }

    for (const auto& base : {executable_real_directory(), executable_directory()}) {
        if (base.empty()) {
            continue;
        }
        append_root(roots, base / "lib", InstallOrigin::CoLocated);
        append_root(roots, base / ".." / "lib", InstallOrigin::CoLocated);
        append_root(roots, base / ".." / "share" / "eshkol" / "lib",
                    InstallOrigin::CoLocated);
    }

    auto cwd = current_directory();
    if (!cwd.empty()) {
        append_root(roots, cwd / "lib", InstallOrigin::WorkingTree);
        append_root(roots, cwd.parent_path() / "lib", InstallOrigin::WorkingTree);
        append_root(roots, cwd / "share" / "eshkol" / "lib", InstallOrigin::WorkingTree);
    }

    for (const auto& prefix : system_prefixes()) {
        append_root(roots, prefix / "share" / "eshkol" / "lib",
                    InstallOrigin::SystemFallback);
    }

    return roots;
}

ResolvedInstallArtifact resolve_install_artifact(
    const std::vector<InstallSearchRoot>& roots,
    const std::vector<std::string>& leaf_names
) {
    return resolve_install_artifact(roots, leaf_names, InstallArtifactAdmission{});
}

ResolvedInstallArtifact resolve_install_artifact(
    const std::vector<InstallSearchRoot>& roots,
    const std::vector<std::string>& leaf_names,
    const InstallArtifactAdmission& belongs_to_this_build
) {
    // Location-major: a root is exhausted before the next one is opened.
    for (const auto& root : roots) {
        for (const auto& leaf : leaf_names) {
            auto resolved = canonical_if_exists(root.path / leaf);
            if (resolved.empty()) {
                continue;
            }
            // A system prefix is searched because it might hold this build's
            // install, not because anyone named it. A file there that another
            // build produced is not this compiler's artifact.
            if (root.origin == InstallOrigin::SystemFallback &&
                belongs_to_this_build &&
                !belongs_to_this_build(resolved.string())) {
                continue;
            }
            return {resolved.string(), root.origin, root.path};
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Module source resolution — the single authority for require/import/load
// ---------------------------------------------------------------------------

namespace {

/** @brief `$ESHKOL_PATH` entry separator: `;` on Windows, `:` elsewhere. */
constexpr char module_path_separator =
#ifdef _WIN32
    ';';
#else
    ':';
#endif

/** @brief Optional sink for module-search diagnostics; null unless a driver
 *  installs one.
 *
 *  This file must keep linking on its OWN — `cuda_runtime_link_args_test`
 *  links `platform_runtime.cpp.o` plus one test TU and nothing else — so the
 *  resolver cannot call the logger directly: doing so left an undefined
 *  `eshkol_printf` in that link on every Linux lane. The diagnostic is
 *  therefore injected by whoever owns the `-d` flag. */
ModuleSearchDiagnostic g_module_search_diagnostic = nullptr;

/** @brief Report a skipped search-path entry, if anyone is listening. */
void note_module_search(const char* message, const std::string& detail) {
    if (g_module_search_diagnostic) {
        g_module_search_diagnostic(message, detail.c_str());
    }
}

/** @brief Stack of directories pushed by ScopedRequiringFile.
 *
 *  Thread-local: module resolution is a compile-time activity that happens on
 *  the thread driving the compilation, and a runtime worker thread must never
 *  inherit a half-built stack from it. */
thread_local std::vector<std::string> g_requiring_dirs;

/** @brief Canonical path of @p candidate when it names an existing regular
 *  file (symlinks followed), else an empty string.
 *
 *  Regular-file — not merely "exists" — because a directory that happens to
 *  share a module's spelling is not a module: accepting it produced a path
 *  that every later open() failed on, one tier too late to try the next
 *  candidate. */
std::string module_file_if_regular(const std::filesystem::path& candidate) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
        return {};
    }
    auto canonical = std::filesystem::weakly_canonical(candidate, ec);
    if (ec) {
        canonical = std::filesystem::absolute(candidate, ec);
        if (ec) return {};
    }
    return canonical.string();
}

/** @brief The relative file names @p module_name may be spelled as.
 *
 *  A dotted module name yields exactly one (`a/b.esk`).  A path literal
 *  yields the verbatim spelling and, when it does not already end in `.esk`,
 *  the extension-appended one — both probed inside every tier, so an omitted
 *  extension resolves wherever the file lives rather than only when the
 *  working directory happens to hold it. */
std::vector<std::string> module_path_candidates(std::string module_name) {
    std::replace(module_name.begin(), module_name.end(), '\\', '/');
    const bool has_extension = module_name.size() >= 4 &&
        module_name.compare(module_name.size() - 4, 4, ".esk") == 0;
    const bool is_path_literal = has_extension || module_name.front() == '.' ||
                                 module_name.find('/') != std::string::npos;

    if (!is_path_literal) {
        std::string dotted = module_name;
        for (char& c : dotted) {
            if (c == '.') c = '/';
        }
        return {dotted + ".esk"};
    }

    if (has_extension) {
        return {module_name};
    }
    return {module_name, module_name + ".esk"};
}

struct StdlibModule {
    const char* path;
    const char* sha256;
    bool precompiled;
};

constexpr StdlibModule stdlib_modules[] = {
#include <eshkol/stdlib_modules.inc>
};

std::vector<std::string> module_entry_points(const std::vector<std::string>& candidates) {
    auto directory = std::filesystem::path(candidates.back()).replace_extension();
    return {(directory / (directory.filename().string() + ".esk")).generic_string(),
            (directory / "index.esk").generic_string()};
}

const StdlibModule* find_stdlib_module(const std::vector<std::string>& candidates) {
    auto find = [](const std::filesystem::path& path) -> const StdlibModule* {
        const auto key = path.lexically_normal().generic_string();
        const auto end = std::end(stdlib_modules);
        auto it = std::lower_bound(std::begin(stdlib_modules), end, key,
            [](const StdlibModule& module, const std::string& relative) {
                return module.path < relative;
            });
        return it != end && it->path == key ? it : nullptr;
    };
    for (const auto& candidate : candidates) {
        if (auto module = find(candidate)) return module;
    }
    for (const auto& entry : module_entry_points(candidates)) {
        if (auto module = find(entry)) return module;
    }
    return nullptr;
}

const StdlibModule* stdlib_module(const std::string& name) {
    if (!eshkol_module_name_allowed(name.c_str())) return nullptr;
    return find_stdlib_module(module_path_candidates(name));
}

// A relocated build executable may use its own source installation when
// explicitly selected. An environment path cannot grant this status to a
// different directory, and module contents still have to match the manifest.
#ifndef __EMSCRIPTEN__
bool configured_build_source_requested() {
    const char* configured = nonempty_env("ESHKOL_PATH");
    if (!configured) return false;
    std::istringstream entries(configured);
    std::string entry;
    while (std::getline(entries, entry, module_path_separator)) {
        std::error_code ec;
        if (!entry.empty() && std::filesystem::equivalent(entry, ESHKOL_MODULE_SOURCE_DIR, ec))
            return true;
    }
    return false;
}
#endif

std::string verified_module(const std::filesystem::path& root, const StdlibModule& module) {
    std::string path = module_file_if_regular(root / module.path);
    if (path.empty()) return {};
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    SysSha256 hash;
    sys_sha256_init(&hash);
    unsigned char buffer[8192];
    while (file.read(reinterpret_cast<char*>(buffer), sizeof(buffer)) || file.gcount()) {
        sys_sha256_update(&hash, buffer, static_cast<size_t>(file.gcount()));
    }
    if (!file.eof() || file.bad()) return {};
    unsigned char digest[32];
    sys_sha256_final(&hash, digest);
    static constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(digest); ++i) {
        if (module.sha256[2 * i] != hex[digest[i] >> 4] ||
            module.sha256[2 * i + 1] != hex[digest[i] & 15]) return {};
    }
    return path;
}

/** @brief First candidate of @p candidates that exists under @p dir. */
std::string probe_module_dir(const std::filesystem::path& dir,
                             const std::vector<std::string>& candidates) {
    for (const auto& candidate : candidates) {
        auto resolved = module_file_if_regular(dir / candidate);
        if (!resolved.empty()) {
            return resolved;
        }
    }
    return {};
}

} // namespace

void set_module_search_diagnostic(ModuleSearchDiagnostic sink) {
    g_module_search_diagnostic = sink;
}

InstallSearchRoot module_source_root() {
    const auto roots = install_module_roots();

    // The Eshkol module tree is the one that actually carries stdlib.esk.
    for (const auto& root : roots) {
        std::error_code ec;
        if (std::filesystem::exists(root.path / "stdlib.esk", ec)) {
            return root;
        }
    }

#ifndef __EMSCRIPTEN__
    if (configured_build_source_requested())
        return {std::filesystem::path(ESHKOL_MODULE_SOURCE_DIR), InstallOrigin::WorkingTree};
#endif

    // No root carried stdlib.esk. Fall back to the first directory that at
    // least exists, so a partial install still resolves user modules — but
    // never promote $ESHKOL_LIB_DIR here: it names a directory of native
    // archives, and accepting it as the module root would point (require …)
    // at a build directory with no .esk files in it.
    for (const auto& root : roots) {
        if (root.origin == InstallOrigin::EnvOverride) {
            continue;
        }
        std::error_code ec;
        if (std::filesystem::is_directory(root.path, ec)) {
            return root;
        }
    }

    return {};
}

std::string resolve_module_source_path(const std::string& module_name,
                                       const std::string& base_dir,
                                       const std::string& lib_dir) {
    if (!eshkol_module_name_allowed(module_name.c_str()) ||
        module_name.find('\0') != std::string::npos) return {};
    const auto candidates = module_path_candidates(module_name);
    if (const auto* module = find_stdlib_module(candidates)) {
        // These roots are independent of the launch spelling and project.
        // Hash the selected source against this compiler's identity manifest.
        static const auto installed_roots = [] {
            std::vector<std::filesystem::path> roots;
#ifdef __EMSCRIPTEN__
            roots.emplace_back("/lib"); // differential runner's staged image
#else
            auto bin = executable_real_directory();
            if (!bin.empty()) {
                roots.push_back(bin / "lib");
                roots.push_back(bin / ".." / "share" / "eshkol" / "lib");
                roots.push_back(bin / ".." / "lib");
                std::error_code ec;
                if (std::filesystem::equivalent(bin, ESHKOL_MODULE_BUILD_DIR, ec) ||
                    std::filesystem::equivalent(bin.parent_path(), ESHKOL_MODULE_BUILD_DIR, ec)) {
                    roots.emplace_back(ESHKOL_MODULE_SOURCE_DIR);
                }
            }
            if (!nonempty_env("ESHKOL_SYSTEM_PREFIXES")) {
                for (const auto& prefix : system_prefixes())
                    roots.push_back(prefix / "share" / "eshkol" / "lib");
            }
#endif
            return roots;
        }();
        for (const auto& root : installed_roots) {
            auto path = verified_module(root, *module);
            if (!path.empty()) return path;
        }
#ifndef __EMSCRIPTEN__
        if (configured_build_source_requested()) return verified_module(ESHKOL_MODULE_SOURCE_DIR, *module);
#endif
        return {};
    }

    // Tier 1: the directory of the file doing the require/import/load. A
    // program's own sources come before anything else, so moving the program
    // does not change which files it loads.
    const std::string effective_base = base_dir.empty() ? std::string(".") : base_dir;
    if (auto found = probe_module_dir(effective_base, candidates); !found.empty()) {
        return found;
    }

    // Tier 2: the working directory / project root. A dotted module like
    // `src.core.encoder.x` is rooted at the project, not at the requiring
    // file's directory — so a file in tests/gates/ that (require src.core…)
    // resolves against ./src/…, not tests/gates/src/….
    if (effective_base != ".") {
        if (auto found = probe_module_dir(".", candidates); !found.empty()) {
            return found;
        }
    }

    // Tier 3: $ESHKOL_PATH — the explicit override, which the `-I` flags are
    // merged into. Ahead of the install for the same reason $ESHKOL_LIB_DIR
    // precedes every archive location: a location the user asked for must not
    // be silently outranked by a copy that ships with the compiler. Empty
    // segments, missing directories and files-posing-as-directories are
    // skipped — they cannot hold modules.
    if (const char* eshkol_path = std::getenv("ESHKOL_PATH")) {
        std::stringstream stream(eshkol_path);
        std::string search_dir;
        while (std::getline(stream, search_dir, module_path_separator)) {
            if (search_dir.empty()) continue;
            std::error_code ec;
            std::filesystem::path dir(search_dir);
            // Flagged in debug mode so a "module not found" is easy to trace
            // back to a misconfigured path. Known pitfalls:
            //   ESHKOL_PATH=":x"              → empty leading segment
            //   ESHKOL_PATH="/does/not/exist" → valid syntax, wrong content
            //   ESHKOL_PATH="/etc/passwd"     → a file, not a directory
            if (!std::filesystem::exists(dir, ec) || ec) {
                note_module_search("ESHKOL_PATH entry does not exist", search_dir);
                continue;
            }
            if (!std::filesystem::is_directory(dir, ec) || ec) {
                note_module_search("ESHKOL_PATH entry is not a directory", search_dir);
                continue;
            }
            if (auto found = probe_module_dir(dir, candidates); !found.empty()) {
                return found;
            }
        }
    }

    // Explicit library roots also support directory entry points.
    const auto entries = module_entry_points(candidates);
    auto probe_library = [&](const std::filesystem::path& root) {
        auto path = probe_module_dir(root, candidates);
        return path.empty() ? probe_module_dir(root, entries) : path;
    };
    if (const char* library = nonempty_env("ESHKOL_LIB_DIR")) {
        for (auto root : {std::filesystem::path(library), std::filesystem::path(library) / "lib"}) {
            auto path = probe_library(root);
            if (!path.empty()) return path;
        }
    }
    if (!lib_dir.empty()) {
        auto path = probe_library(lib_dir);
        if (!path.empty()) return path;
    }
    if (nonempty_env("ESHKOL_SYSTEM_PREFIXES")) {
        for (const auto& prefix : system_prefixes()) {
            auto path = probe_library(prefix / "share" / "eshkol" / "lib");
            if (!path.empty()) return path;
        }
    }
    return {};
}

ScopedRequiringFile::ScopedRequiringFile(const std::string& source_path) {
    if (source_path.empty()) {
        return;
    }
    // Pseudo-paths ("<repl>", "<string>", "-e") name no directory; leaving the
    // stack untouched keeps resolution rooted at the working directory, which
    // is the right answer for a form that came from a terminal or a flag.
    if (source_path.front() == '<') {
        return;
    }
    std::string dir = std::filesystem::path(source_path).parent_path().string();
    if (dir.empty()) {
        dir = ".";
    }
    g_requiring_dirs.push_back(std::move(dir));
    pushed_ = true;
}

ScopedRequiringFile::~ScopedRequiringFile() {
    if (pushed_ && !g_requiring_dirs.empty()) {
        g_requiring_dirs.pop_back();
    }
}

std::string current_requiring_directory() {
    return g_requiring_dirs.empty() ? std::string(".") : g_requiring_dirs.back();
}

std::string archive_build_version(const std::filesystem::path& artifact) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(artifact, ec) || ec) {
        return {};
    }

    std::ifstream stream(artifact, std::ios::binary);
    if (!stream) {
        return {};
    }

    const std::string marker = build_stamp_marker();
    constexpr std::size_t kChunkSize = 1u << 20;
    // Version strings are short; anything longer is not a stamp.
    constexpr std::size_t kMaxVersionLength = 64;

    std::string window;
    std::string chunk(kChunkSize, '\0');
    while (stream.read(chunk.data(), static_cast<std::streamsize>(kChunkSize)) ||
           stream.gcount() > 0) {
        window.append(chunk.data(), static_cast<std::size_t>(stream.gcount()));

        std::size_t search_from = 0;
        for (;;) {
            const auto hit = window.find(marker, search_from);
            if (hit == std::string::npos) {
                break;
            }
            const auto value_begin = hit + marker.size();
            const auto terminator = window.find(';', value_begin);
            if (terminator == std::string::npos) {
                // The stamp straddles the chunk boundary — keep it in the
                // window and resume once more bytes are in.
                if (window.size() - hit <= marker.size() + kMaxVersionLength) {
                    window.erase(0, hit);
                    search_from = 0;
                    break;
                }
                search_from = value_begin;
                continue;
            }
            const auto length = terminator - value_begin;
            if (length > 0 && length <= kMaxVersionLength) {
                std::string version = window.substr(value_begin, length);
                const bool printable = std::all_of(
                    version.begin(), version.end(),
                    [](unsigned char c) { return c >= 0x20 && c < 0x7f; });
                if (printable) {
                    return version;
                }
            }
            search_from = terminator + 1;
        }

        // Retain a marker-sized tail so a stamp split across chunks is found.
        const std::size_t keep = marker.size() + kMaxVersionLength;
        if (window.size() > keep) {
            window.erase(0, window.size() - keep);
        }
    }

    return {};
}

InstallArtifactNote describe_install_artifact(std::string_view label,
                                             const ResolvedInstallArtifact& artifact,
                                             bool verify_version) {
    InstallArtifactNote note;
    if (!artifact.found()) {
        return note;
    }

    const std::string stamped =
        verify_version ? archive_build_version(artifact.path) : std::string();
    const bool version_known = !stamped.empty();
    const bool version_differs = version_known && stamped != ESHKOL_VERSION_STRING;

    if (version_differs) {
        note.severe = true;
        note.text = "the " + std::string(label) + " being linked, " + artifact.path +
                    ", was built from Eshkol " + stamped + " but this compiler is " +
                    ESHKOL_VERSION_STRING +
                    " — generated programs would mix runtime versions. It was found"
                    " via the " + install_origin_name(artifact.origin) +
                    ". Set ESHKOL_LIB_DIR to the directory holding the matching"
                    " archive, or reinstall so the archive sits beside the compiler.";
        return note;
    }

    if (artifact.origin == InstallOrigin::SystemFallback) {
        note.text = "using the " + std::string(label) + " from a system location, " +
                    artifact.path +
                    " — no matching artifact is installed beside this compiler" +
                    (version_known
                         ? " (versions agree: " + stamped + ")"
                         : std::string(" (it carries no build stamp, so it cannot"
                                       " be confirmed to match)")) +
                    ". Set ESHKOL_LIB_DIR to override.";
    }
    return note;
}

/** @brief Determine the current user's home directory.
 *
 * Prefers $HOME; on Windows also tries %USERPROFILE% and %APPDATA%;
 * falls back to the current working directory if none are set.
 * @return Home directory path, or empty string if none could be found. */
std::string home_directory() {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return home;
    }

#ifdef _WIN32
    const char* user_profile = std::getenv("USERPROFILE");
    if (user_profile && user_profile[0] != '\0') {
        return user_profile;
    }

    const char* app_data = std::getenv("APPDATA");
    if (app_data && app_data[0] != '\0') {
        return app_data;
    }
#endif

    auto cwd = current_directory();
    return cwd.empty() ? std::string{} : cwd.string();
}

/** Return whether standard input is connected to an interactive terminal. */
bool stdin_isatty() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0;
#else
    return isatty(fileno(stdin)) != 0;
#endif
}

/** Return whether standard output is connected to an interactive terminal. */
bool stdout_isatty() {
#ifdef _WIN32
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

/** @brief (Windows) Configure the console for interactive UTF-8 output.
 *
 * Sets the console output (and, if stdin is a TTY, input) code page to
 * UTF-8, and enables ANSI virtual terminal processing on stdout when
 * available. On non-Windows platforms this is a no-op that returns false.
 * @return false if stdout is not a TTY (or on non-Windows builds);
 *         otherwise the result of stdout_supports_utf8(). */
bool initialize_interactive_console() {
#ifdef _WIN32
    if (!stdout_isatty()) {
        return false;
    }

    SetConsoleOutputCP(CP_UTF8);
    if (stdin_isatty()) {
        SetConsoleCP(CP_UTF8);
    }

    HANDLE stdout_handle = GetStdHandle(STD_OUTPUT_HANDLE);
    if (stdout_handle != nullptr && stdout_handle != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(stdout_handle, &mode)) {
#ifdef ENABLE_VIRTUAL_TERMINAL_PROCESSING
            SetConsoleMode(stdout_handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#endif
        }
    }

    return stdout_supports_utf8();
#else
    return false;
#endif
}

/** @brief Report whether stdout can be expected to render UTF-8 correctly.
 *  @return On Windows, true only if stdout is a TTY with its output code
 *          page set to CP_UTF8; on other platforms, always true. */
bool stdout_supports_utf8() {
#ifdef _WIN32
    return stdout_isatty() && GetConsoleOutputCP() == CP_UTF8;
#else
    return true;
#endif
}

/** @brief Generate a unique path in the system temp directory (or the
 *  current directory if the temp directory can't be determined).
 *
 * Combines @p stem with a random 64-bit value and an attempt counter,
 * retrying up to 128 times to avoid colliding with an existing file.
 * @param stem Base filename component.
 * @param extension Filename suffix (e.g. ".ll"), appended verbatim.
 * @return A path that did not exist at the time of the check (best
 *         effort; not reserved/created). */
std::filesystem::path make_temp_path(std::string_view stem, std::string_view extension) {
    std::error_code ec;
    auto temp_dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
        temp_dir = current_directory();
    }

    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    std::mt19937_64 rng(static_cast<std::mt19937_64::result_type>(ticks));

    for (int attempt = 0; attempt < 128; ++attempt) {
        auto candidate = temp_dir /
            (std::string(stem) + "_" + std::to_string(rng()) + "_" + std::to_string(attempt) + std::string(extension));

        if (!std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }

    return temp_dir / (std::string(stem) + std::string(extension));
}

/** @brief Resolve the C++ driver used to link generated programs.
 *
 * An explicit ESHKOL_CXX_COMPILER runtime override wins. Otherwise the exact
 * build-time compiler is retained when it still exists, then PATH and standard
 * LLVM installation roots are searched. This keeps installed packages
 * relocatable without weakening reproducible build-tree links. */
std::string cxx_compiler() {
    if (const char* override_compiler = std::getenv("ESHKOL_CXX_COMPILER")) {
        if (*override_compiler) {
            return normalize_cxx_driver_path(override_compiler);
        }
    }

    const std::string configured = normalize_cxx_driver_path(ESHKOL_HOST_CXX_COMPILER);
    if (auto compiler = executable_if_available(configured); !compiler.empty()) {
        return compiler.string();
    }

#ifdef _WIN32
    for (const std::string_view name : {"clang++-21.exe", "clang++.exe"}) {
        if (auto compiler = executable_on_path(name); !compiler.empty()) {
            return compiler.string();
        }
    }

    std::vector<std::filesystem::path> candidates;
    for (const char* root_name : {"LLVM_HOME", "LLVM_ROOT"}) {
        if (const char* root = std::getenv(root_name); root && *root) {
            candidates.emplace_back(std::filesystem::path(root) / "bin" / "clang++.exe");
        }
    }
    if (const char* program_files = std::getenv("ProgramFiles"); program_files && *program_files) {
        candidates.emplace_back(
            std::filesystem::path(program_files) / "LLVM" / "bin" / "clang++.exe");
    }
    for (const auto& candidate : candidates) {
        if (auto compiler = executable_if_available(candidate); !compiler.empty()) {
            return compiler.string();
        }
    }
    return "clang++.exe";
#else
    const std::string versioned = "clang++-" + std::to_string(ESHKOL_HOST_LLVM_MAJOR);
    for (const auto& name : {versioned, std::string("clang++"), std::string("c++")}) {
        if (auto compiler = executable_on_path(name); !compiler.empty()) {
            return compiler.string();
        }
    }
    return "c++";
#endif
}

std::string compiler_rt_builtins_library() {
#if defined(_WIN32) && !defined(__MINGW32__)
#  if defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__)
    constexpr std::string_view architecture = "aarch64";
#  elif defined(_M_X64) || defined(__x86_64__) || defined(__amd64__)
    constexpr std::string_view architecture = "x86_64";
#  else
    return {};
#  endif

    std::vector<std::filesystem::path> toolchain_roots;
    const auto append_root = [&toolchain_roots](std::filesystem::path root) {
        if (root.empty()) {
            return;
        }
        std::error_code ec;
        if (!std::filesystem::is_directory(root, ec) || ec) {
            return;
        }
        auto canonical = std::filesystem::weakly_canonical(root, ec);
        if (!ec) {
            root = std::move(canonical);
        }
        if (std::find(toolchain_roots.begin(), toolchain_roots.end(), root) ==
            toolchain_roots.end()) {
            toolchain_roots.emplace_back(std::move(root));
        }
    };

    // The selected driver is authoritative.  Resolve a bare override through
    // PATH before deriving LLVM's stable <root>/lib/clang layout.
    std::filesystem::path compiler_path = cxx_compiler();
    auto compiler = executable_if_available(compiler_path);
    if (compiler.empty() && !compiler_path.has_parent_path()) {
        compiler = executable_on_path(compiler_path.string());
    }
    if (!compiler.empty()) {
        append_root(compiler.parent_path().parent_path());
    }

    // Environment roots are consumer-side fallbacks for installations whose
    // compiler launcher lives outside the SDK root. LLVM_DIR commonly names
    // <root>/lib/cmake/llvm, whereas LLVM_HOME/LLVM_ROOT name <root>.
    for (const char* variable : {"LLVM_HOME", "LLVM_ROOT"}) {
        if (const char* value = std::getenv(variable); value && *value) {
            append_root(value);
        }
    }
    if (const char* llvm_dir = std::getenv("LLVM_DIR"); llvm_dir && *llvm_dir) {
        auto root = std::filesystem::path(llvm_dir);
        if (root.filename() == "llvm" && root.parent_path().filename() == "cmake") {
            root = root.parent_path().parent_path().parent_path();
        }
        append_root(std::move(root));
    }
    for (const char* variable : {"ProgramFiles", "ProgramFiles(x86)"}) {
        if (const char* value = std::getenv(variable); value && *value) {
            append_root(std::filesystem::path(value) / "LLVM");
        }
    }

    const std::string archive_name =
        "clang_rt.builtins-" + std::string(architecture) + ".lib";
    const std::string required_major = std::to_string(ESHKOL_HOST_LLVM_MAJOR);

    const auto regular_archive = [](const std::filesystem::path& candidate) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
            return std::string{};
        }
        auto canonical = std::filesystem::weakly_canonical(candidate, ec);
        return (ec ? candidate : canonical).string();
    };

    // Official LLVM packages use lib/clang/<major>/lib/windows. Check that
    // exact ABI-compatible major first, then accept a patch-qualified folder
    // of the same major for downstream LLVM distributions.
    for (const auto& root : toolchain_roots) {
        const auto clang_root = root / "lib" / "clang";
        if (auto archive = regular_archive(
                clang_root / required_major / "lib" / "windows" / archive_name);
            !archive.empty()) {
            return archive;
        }

        std::error_code ec;
        std::vector<std::filesystem::path> matching_versions;
        for (std::filesystem::directory_iterator it(clang_root, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec) || ec) {
                continue;
            }
            const std::string version = it->path().filename().string();
            if (version == required_major ||
                version.rfind(required_major + ".", 0) == 0) {
                matching_versions.push_back(it->path());
            }
        }
        std::sort(matching_versions.rbegin(), matching_versions.rend());
        for (const auto& version_dir : matching_versions) {
            if (auto archive = regular_archive(
                    version_dir / "lib" / "windows" / archive_name);
                !archive.empty()) {
                return archive;
            }
        }
    }
#endif
    return {};
}

std::string cxx_driver_link_arg(std::string argument) {
#ifdef _WIN32
    if (argument.size() >= 3 &&
        std::isalpha(static_cast<unsigned char>(argument[0])) &&
        argument[1] == ':' &&
        argument[2] == '/') {
        std::replace(argument.begin(), argument.end(), '/', '\\');
    }

    const bool is_path =
        argument.find('/') != std::string::npos ||
        argument.find('\\') != std::string::npos;
    if (!is_path && argument.size() > 4) {
        const auto suffix_offset = argument.size() - 4;
        const bool is_bare_msvc_library =
            argument[suffix_offset] == '.' &&
            std::tolower(static_cast<unsigned char>(argument[suffix_offset + 1])) == 'l' &&
            std::tolower(static_cast<unsigned char>(argument[suffix_offset + 2])) == 'i' &&
            std::tolower(static_cast<unsigned char>(argument[suffix_offset + 3])) == 'b';
        if (is_bare_msvc_library) {
            argument.resize(suffix_offset);
            return "-l" + argument;
        }
    }
#endif
    return argument;
}

/** Return the configured host `llc` executable path (ESHKOL_HOST_LLC_EXECUTABLE). */
std::string llc_executable() {
    return ESHKOL_HOST_LLC_EXECUTABLE;
}

/** Return the platform's native executable file suffix (e.g. ".exe" on
 *  Windows, empty elsewhere), from ESHKOL_HOST_EXECUTABLE_SUFFIX. */
std::string executable_suffix() {
    return ESHKOL_HOST_EXECUTABLE_SUFFIX;
}

/** @brief Build a platform-native static library filename from @p stem
 *  (e.g. "libfoo.a" on POSIX, "foo.lib" on Windows), using the configured
 *  ESHKOL_HOST_STATIC_LIBRARY_PREFIX/SUFFIX. */
std::string static_library_name(std::string_view stem) {
    return std::string(ESHKOL_HOST_STATIC_LIBRARY_PREFIX) +
           std::string(stem) +
           std::string(ESHKOL_HOST_STATIC_LIBRARY_SUFFIX);
}

std::vector<std::string> cuda_runtime_link_args(
    const std::vector<std::string>& libraries
) {
    std::vector<std::string> args;
    if (libraries.empty()) {
        return args;
    }

    for (const auto& directory : cuda_library_directories()) {
        if (!cuda_directory_has_libraries(directory, libraries)) {
            continue;
        }
        // Generated links are launched shell-free, so the native Windows path
        // form is the correct driver argument. Avoid generic_string<char>()
        // here: current MSVC STL headers lower its slash conversion through
        // __std_replace_copy_2, an evolving STL helper that is absent from
        // older (but otherwise compatible) consumer import libraries. That
        // made relocated ClangCL packages fail cache/AOT links before CUDA was
        // even consulted. On POSIX, string() already uses '/' separators.
        const std::string native_directory = directory.string();
        args.push_back("-L" + native_directory);
#if defined(__linux__)
        args.push_back("-Wl,-rpath," + native_directory);
        args.push_back("-Wl,-rpath-link," + native_directory);
#endif
        break;
    }

    for (const auto& library : libraries) {
        if (library.empty()) {
            continue;
        }
#if defined(__linux__)
        if (ESHKOL_HOST_CUDA_MAJOR > 0 && library != "cudadevrt") {
            // Fail closed on ABI-major drift. A CUDA 12 release must not bind
            // an ambient CUDA 13 development symlink merely because no CUDA
            // 12 directory was found above. GNU-compatible drivers accept the
            // exact-filename -l: form and still search their standard paths.
            args.push_back("-l:lib" + library + ".so." +
                           std::to_string(ESHKOL_HOST_CUDA_MAJOR));
            continue;
        }
#endif
        args.push_back("-l" + library);
    }
    return args;
}

/** @brief Parse the configured ESHKOL_HOST_RUNTIME_LINK_ARGS (a
 *  semicolon-separated list) into individual linker argument strings.
 *
 * Skips empty items. On Windows, converts leading drive-letter
 * forward-slash paths (e.g. "C:/...") to backslashes.
 * @return The parsed list of linker arguments. */
std::vector<std::string> host_runtime_link_args() {
    std::vector<std::string> args;
    std::vector<std::string> cuda_libraries;
    std::stringstream stream(ESHKOL_HOST_RUNTIME_LINK_ARGS);
    std::string item;

#ifdef __linux__
    // Binary Linux releases may carry runtime dependencies in
    // lib/eshkol/runtime-deps beside the executables (none today: image I/O
    // codecs are built into the runtime).  When that directory exists, put it
    // on the generated program's search and run paths; ordinary source
    // builds are unchanged.
    const auto executable_dir = executable_directory();
    const auto dependency_dir = executable_dir.empty()
        ? std::filesystem::path{}
        : canonical_if_exists(executable_dir.parent_path() / "lib" / "eshkol" /
                              "runtime-deps");
    std::error_code dependency_dir_error;
    const bool has_packaged_dependency_dir =
        !dependency_dir.empty() &&
        std::filesystem::is_directory(dependency_dir, dependency_dir_error) &&
        !dependency_dir_error;
    if (has_packaged_dependency_dir) {
        const std::string directory = dependency_dir.generic_string();
        args.push_back("-L" + directory);
        args.push_back("-Wl,-rpath," + directory);
        args.push_back("-Wl,-rpath-link," + directory);
    }
#endif

    while (std::getline(stream, item, ';')) {
        if (!item.empty()) {
#ifdef __APPLE__
            static constexpr std::string_view provider_marker =
                "__ESHKOL_PROVIDER__/";
            if (item.rfind(provider_marker, 0) == 0) {
                // The payload is filename|build-tree fallback.  Prefer the
                // package-local provider after relocation; source-tree builds
                // retain the fallback so normal developer AOT remains usable.
                const std::string payload = item.substr(provider_marker.size());
                const auto separator = payload.find('|');
                const std::string filename = payload.substr(0, separator);
                const std::string fallback = separator == std::string::npos
                    ? std::string{}
                    : payload.substr(separator + 1);
                const auto executable_dir = executable_directory();
                const auto provider_dir = executable_dir.empty()
                    ? std::filesystem::path{}
                    : executable_dir.parent_path() / "lib" / "eshkol" /
                          "providers";
                std::error_code ec;
                const auto provider_status = std::filesystem::symlink_status(
                    provider_dir, ec);
                auto packaged = provider_dir / filename;
                ec.clear();
                const bool safe_provider_dir = !provider_dir.empty() &&
                    !ec && std::filesystem::is_directory(provider_status) &&
                    !std::filesystem::is_symlink(provider_status);
                // SDK packages commonly publish a fully-versioned filename
                // (libfoo.0.1.23.dylib) while the imported target records its
                // ABI filename (libfoo.0.dylib). Accept only a same-family,
                // regular dylib from the package; never scan outside it.
                if (safe_provider_dir &&
                    !std::filesystem::is_regular_file(packaged)) {
                    const auto stem_end = filename.find('.');
                    const std::string family = filename.substr(
                        0, stem_end == std::string::npos ? filename.size() : stem_end);
                    for (const auto& entry : std::filesystem::directory_iterator(
                             provider_dir, std::filesystem::directory_options::none, ec)) {
                        if (ec) break;
                        const auto name = entry.path().filename().string();
                        if (name.rfind(family, 0) == 0 &&
                            entry.path().extension() == ".dylib" &&
                            std::filesystem::is_regular_file(entry.path())) {
                            packaged = entry.path();
                            break;
                        }
                    }
                }
                ec.clear();
                const auto file_status = std::filesystem::symlink_status(packaged, ec);
                if (safe_provider_dir && !ec &&
                    std::filesystem::is_regular_file(file_status)) {
                    args.push_back(std::filesystem::absolute(packaged).string());
                    args.push_back("-Wl,-rpath,@loader_path/../lib/eshkol/providers");
                } else if (!fallback.empty()) {
                    args.push_back(fallback);
                    const auto fallback_dir = std::filesystem::path(fallback).parent_path();
                    if (!fallback_dir.empty()) {
                        args.push_back("-Wl,-rpath," + fallback_dir.string());
                    }
                } else {
                    args.push_back("/__eshkol_provider_missing__/" + filename);
                }
                continue;
            }
            static constexpr std::string_view openssl_static_marker =
                "__ESHKOL_OPENSSL_STATIC__/";
            if (item.rfind(openssl_static_marker, 0) == 0) {
                const std::string filename = item.substr(openssl_static_marker.size());
                // The marker is deliberately a two-file allowlist. Resolve it
                // only beside an installed compiler and reject symlinked or
                // missing payloads instead of falling back to the build host.
                if (filename != "libssl.a" && filename != "libcrypto.a") {
                    args.push_back("/__eshkol_invalid_openssl_static__/" + filename);
                    continue;
                }
                const auto executable_dir = executable_directory();
                const auto dependency_dir = executable_dir.empty()
                    ? std::filesystem::path{}
                    : executable_dir.parent_path() / "lib" / "eshkol" / "runtime-deps";
                const auto packaged = dependency_dir / filename;
                std::error_code ec;
                const auto directory_status = std::filesystem::symlink_status(dependency_dir, ec);
                const bool safe_directory = !ec &&
                    std::filesystem::is_directory(directory_status) &&
                    !std::filesystem::is_symlink(directory_status);
                ec.clear();
                const auto file_status = std::filesystem::symlink_status(packaged, ec);
                if (safe_directory && !ec && std::filesystem::is_regular_file(file_status)) {
                    args.push_back(std::filesystem::absolute(packaged).string());
                } else {
                    // A deliberately nonexistent path makes the linker fail
                    // closed if the required staged payload is absent or unsafe.
                    args.push_back(std::filesystem::absolute(
                        dependency_dir / ("." + filename + ".missing")).string());
                }
                continue;
            }
#endif
            static constexpr std::string_view cuda_marker =
                "__ESHKOL_CUDA_LIB__/";
            if (item.rfind(cuda_marker, 0) == 0) {
                cuda_libraries.emplace_back(item.substr(cuda_marker.size()));
                continue;
            }
            args.push_back(cxx_driver_link_arg(std::move(item)));
        }
    }

    auto cuda_args = cuda_runtime_link_args(cuda_libraries);
    args.insert(args.end(), cuda_args.begin(), cuda_args.end());

    return args;
}

std::vector<std::string> macos_packaged_llvm_link_args(
    const std::filesystem::path& dependency_dir) {
    std::error_code ec;
    const auto dir_status = std::filesystem::symlink_status(dependency_dir, ec);
    const auto llvm_alias = dependency_dir / "libLLVM-21.dylib";
    ec.clear();
    const auto file_status = std::filesystem::symlink_status(llvm_alias, ec);
    if (!ec && std::filesystem::is_directory(dir_status) &&
        !std::filesystem::is_symlink(dir_status) &&
        std::filesystem::is_regular_file(file_status) &&
        !std::filesystem::is_symlink(file_status)) {
        const auto package_path = std::filesystem::absolute(dependency_dir).string();
        // Persistent `-r` outputs live outside the package. Their runpath is
        // resolved from the relocated installed compiler.
        return {"-L" + package_path, "-Wl,-rpath," + package_path};
    }
    // An absent package closure must not silently fall through to a host LLVM
    // found in the consumer's ordinary linker search path.
    return {"/__eshkol_package_runtime_missing__/libLLVM-21.dylib"};
}

std::vector<std::string> host_llvm_link_args() {
    std::vector<std::string> args;
    std::stringstream stream(ESHKOL_HOST_LLVM_LINK_ARGS);
    std::string item;
    while (std::getline(stream, item, ';')) {
        if (item.empty()) {
            continue;
        }
#ifdef __APPLE__
        if (item == "__ESHKOL_MACOS_LLVM_LINK__") {
            const auto executable_dir = executable_directory();
            const auto dependency_dir = executable_dir.empty()
                ? std::filesystem::path{}
                : executable_dir.parent_path() / "lib" / "eshkol" / "runtime-deps";
            auto packaged_args = macos_packaged_llvm_link_args(dependency_dir);
            args.insert(args.end(), packaged_args.begin(), packaged_args.end());
            continue;
        }
#endif
        args.push_back(cxx_driver_link_arg(std::move(item)));
    }
    return args;
}

/** @brief (macOS) Locate the active Xcode/Command Line Tools SDK's `usr/lib`
 *  directory by shelling out to `xcrun --show-sdk-path`.
 *
 * The result is computed once and cached in a function-local static.
 * @return The SDK lib directory path, or an empty string on non-Apple
 *         platforms or if `xcrun` fails / the directory doesn't exist. */
std::string macos_sdk_lib_dir() {
#ifdef __APPLE__
    static const std::string cached = [] {
        // Trusted fixed command, no user input — popen is safe.
        FILE* pipe = popen("xcrun --show-sdk-path 2>/dev/null", "r");
        if (!pipe) {
            return std::string{};
        }
        std::string out;
        char buffer[512];
        while (std::fgets(buffer, sizeof(buffer), pipe)) {
            out += buffer;
        }
        int status = pclose(pipe);
        while (!out.empty() &&
               (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
            out.pop_back();
        }
        if (status != 0 || out.empty()) {
            return std::string{};
        }
        std::filesystem::path lib_dir = std::filesystem::path(out) / "usr" / "lib";
        std::error_code ec;
        if (!std::filesystem::is_directory(lib_dir, ec)) {
            return std::string{};
        }
        return lib_dir.string();
    }();
    return cached;
#else
    return {};
#endif
}

/** @brief Append the platform executable suffix to @p path if it doesn't
 *  already have it.
 *  @return @p path unchanged if empty, if there's no platform suffix, or
 *          if the extension already matches; otherwise @p path with the
 *          suffix appended. */
std::filesystem::path with_executable_suffix(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }

    const auto suffix = executable_suffix();
    if (suffix.empty() || path.extension() == suffix) {
        return path;
    }

    auto normalized = path;
    normalized += suffix;
    return normalized;
}

/** @brief Quote @p argument for safe inclusion in a shell command line.
 *
 * On Windows, wraps in double quotes and escapes embedded backslashes/
 * quotes. On POSIX, leaves the argument bare if it contains no characters
 * special to the shell, otherwise wraps it in single quotes (escaping any
 * embedded single quote as `'\''`). */
std::string shell_quote(std::string_view argument) {
#ifdef _WIN32
    std::string escaped = "\"";
    for (char ch : argument) {
        if (ch == '\\' || ch == '"') {
            escaped.push_back('\\');
        }
        escaped.push_back(ch);
    }
    escaped.push_back('"');
    return escaped;
#else
    if (argument.find_first_of(" '\"\\$`") == std::string_view::npos) {
        return std::string(argument);
    }

    std::string escaped = "'";
    for (char ch : argument) {
        if (ch == '\'') {
            escaped += "'\\''";
        } else {
            escaped.push_back(ch);
        }
    }
    escaped.push_back('\'');
    return escaped;
#endif
}

/** @brief Run an external process to completion and return its exit code.
 *
 * On Windows, launches @p arguments.front() via CreateProcessW with a
 * quoted command line built from the remaining arguments, waits for it
 * to exit, and returns its exit code (or the Win32 error code on launch
 * failure). On POSIX, shell-quotes and joins @p arguments and runs them
 * through std::system().
 * @param arguments Argument vector; arguments[0] is the program to run.
 * @return -1 if @p arguments is empty; otherwise the subprocess's exit
 *         status (platform-specific encoding). */
int run_command(const std::vector<std::string>& arguments) {
    /* Running an external program is a capability sink: under a policy that
     * does not grant `subprocess` nothing is launched and the caller sees the
     * same -1 it gets for an empty argument vector. */
    if (!eshkol_capability_require("subprocess")) return -1;
    if (arguments.empty()) {
        return -1;
    }

#ifdef _WIN32
    const auto application = widen_utf8(arguments.front());
    if (application.empty()) {
        return ERROR_INVALID_PARAMETER;
    }

    auto command_line = build_windows_command_line(arguments);
    if (command_line.empty()) {
        return ERROR_INVALID_PARAMETER;
    }

    std::vector<wchar_t> mutable_command_line(command_line.begin(), command_line.end());
    mutable_command_line.push_back(L'\0');

    STARTUPINFOW startup_info{};
    startup_info.cb = sizeof(startup_info);

    PROCESS_INFORMATION process_info{};
    if (!CreateProcessW(application.c_str(),
                        mutable_command_line.data(),
                        nullptr,
                        nullptr,
                        FALSE,
                        0,
                        nullptr,
                        nullptr,
                        &startup_info,
                        &process_info)) {
        return static_cast<int>(GetLastError());
    }

    WaitForSingleObject(process_info.hProcess, INFINITE);

    DWORD exit_code = 0;
    if (!GetExitCodeProcess(process_info.hProcess, &exit_code)) {
        exit_code = GetLastError();
    }

    CloseHandle(process_info.hThread);
    CloseHandle(process_info.hProcess);
    return static_cast<int>(exit_code);
#else
    std::string command;
    for (const auto& argument : arguments) {
        if (!command.empty()) {
            command.push_back(' ');
        }
        command += shell_quote(argument);
    }
    return std::system(command.c_str());
#endif
}

/** @brief Resolve the actual on-disk path of a build output that may or
 *  may not carry the platform executable suffix.
 *
 * Tries @p base_path with the executable suffix appended first (via
 * with_executable_suffix()), falling back to @p base_path as-is; each
 * candidate is canonicalized only if it exists.
 * @param base_path Requested output path, without or with the suffix.
 * @return Canonical resolved path if either candidate exists on disk;
 *         otherwise the suffixed (or original, if empty) candidate path
 *         unresolved. Empty if @p base_path is empty. */
std::filesystem::path resolve_executable_output(const std::filesystem::path& base_path) {
    if (base_path.empty()) {
        return {};
    }

    auto preferred = with_executable_suffix(base_path);
    auto resolved = canonical_if_exists(preferred);
    if (!resolved.empty()) {
        return resolved;
    }

    resolved = canonical_if_exists(base_path);
    if (!resolved.empty()) {
        return resolved;
    }

    return preferred.empty() ? base_path : preferred;
}

} // namespace eshkol::platform

static int copy_module_path(const std::string& path, char* output, size_t size) {
    if (!output || path.empty() || path.size() >= size) return 0;
    std::memcpy(output, path.c_str(), path.size() + 1);
    return 1;
}

extern "C" int eshkol_canonical_source_file_c(const char* path, char* output, size_t size) {
    return path && copy_module_path(eshkol::platform::module_file_if_regular(path), output, size);
}

extern "C" const char* eshkol_stdlib_module_path(const char* name) {
    const auto* module = name ? eshkol::platform::stdlib_module(name) : nullptr;
    return module ? module->path : nullptr;
}

extern "C" int eshkol_module_is_precompiled(const char* name) {
    const auto* module = name ? eshkol::platform::stdlib_module(name) : nullptr;
    return module && module->precompiled;
}

/* C entry point for the bytecode VM's C unity build. Keep the policy in the
 * canonical C++ resolver above; this adapter only converts its std::string
 * result into a caller-owned buffer. */
/**
 * @brief Whether @p host_path names a source file inside the Eshkol module
 *        tree — the directory that carries stdlib.esk.
 *
 * The capability policy treats a foreign declaration differently depending on
 * who wrote it: a module shipped with the language declares the runtime entry
 * points it is built on and carries its own gates, while a program's own
 * `(extern …)` is the program reaching outside the language and needs the `ffi`
 * capability. This is the question that separates the two.
 *
 * Compares canonical paths, so a symlinked or relative spelling of the same
 * file answers the same. An unknown or unreadable path answers 0 — a file the
 * runtime cannot place is treated as the program's own.
 *
 * @param host_path Absolute or relative path to a source file; NULL answers 0.
 * @return 1 when the file lies inside the module tree, 0 otherwise.
 */
extern "C" int eshkol_path_is_stdlib_module(const char* host_path) {
    if (!host_path || !*host_path) return 0;

    std::error_code ec;
    std::filesystem::path canonical_file =
        std::filesystem::weakly_canonical(std::filesystem::path(host_path), ec);
    if (ec) { canonical_file = std::filesystem::path(host_path); ec.clear(); }

    auto matches_stdlib_root = [&](const std::filesystem::path& root) -> bool {
        if (root.empty()) return false;
        std::error_code root_ec;
        if (!std::filesystem::exists(root / "stdlib.esk", root_ec) || root_ec) return false;
        std::filesystem::path canonical_root = std::filesystem::weakly_canonical(root, root_ec);
        if (root_ec) { canonical_root = root; root_ec.clear(); }
        auto root_it = canonical_root.begin();
        auto file_it = canonical_file.begin();
        for (; root_it != canonical_root.end(); ++root_it, ++file_it) {
            if (file_it == canonical_file.end()) return false;
            if (*root_it != *file_it) return false;
        }
        return true;
    };

    /* Only a root that actually carries the standard library confers the
     * exemption. Check module_source_root() first, then the same trusted
     * installed/build-tree stdlib roots that resolve_module_source_path()
     * uses so out-of-tree invocations (e.g. from a build or temp directory)
     * never misclassify the compiler's own stdlib modules. */
    if (matches_stdlib_root(eshkol::platform::module_source_root().path)) return 1;
#ifndef __EMSCRIPTEN__
    const auto bin = eshkol::platform::executable_real_directory();
    if (!bin.empty()) {
        if (matches_stdlib_root(bin / "lib")) return 1;
        if (matches_stdlib_root(bin / ".." / "share" / "eshkol" / "lib")) return 1;
        if (matches_stdlib_root(bin / ".." / "lib")) return 1;
        std::error_code eq_ec;
        if (std::filesystem::equivalent(bin, ESHKOL_MODULE_BUILD_DIR, eq_ec) ||
            std::filesystem::equivalent(bin.parent_path(), ESHKOL_MODULE_BUILD_DIR, eq_ec)) {
            if (matches_stdlib_root(ESHKOL_MODULE_SOURCE_DIR)) return 1;
        }
    }
#endif
    return 0;
}

extern "C" int eshkol_visit_module_candidates(const char* name,
                                               int (*visit)(const char*, void*),
                                               void* context) {
    if (!eshkol_module_name_allowed(name) || !visit) return 0;
    const auto candidates = eshkol::platform::module_path_candidates(name);
    for (const auto& path : candidates) {
        if (visit(path.c_str(), context)) return 1;
    }
    for (const auto& path : eshkol::platform::module_entry_points(candidates)) {
        if (visit(path.c_str(), context)) return 1;
    }
    return 0;
}

extern "C" int eshkol_resolve_module_source_path_c(const char* module_name,
                                                    const char* base_dir,
                                                    const char* lib_dir,
                                                    char* output,
                                                    size_t output_size) {
    if (!module_name || !output || output_size == 0) return 0;
    const std::string resolved = eshkol::platform::resolve_module_source_path(
        module_name, base_dir ? base_dir : ".", lib_dir ? lib_dir : "");
    return copy_module_path(resolved, output, output_size);
}
