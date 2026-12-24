/*
 * platform_runtime_exec.cpp — Subprocess execution, shell quoting, and
 * executable path helpers split from platform_runtime.cpp for modularity.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include "eshkol/platform_runtime.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

extern "C" int eshkol_capability_require(const char* capability);

namespace eshkol::platform {
namespace {

#ifdef _WIN32
std::wstring widen_utf8(std::string_view value) {
    if (value.empty()) {
        return {};
    }
    const auto* bytes = value.data();
    const int size = static_cast<int>(value.size());
    int required = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, size, nullptr, 0);
    if (required <= 0) {
        required = MultiByteToWideChar(CP_ACP, 0, bytes, size, nullptr, 0);
        if (required <= 0) return {};
        std::wstring wide(required, L'\0');
        if (MultiByteToWideChar(CP_ACP, 0, bytes, size, wide.data(), required) <= 0) return {};
        return wide;
    }
    std::wstring wide(required, L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, size, wide.data(), required) <= 0) {
        return {};
    }
    return wide;
}

std::wstring quote_windows_argument(std::string_view argument) {
    const auto wide = widen_utf8(argument);
    if (wide.empty()) return L"\"\"";
    if (wide.find_first_of(L" \t\n\v\"") == std::wstring::npos) return wide;
    std::wstring quoted;
    quoted.reserve(wide.size() + 2);
    quoted.push_back(L'"');
    std::size_t backslash_count = 0;
    for (wchar_t ch : wide) {
        if (ch == L'\\') { ++backslash_count; continue; }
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

std::wstring build_windows_command_line(const std::vector<std::string>& arguments) {
    std::wstring command_line;
    bool first = true;
    for (const auto& argument : arguments) {
        if (!first) command_line.push_back(L' ');
        first = false;
        command_line += quote_windows_argument(argument);
    }
    return command_line;
}
#endif

std::filesystem::path canonical_if_exists(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return {};
    }
    auto resolved = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.lexically_normal() : resolved;
}

} // namespace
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
