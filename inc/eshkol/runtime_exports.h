/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Stable C ABI exported by the runtime for generated programs and the REPL JIT.
 * These wrappers hide platform-specific libc differences from LLVM codegen.
 */

#ifndef ESHKOL_RUNTIME_EXPORTS_H
#define ESHKOL_RUNTIME_EXPORTS_H

#include <cstdint>
#include <cstdio>

namespace eshkol::runtime {

/**
 * @brief Linker/JIT symbol names for the extern "C" runtime wrappers
 *        declared below.
 *
 * LLVM codegen uses these string constants (rather than hardcoding the
 * name at each call site) when emitting external function declarations or
 * looking up functions already inserted into a Module, so the C++ symbol
 * name and the name generated code links against stay in sync from a
 * single source of truth.
 */
inline constexpr const char* stdout_stream_symbol = "eshkol_stdout_stream";
inline constexpr const char* stdin_stream_symbol = "eshkol_stdin_stream";
inline constexpr const char* stderr_stream_symbol = "eshkol_stderr_stream";
inline constexpr const char* jmp_buf_size_symbol = "eshkol_jmp_buf_size";
inline constexpr const char* drand48_symbol = "eshkol_drand48";
inline constexpr const char* srand48_symbol = "eshkol_srand48";
inline constexpr const char* lrand48_symbol = "eshkol_lrand48";
inline constexpr const char* getenv_symbol = "eshkol_getenv";
inline constexpr const char* setenv_symbol = "eshkol_setenv";
inline constexpr const char* unsetenv_symbol = "eshkol_unsetenv";
inline constexpr const char* usleep_symbol = "eshkol_usleep";
inline constexpr const char* shell_command_symbol = "eshkol_shell_command";
inline constexpr const char* fopen_symbol = "eshkol_fopen";
inline constexpr const char* fputs_symbol = "eshkol_fputs";
inline constexpr const char* access_symbol = "eshkol_access";
inline constexpr const char* remove_symbol = "eshkol_remove";
inline constexpr const char* rename_symbol = "eshkol_rename";
inline constexpr const char* mkdir_symbol = "eshkol_mkdir";
inline constexpr const char* rmdir_symbol = "eshkol_rmdir";
inline constexpr const char* chdir_symbol = "eshkol_chdir";
inline constexpr const char* stat_symbol = "eshkol_stat";
inline constexpr const char* opendir_symbol = "eshkol_opendir";

} // namespace eshkol::runtime

extern "C" {

/**
 * @brief Returns the process's standard output stream.
 * @return The libc `stdout` FILE*. Never NULL; not owned by the caller.
 */
FILE* eshkol_stdout_stream();

/**
 * @brief Returns the process's standard input stream.
 * @return The libc `stdin` FILE*. Never NULL; not owned by the caller.
 */
FILE* eshkol_stdin_stream();

/**
 * @brief Returns the process's standard error stream.
 * @return The libc `stderr` FILE*. Never NULL; not owned by the caller.
 */
FILE* eshkol_stderr_stream();

/**
 * @brief Returns the platform's `sizeof(jmp_buf)` so generated code can
 *        allocate correctly sized buffers for setjmp/longjmp without
 *        embedding a platform-specific constant.
 * @return Size of `jmp_buf` in bytes on the current platform.
 */
std::uint64_t eshkol_jmp_buf_size();

/**
 * @brief Portable drand48()-equivalent pseudo-random number generator.
 *
 * Implements the same 48-bit linear congruential algorithm as POSIX
 * drand48(), providing consistent behavior on platforms (e.g. Windows)
 * that lack a native implementation.
 *
 * @return A pseudo-random double uniformly distributed in [0.0, 1.0).
 * @note Thread-safe; the generator state is protected by an internal
 *       mutex shared with eshkol_srand48().
 */
double eshkol_drand48();

/**
 * @brief Seeds the generator used by eshkol_drand48().
 * @param seed Seed value; combined with drand48's fixed low-order bits
 *        (0x330E) as in the POSIX algorithm.
 * @note Thread-safe.
 */
void eshkol_srand48(std::int64_t seed);

/** @brief Returns the next non-negative top-31-bit draw from the shared
 * drand48-compatible state. */
long eshkol_lrand48();

/**
 * @brief Reads an environment variable, gated by the "env-read" capability.
 *
 * @param name Name of the environment variable to look up. NULL or empty
 *        returns NULL without consulting the environment.
 * @return The variable's value on success, or NULL if name is NULL/empty,
 *         the "env-read" capability is not granted, or the variable is
 *         unset. The returned pointer is owned by the C library (as with
 *         plain getenv()); do not free it, and it may be invalidated by a
 *         subsequent setenv/putenv.
 */
char* eshkol_getenv(const char* name);

/**
 * @brief Sets an environment variable, gated by the "env-write" capability.
 *
 * @param name Variable name; NULL or empty is an error.
 * @param value New value; NULL is an error.
 * @param overwrite If 0 and the variable is already set, leaves it
 *        unchanged and returns success (0); if non-zero, always sets it.
 * @return 0 on success; -1 on error (invalid arguments, capability denied,
 *         or the underlying platform call failing), with errno set
 *         accordingly (EINVAL for invalid arguments).
 */
int eshkol_setenv(const char* name, const char* value, int overwrite);

/**
 * @brief Removes an environment variable, gated by the "env-write"
 *        capability.
 * @param name Variable name; NULL or empty is an error.
 * @return 0 on success; -1 on error (invalid argument or capability
 *         denied), with errno set to EINVAL for invalid arguments.
 */
int eshkol_unsetenv(const char* name);

/**
 * @brief Suspends the calling thread for at least the given duration.
 * @param usec Sleep duration in microseconds.
 * @return Always 0.
 */
int eshkol_usleep(std::uint32_t usec);

/**
 * @brief Opens a file, gated by the "file-read"/"file-write" capabilities
 *        implied by `mode`.
 *
 * On Windows, `/tmp`-rooted and `/<drive-letter>/...` style paths are
 * remapped to their native equivalents before opening.
 *
 * @param path Path to open; NULL is an error.
 * @param mode fopen()-style mode string (e.g. "r", "w", "a", with a
 *        trailing '+' requiring both read and write capability); NULL is
 *        an error.
 * @return An open FILE* owned by the caller (must be closed with fclose),
 *         or NULL if path/mode is NULL, the required capability was
 *         denied, or the underlying fopen() failed. errno is set to
 *         EINVAL for invalid arguments or otherwise left as set by fopen().
 */
FILE* eshkol_fopen(const char* path, const char* mode);

/**
 * @brief Writes a NUL-terminated string to a stream.
 * @param str String to write; NULL is an error.
 * @param stream Destination stream; NULL is an error.
 * @return A non-negative value on success, or EOF on error (including
 *         NULL arguments, which also set errno to EINVAL).
 */
int eshkol_fputs(const char* str, FILE* stream);

/**
 * @brief Checks file accessibility, gated by the "file-read"/"file-write"
 *        capabilities implied by `mode`.
 * @param path Path to check; NULL is an error.
 * @param mode POSIX access() mode bitmask (e.g. R_OK=4, W_OK=2, F_OK=0).
 * @return 0 if the requested access is permitted; -1 on error (invalid
 *         argument, capability denied, or the underlying access()/_access()
 *         call failing).
 */
int eshkol_access(const char* path, int mode);

/**
 * @brief Deletes a file, gated by the "file-write" capability.
 * @param path Path to remove; NULL is an error.
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying remove() call failing).
 */
int eshkol_remove(const char* path);

/**
 * @brief Renames/moves a file, gated by the "file-write" capability.
 * @param old_path Existing path; NULL is an error.
 * @param new_path Destination path; NULL is an error.
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying rename() call failing).
 */
int eshkol_rename(const char* old_path, const char* new_path);

/**
 * @brief Creates a directory, gated by the "file-write" capability.
 * @param path Directory path to create; NULL is an error.
 * @param mode POSIX permission bits for the new directory (ignored on
 *        Windows).
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying mkdir()/_mkdir() call failing).
 */
int eshkol_mkdir(const char* path, int mode);

/**
 * @brief Removes an empty directory, gated by the "file-write" capability.
 * @param path Directory path to remove; NULL is an error.
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying rmdir()/_rmdir() call failing).
 */
int eshkol_rmdir(const char* path);

/**
 * @brief Changes the process's current working directory, gated by the
 *        "file-read" capability.
 * @param path New working directory; NULL is an error.
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying chdir()/_chdir() call failing).
 */
int eshkol_chdir(const char* path);

/**
 * @brief Retrieves file status information, gated by the "file-read"
 *        capability.
 * @param path Path to stat; NULL is an error.
 * @param buf Output buffer, treated as a native `struct stat*`; NULL is
 *        an error. Caller-owned.
 * @return 0 on success; -1 on error (invalid argument, capability denied,
 *         or the underlying stat() call failing).
 */
int eshkol_stat(const char* path, void* buf);

/**
 * @brief Opens a directory stream for iteration, gated by the "file-read"
 *        capability.
 * @param path Directory path to open; NULL is an error.
 * @return An opaque directory handle (a `DIR*` on POSIX platforms, or an
 *         internal handle on Windows) owned by the caller and released via
 *         the platform's closedir()-equivalent, or NULL on error (invalid
 *         argument, capability denied, or the path could not be opened).
 */
void* eshkol_opendir(const char* path);

/**
 * @brief Deactivates the capability policy, so
 *        eshkol_capability_runtime_allows() permits everything again.
 *
 * Refused while a policy is active: a policy that the code it governs can
 * remove is not a policy. With no policy installed this is a no-op that
 * succeeds.
 *
 * @return 1 when there is no policy left, 0 when an active policy refused.
 * @note Thread-safe.
 */
int eshkol_capability_runtime_clear();

/**
 * @brief Drops any active policy, for the host that owns the process.
 *
 * The reset an embedder needs after running a guest computation under a
 * policy, and that a test harness needs between cases. No Eshkol program can
 * reach it: naming it in an `(extern ...)` declaration is refused at compile
 * time along with the policy's other entry points.
 * @note Thread-safe.
 */
void eshkol_capability_runtime_host_reset();

/**
 * @brief Installs a policy from a whole set of names, in one call.
 *
 * The way a program installs a policy, and a single call on purpose: a policy
 * is never active with its set still being assembled, so there is no window in
 * which a stray grant could widen it. When a policy is already active the new
 * set is intersected with it, so an install only ever takes away. The whole
 * operation happens under one lock.
 *
 * @param names Granted capability names separated by spaces, e.g.
 *        "file-read network". NULL or empty grants nothing.
 * @return 1 once the policy is in force.
 * @note Thread-safe.
 */
int eshkol_capability_runtime_install(const char* names);

/**
 * @brief Opens a staged install, for a host embedding Eshkol.
 *
 * For an embedder that builds its allow-list as it goes: begin, then one
 * eshkol_capability_runtime_allow() per name, then
 * eshkol_capability_runtime_end_install(). A program's own code never reaches
 * it — it installs through eshkol_capability_runtime_install(), and the staged
 * entry points are refused in an `(extern ...)` declaration and absent from
 * the bytecode VM's table.
 *
 * While the install is open the policy is active with nothing granted, so a
 * concurrent check fails closed. On an already-active policy the current set
 * becomes the ceiling the staged names are intersected with.
 * @note Thread-safe.
 */
void eshkol_capability_runtime_begin_install();

/**
 * @brief Closes a staged install, settling the set.
 *
 * Afterwards eshkol_capability_runtime_allow() grants nothing; the only way to
 * change the policy is another install, which can only narrow.
 * @note Thread-safe.
 */
void eshkol_capability_runtime_end_install();

/**
 * @brief Grants a capability in the staged install that is currently open.
 *
 * Refused unless a staged install is open (see
 * eshkol_capability_runtime_begin_install()).
 *
 * @param capability Capability name to grant (e.g. "file-read",
 *        "file-write", "env-read", "env-write"). NULL or empty is refused,
 *        and so is a name the policy being narrowed did not itself grant.
 * @return 1 when the capability was granted; 0 when the grant was refused,
 *         which is what happens whenever no staged install is open — a
 *         settled policy cannot be widened by a stray call.
 * @note Thread-safe.
 */
int eshkol_capability_runtime_allow(const char* capability);

/**
 * @brief Reports whether capability enforcement is currently active.
 * @return 1 if a capability policy has been installed via
 *         eshkol_capability_runtime_begin_install() and not since cleared;
 *         0 otherwise (in which case all capabilities are implicitly
 *         allowed).
 */
int eshkol_capability_runtime_is_active();

/**
 * @brief Checks whether a capability is currently permitted.
 * @param capability Capability name to check. NULL or empty is always
 *        denied.
 * @return 1 if the capability is allowed (either because no policy is
 *         active, or because it is present in the active allow-list); 0
 *         otherwise.
 */
int eshkol_capability_runtime_allows(const char* capability);

/**
 * @brief Checks whether an fopen()-style mode string's implied
 *        read/write requirements are currently permitted.
 *
 * A mode requires read for a leading 'r', write for a leading 'w' or 'a',
 * and both when '+' appears anywhere in the mode string.
 *
 * @param mode fopen()-style mode string (e.g. "r", "w+", "a"). NULL or
 *        empty is treated as requiring "file-read".
 * @return 1 if all capabilities implied by mode are currently allowed; 0
 *         otherwise.
 */
int eshkol_capability_runtime_allows_file_mode(const char* mode);

/**
 * @brief Records that a capability was denied, for diagnostics.
 *
 * Sets errno to EACCES and prints a one-time "capability denied: <name>"
 * message to stderr the first time a given capability name is denied
 * (subsequent denials of the same name are silent).
 *
 * @param capability Capability name that was denied; NULL or empty is
 *        reported as "unknown".
 * @note Thread-safe.
 */
void eshkol_capability_runtime_deny(const char* capability);

/**
 * @brief The guard every capability-sensitive builtin runs before acting.
 *
 * Combines the two halves of the policy — the allow query and the one-time
 * denial record — into the single decision a builtin needs, so a call site
 * cannot check without reporting or report without checking. Builtins that
 * live outside system_builtins.c (the ESKM checkpoint readers/writers in
 * both engines, for one) call this rather than re-deriving the pair.
 *
 * @param capability Capability name, e.g. "file-read" or "file-write". NULL
 *        is treated as requiring nothing and permitted.
 * @return 1 when the capability is granted; 0 after recording the denial.
 */
int eshkol_capability_require(const char* capability);

/**
 * @brief Name the first capability an fopen()-style mode string needs and is
 *        not granted.
 *
 * Same mode reading as eshkol_capability_runtime_allows_file_mode(), but
 * reports *which* capability is missing so a caller can name it in an error.
 *
 * @param mode fopen()-style mode string. NULL or empty is treated as
 *        requiring "file-read".
 * @return "file-read" or "file-write" naming the first missing capability, or
 *         NULL when the mode is fully permitted.
 */
const char* eshkol_capability_runtime_file_mode_missing(const char* mode);

/**
 * @brief The gate at a capability sink: permit the operation, or raise a
 *        catchable Eshkol error naming the capability.
 *
 * This is the enforcing counterpart to eshkol_capability_require(), for sinks
 * whose only correct answer to a denial is a raise rather than a sentinel
 * return value — process creation, shell execution, socket creation and
 * dynamic library loading all fall in that class, since every return value
 * they could produce is also a legitimate one.
 *
 * With no policy installed this returns immediately and the program behaves
 * exactly as it did before capabilities existed. Under an active policy that
 * does not grant @p capability it raises ESHKOL_EXCEPTION_ERROR with the
 * message "capability denied: <capability> (<operation>)", which `guard`
 * catches like any other error; an unhandled raise ends the program the same
 * way an unhandled `(error ...)` does, rather than continuing into the sink.
 *
 * @param capability Capability name the sink requires, e.g. "subprocess".
 *        NULL requires nothing and returns.
 * @param operation  The operation to name in the message, e.g.
 *        "process-spawn". NULL is reported as the capability name alone.
 */
void eshkol_capability_enforce(const char* capability, const char* operation);

/**
 * @brief Run @p command through the host command interpreter, under the
 *        "shell" capability.
 *
 * The runtime entry point `(system cmd)` lowers to on every backend, so the
 * capability gate sits here once rather than in each code generator. With no
 * policy installed it is libc system(); under a policy that does not grant
 * "shell" it raises a catchable capability-denied error and the command never
 * runs.
 *
 * @param command Command line for the host interpreter. NULL reports a -1
 *        exit status without consulting the policy, since nothing runs.
 * @return The host interpreter's exit status, as libc system() reports it.
 */
int eshkol_shell_command(const char* command);

}

#endif // ESHKOL_RUNTIME_EXPORTS_H
