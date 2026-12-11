/*
 * agent_subprocess.c — Native subprocess management with pipe I/O
 *
 * Replaces the qLLM dependency for subprocess.esk.
 * Provides fork/exec with stdin/stdout/stderr pipes on POSIX,
 * CreateProcess with pipe handles on Windows.
 *
 * The API matches the qllm_process_* signatures expected by subprocess.esk.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <stdint.h>
#include <signal.h>

#include "eshkol/core/event_loop.h"
#include "eshkol/core/handle.h"
#include "eshkol/core/resource_lease.h"
#include "eshkol/core/subprocess_stream.h"

#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <time.h>       /* nanosleep */
#include <sys/time.h>   /* setitimer / itimerval */
#include <sys/resource.h> /* setrlimit — audit H7 */
#include <pthread.h>    /* Linux fallback drain threads */
#include <spawn.h>      /* posix_spawn — vfork-lite on Darwin/Linux */
#if defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/event.h>  /* kqueue / EVFILT_PROC NOTE_EXIT — zero-thread waiter */
#endif
#if defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#if defined(__has_include)
#if __has_include(<linux/landlock.h>)
#include <linux/landlock.h>
#define ESHKOL_HAS_LINUX_LANDLOCK 1
#endif
#endif
#endif
#else
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <wchar.h>
#endif

#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
__attribute__((weak)) int eshkol_capability_runtime_is_active(void) { return 0; }
#ifdef __APPLE__
extern int eshkol_capability_runtime_allows(const char*) __attribute__((weak_import));
extern void eshkol_capability_enforce(const char* capability, const char* operation) __attribute__((weak_import));
#else
extern int eshkol_capability_runtime_allows(const char*) __attribute__((weak));
extern void eshkol_capability_enforce(const char* capability, const char* operation) __attribute__((weak));
#endif

static int subprocess_enforce_capability(const char* capability, const char* operation) {
    if (eshkol_capability_enforce) {
        eshkol_capability_enforce(capability, operation);
        return 1;
    }
    /* Standalone native links without runtime_errors_hosted.cpp fail closed
     * unless the linked capability checker explicitly permits the capability. */
    if (!eshkol_capability_runtime_allows || !eshkol_capability_runtime_allows(capability)) {
        errno = EACCES;
        return 0;
    }
    return 1;
}
#else
extern void eshkol_capability_enforce(const char* capability, const char* operation);
static int subprocess_enforce_capability(const char* capability, const char* operation) {
    eshkol_capability_enforce(capability, operation);
    return 1;
}
#endif

/* ── Subprocess handle ──
 * stdout_buf / stderr_buf accumulate what qllm_process_wait's poll loop
 * reads from the child's stdout/stderr pipes while the child is still
 * running. Without this, a chatty child (lean, cmake, any tool that
 * prints > ~64 KB) fills its pipe, blocks on write, never exits, and
 * our WNOHANG-based wait times out with exit 124 even though the child
 * would have finished in milliseconds given somewhere to put its
 * output. See Noesis v5 audit BUG A (2026-04-19). */
typedef struct {
    uint64_t magic;
    int closed;
    int spawn_slot_reserved;
    int64_t pid;
#ifndef _WIN32
    int stdin_fd;   /* parent writes to child's stdin */
    int stdout_fd;  /* parent reads from child's stdout */
    int stderr_fd;  /* parent reads from child's stderr */
#else
    HANDLE hProcess;
    HANDLE hJob;
    HANDLE stdin_write;
    HANDLE stdout_read;
    HANDLE stderr_read;
    int stdin_fd;
    int stdout_fd;
    int stderr_fd;
#endif
    int exited;
    int exit_code;
    /* Drained-while-waiting buffers. Grown on demand; NUL terminated. */
    char* stdout_buf;
    size_t stdout_len;
    size_t stdout_cap;
    char* stderr_buf;
    size_t stderr_len;
    size_t stderr_cap;
    int stdout_eof;
    int stderr_eof;
    size_t last_stdout_read_len;
    size_t last_stderr_read_len;
} eshkol_subprocess_t;

#define ESHKOL_PROCESS_HANDLE_MAGIC UINT64_C(0x4553484b4f4c5052)

#ifndef _WIN32
static pthread_mutex_t g_spawn_limit_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t g_active_spawn_count = 0;
#else
static volatile LONG g_active_spawn_count = 0;
#endif

static size_t eshkol_spawn_limit(void) {
    const char* value = getenv("ESHKOL_SUBPROC_MAX_CONCURRENT");
    if (!value || !*value) return 64;
    char* end = NULL;
    unsigned long parsed = strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0) return 64;
    if (parsed > 4096) return 4096;
    return (size_t)parsed;
}

static int eshkol_spawn_slot_acquire(void) {
#ifndef _WIN32
    const size_t limit = eshkol_spawn_limit();
    int acquired = 0;
    pthread_mutex_lock(&g_spawn_limit_mu);
    if (g_active_spawn_count < limit) {
        g_active_spawn_count++;
        acquired = 1;
    }
    pthread_mutex_unlock(&g_spawn_limit_mu);
    if (!acquired) {
        fprintf(stderr,
                "process-spawn: concurrent process limit (%zu) reached; "
                "destroy a process handle or raise ESHKOL_SUBPROC_MAX_CONCURRENT\n",
                limit);
    }
    return acquired;
#else
    const LONG limit = (LONG)eshkol_spawn_limit();
    for (;;) {
        LONG current = g_active_spawn_count;
        if (current >= limit) {
            fprintf(stderr,
                    "process-spawn: concurrent process limit (%ld) reached; "
                    "destroy a process handle or raise ESHKOL_SUBPROC_MAX_CONCURRENT\n",
                    (long)limit);
            return 0;
        }
        if (InterlockedCompareExchange(&g_active_spawn_count, current + 1, current) == current)
            return 1;
    }
#endif
}

static void eshkol_spawn_slot_release(eshkol_subprocess_t* proc) {
    if (!proc || !proc->spawn_slot_reserved) return;
    proc->spawn_slot_reserved = 0;
#ifndef _WIN32
    pthread_mutex_lock(&g_spawn_limit_mu);
    if (g_active_spawn_count > 0) g_active_spawn_count--;
    pthread_mutex_unlock(&g_spawn_limit_mu);
#else
    InterlockedDecrement(&g_active_spawn_count);
#endif
}

static void process_abort_spawn(eshkol_subprocess_t* proc) {
    if (!proc) return;
    eshkol_spawn_slot_release(proc);
    free(proc);
}

static int process_handle_live(eshkol_subprocess_t* proc, const char* operation) {
    if (!proc) {
        fprintf(stderr, "%s: invalid NULL process handle\n", operation);
        return 0;
    }
    if (proc->magic != ESHKOL_PROCESS_HANDLE_MAGIC) {
        fprintf(stderr, "%s: invalid process handle\n", operation);
        return 0;
    }
    if (proc->closed) {
        fprintf(stderr, "%s: process handle is already closed\n", operation);
        return 0;
    }
    return 1;
}

#ifndef _WIN32
/* Forward decl — body below in the Pipe Draining section. */
static void set_pipes_nonblocking(eshkol_subprocess_t* proc);

/* ── Kernel-Enforced Subprocess Sandbox (Darwin Seatbelt / Linux seccomp+Landlock) ── */
typedef struct {
    int active;
    int strict;
    int deny_network;
    int deny_file_write;
    const char* write_dir;
} eshkol_subproc_sandbox_spec_t;

static int sandbox_path_is_clean(const char* path) {
    if (!path || path[0] != '/') return 0;
    for (const char* p = path; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20 || c == 0x7f || c == '"' || c == '\\') return 0;
    }
    return 1;
}

static void eshkol_resolve_subproc_sandbox(eshkol_subproc_sandbox_spec_t* spec) {
    memset(spec, 0, sizeof(*spec));
    const char* mode = getenv("ESHKOL_SUBPROC_OS_SANDBOX");
    if (mode && *mode) {
        if (strcmp(mode, "0") == 0 || strcmp(mode, "off") == 0 || strcmp(mode, "none") == 0) {
            return;
        }
        if (strcmp(mode, "network") == 0 || strcmp(mode, "no-network") == 0) {
            spec->active = 1;
            spec->strict = 1;
            spec->deny_network = 1;
        } else if (strcmp(mode, "readonly") == 0 || strcmp(mode, "no-write") == 0 ||
                   strcmp(mode, "strict") == 0 || strcmp(mode, "1") == 0) {
            spec->active = 1;
            spec->strict = 1;
            spec->deny_network = 1;
            spec->deny_file_write = 1;
        } else {
            /* Fail closed on unrecognized ESHKOL_SUBPROC_OS_SANDBOX values */
            spec->active = 1;
            spec->strict = 1;
            spec->deny_network = 1;
            spec->deny_file_write = 1;
        }
    } else if (eshkol_capability_runtime_is_active && eshkol_capability_runtime_is_active() &&
               eshkol_capability_runtime_allows) {
        if (!eshkol_capability_runtime_allows("network")) spec->deny_network = 1;
        if (!eshkol_capability_runtime_allows("file-write")) spec->deny_file_write = 1;
        if (spec->deny_network || spec->deny_file_write) {
            spec->active = 1;
            spec->strict = 1;
        }
    }
    if (spec->active) {
        const char* wdir = getenv("ESHKOL_SUBPROC_SANDBOX_WRITE_DIR");
        if (sandbox_path_is_clean(wdir)) {
            spec->write_dir = wdir;
        }
    }
}

#if defined(__APPLE__)
static char* eshkol_build_seatbelt_profile(const eshkol_subproc_sandbox_spec_t* spec) {
    if (!spec || !spec->active) return NULL;
    char resolved[4096];
    const char* real_wdir = NULL;
    if (spec->deny_file_write && spec->write_dir &&
        realpath(spec->write_dir, resolved) != NULL && sandbox_path_is_clean(resolved)) {
        real_wdir = resolved;
    }
    size_t cap = 512 + (spec->write_dir ? strlen(spec->write_dir) + 64 : 0) +
                 (real_wdir ? strlen(real_wdir) + 64 : 0);
    char* prof = (char*)malloc(cap);
    if (!prof) return NULL;
    size_t pos = 0;
#define SB_APPEND(...) do { \
        int _n = snprintf(prof + pos, cap - pos, __VA_ARGS__); \
        if (_n < 0 || (size_t)_n >= cap - pos) { free(prof); return NULL; } \
        pos += (size_t)_n; \
    } while (0)
    SB_APPEND("(version 1)(allow default)");
    if (spec->deny_network) {
        SB_APPEND("(deny network*)");
    }
    if (spec->deny_file_write) {
        SB_APPEND(
            "(deny file-write*)"
            "(allow file-write* (literal \"/dev/null\") (literal \"/dev/zero\")"
            " (literal \"/dev/dtracehelper\") (literal \"/dev/tty\"))");
        if (spec->write_dir) {
            SB_APPEND("(allow file-write* (subpath \"%s\"))", spec->write_dir);
        }
        if (real_wdir && (!spec->write_dir || strcmp(real_wdir, spec->write_dir) != 0)) {
            SB_APPEND("(allow file-write* (subpath \"%s\"))", real_wdir);
        }
    }
#undef SB_APPEND
    return prof;
}

static char** eshkol_wrap_argv_with_seatbelt(char* const* orig_argv, const char* profile) {
    if (!orig_argv || !orig_argv[0] || !profile) return NULL;
    size_t count = 0;
    while (orig_argv[count]) count++;
    char** wrapped = (char**)calloc(count + 4, sizeof(char*));
    if (!wrapped) return NULL;
    wrapped[0] = (char*)"/usr/bin/sandbox-exec";
    wrapped[1] = (char*)"-p";
    wrapped[2] = (char*)profile;
    for (size_t i = 0; i < count; ++i) {
        wrapped[i + 3] = orig_argv[i];
    }
    wrapped[count + 3] = NULL;
    return wrapped;
}
#endif /* __APPLE__ */

#if defined(__linux__)
static int eshkol_apply_linux_sandbox(const eshkol_subproc_sandbox_spec_t* spec) {
    if (!spec || !spec->active) return 0;
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        return -1;
    }
    if (spec->deny_network) {
#if defined(__x86_64__) || defined(__aarch64__)
#if defined(__x86_64__)
        const uint32_t expected_arch = AUDIT_ARCH_X86_64;
#else
        const uint32_t expected_arch = AUDIT_ARCH_AARCH64;
#endif
        struct sock_filter filter[] = {
            /* Load architecture — deny non-native ABI (blocks int 0x80 / x32 bypass) */
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (offsetof(struct seccomp_data, arch))),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, expected_arch, 1, 0),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
            /* Load syscall nr */
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (offsetof(struct seccomp_data, nr))),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socket, 0, 6),
            /* Load socket domain (args[0] low 32 bits on little-endian) */
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (offsetof(struct seccomp_data, args[0]))),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_INET, 3, 0),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_INET6, 2, 0),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_PACKET, 1, 0),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_NETLINK, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EACCES & SECCOMP_RET_DATA)),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        };
        struct sock_fprog prog = {
            .len = (unsigned short)(sizeof(filter) / sizeof(filter[0])),
            .filter = filter,
        };
        if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
            if (spec->strict) return -1;
        }
#else
        if (spec->strict) return -1;
#endif
    }
#if defined(ESHKOL_HAS_LINUX_LANDLOCK) && defined(__NR_landlock_create_ruleset)
    if (spec->deny_file_write) {
        long abi = syscall(__NR_landlock_create_ruleset, NULL, 0,
                           LANDLOCK_CREATE_RULESET_VERSION);
        if (abi < 1) {
            if (spec->strict) return -1;
            return 0;
        }
        uint64_t write_access =
            LANDLOCK_ACCESS_FS_WRITE_FILE |
            LANDLOCK_ACCESS_FS_REMOVE_DIR |
            LANDLOCK_ACCESS_FS_REMOVE_FILE |
            LANDLOCK_ACCESS_FS_MAKE_CHAR |
            LANDLOCK_ACCESS_FS_MAKE_DIR |
            LANDLOCK_ACCESS_FS_MAKE_REG |
            LANDLOCK_ACCESS_FS_MAKE_SOCK |
            LANDLOCK_ACCESS_FS_MAKE_FIFO |
            LANDLOCK_ACCESS_FS_MAKE_BLOCK |
            LANDLOCK_ACCESS_FS_MAKE_SYM;
#ifdef LANDLOCK_ACCESS_FS_TRUNCATE
        if (abi >= 3) write_access |= LANDLOCK_ACCESS_FS_TRUNCATE;
#endif
        struct landlock_ruleset_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.handled_access_fs = write_access;
        int ruleset_fd = (int)syscall(__NR_landlock_create_ruleset, &attr, sizeof(attr), 0);
        if (ruleset_fd < 0) {
            if (spec->strict) return -1;
            return 0;
        }
        const char* allow_paths[2] = {"/dev/null", spec->write_dir};
        for (size_t i = 0; i < 2; ++i) {
            if (!allow_paths[i]) continue;
            int pfd = open(allow_paths[i], O_PATH | O_CLOEXEC);
            if (pfd >= 0) {
                struct landlock_path_beneath_attr beneath;
                memset(&beneath, 0, sizeof(beneath));
                beneath.allowed_access = (i == 0) ? LANDLOCK_ACCESS_FS_WRITE_FILE : write_access;
                beneath.parent_fd = pfd;
                (void)syscall(__NR_landlock_add_rule, ruleset_fd,
                              LANDLOCK_RULE_PATH_BENEATH, &beneath, 0);
                close(pfd);
            }
        }
        int rrc = (int)syscall(__NR_landlock_restrict_self, ruleset_fd, 0);
        close(ruleset_fd);
        if (rrc != 0 && spec->strict) return -1;
    }
#else
    if (spec->deny_file_write && spec->strict) return -1;
#endif
    return 0;
}
#endif /* __linux__ */
#endif

/* ═══════════════════════════════════════════════════════════════════
 * Process Spawn
 * ═══════════════════════════════════════════════════════════════════ */

/*
 * Process API boundary:
 *
 *   qllm_process_spawn_shell  always invokes the platform shell
 *                             (/bin/sh -c on POSIX, cmd /c on Windows).
 *   qllm_process_spawn_argv   always execs argv directly with no shell.
 *   qllm_process_spawn        is the legacy shell-compatible command-string
 *                             entrypoint. It may bypass /bin/sh for commands
 *                             where direct execvp is observably equivalent.
 *
 * Callers that interpolate user-controlled values should prefer argv. Callers
 * that need pipes, redirection, globbing, or other shell grammar should use the
 * explicit shell entrypoint and quote interpolated values themselves.
 */
/* Return 1 if `command` is a simple whitespace-separated token list
 * with NO shell metacharacters — i.e. /bin/sh -c "…" would behave
 * identically to execvp-on-tokens. This is the overwhelmingly common
 * case (e.g. `"/usr/bin/lean /tmp/bad.lean"`) and skipping sh startup
 * saves 3-5 ms per call.
 *
 * Metacharacters that force real shell parsing:
 *   |  &  ;  <  >  *  ?  $  `  \  '  "  ~  (  )  {  }  [  ]  !  #
 *
 * Also bail if we see a \n or \r — newlines are rare in command
 * strings and reserved for scripts.
 */
/**
 * @brief Check whether @p cmd is free of shell metacharacters and can be
 *        exec'd directly instead of via `/bin/sh -c`.
 *
 * @param cmd NUL-terminated command string; NULL is treated as unsafe.
 * @return 1 if @p cmd contains only whitespace-separated tokens with no
 *         shell metacharacters or control bytes (see the block comment
 *         above for the exact character set), 0 otherwise.
 */
static int command_is_shell_safe(const char* cmd) {
    if (!cmd) return 0;
    for (const char* p = cmd; *p; p++) {
        unsigned char c = (unsigned char)*p;
        /* Reject every ASCII control code except plain space and
         * horizontal tab (audit M5). The previous list blocked
         * \n / \r but let \v (0x0b), \f (0x0c), \x1b ESC, DEL (0x7f),
         * and other C0/C1 control codes through — some shells
         * re-split on VT/FF, and ESC enables ANSI-code injection into
         * downstream tools. Allow-list is also tighter on upper-8th-bit
         * bytes which are often used in homoglyph attacks. */
        if (c < 0x20 && c != ' ' && c != '\t') return 0;   /* any C0 except space/tab */
        if (c == 0x7f) return 0;                           /* DEL */
        if (c >= 0x80) return 0;                           /* any 8th-bit byte */
        switch (c) {
            case '|': case '&': case ';': case '<': case '>':
            case '*': case '?': case '$': case '`': case '\\':
            case '\'': case '"': case '~': case '(': case ')':
            case '{': case '}': case '[': case ']':
            case '!': case '#':
                return 0;
            default: break;
        }
    }
    return 1;
}

/* Split a metacharacter-free command string on whitespace into an
 * argv array. Returns NULL on OOM or empty input. Caller frees with
 * `free(argv[0]); free(argv);`. */
/**
 * @brief Tokenize a metacharacter-free command string into an argv array.
 *
 * Splits @p cmd on runs of spaces/tabs into a NULL-terminated argv vector
 * suitable for execvp/posix_spawnp. Only safe to call after
 * command_is_shell_safe() has confirmed @p cmd contains no shell
 * metacharacters.
 *
 * @param cmd      Whitespace-separated command string (must be
 *                 shell-metacharacter-free).
 * @param out_argc Optional out-parameter receiving the token count.
 * @return Newly allocated argv array, or NULL on OOM or empty input.
 *         Caller frees with `free(argv[0]); free(argv);`.
 */
static char** split_shell_safe_command(const char* cmd, int* out_argc) {
    if (!cmd) return NULL;
    /* Skip leading whitespace BEFORE strdup so argv[0] is guaranteed to equal
     * the allocation base `buf` — caller frees `argv[0]` plus `argv`. */
    while (*cmd == ' ' || *cmd == '\t') cmd++;
    if (!*cmd) return NULL;
    char* buf = strdup(cmd);
    if (!buf) return NULL;

    /* Count tokens first to size argv exactly. */
    int count = 0;
    for (char* s = buf;;) {
        while (*s == ' ' || *s == '\t') s++;
        if (!*s) break;
        count++;
        while (*s && *s != ' ' && *s != '\t') s++;
    }
    if (count == 0) { free(buf); return NULL; }

    char** argv = (char**)calloc((size_t)count + 1, sizeof(char*));
    if (!argv) { free(buf); return NULL; }

    int i = 0;
    char* s = buf;
    while (*s) {
        while (*s == ' ' || *s == '\t') s++;
        if (!*s) break;
        argv[i++] = s;
        while (*s && *s != ' ' && *s != '\t') s++;
        if (*s) { *s = '\0'; s++; }
    }
    argv[i] = NULL;
    if (out_argc) *out_argc = count;
    return argv;
}

/* flags bit 0: child's stdin should be wired to /dev/null instead of
 * a pipe that the parent can write to. The `run-*-capture` family and
 * every other caller that immediately closes stdin are candidates.
 * Saves one pipe() pair plus two addclose entries in the spawn file
 * actions — ~50-100 μs per call. */
#define ESHKOL_SPAWN_STDIN_NULL 0x1

/* flags bit 1: the child leads a new process group (its pid is the group id). */
#define ESHKOL_SPAWN_NEW_PROCESS_GROUP 0x2

/* flags bit 2: the packed environment is the child's complete environment
 * rather than an overlay on the scrubbed inherited one. Dynamic-linker
 * injection variables are refused in both modes. An empty packed string
 * gives the child an empty environment. */
#define ESHKOL_SPAWN_ENV_EXACT 0x4

/* Apply default resource limits to the child (audit H7).
 *
 * Problem: posix_spawn inherits the parent's (unlimited) rlimits.
 * A Scheme caller can trivially DOS the host via fork bombs, memory
 * exhaustion, or fd exhaustion inside the subprocess. Defaults are
 * deliberately generous so legitimate build tools (cmake, lean, git,
 * rustc) still work — override via ESHKOL_SUBPROC_* env.
 *
 * NOTE — coverage gap: posix_spawn does NOT expose rlimit via
 * posix_spawnattr_*, so this helper only runs on the fork+exec
 * fallback path (used when cwd != "."). The hot posix_spawn path
 * skips rlimits for perf. Callers who need guaranteed rlimits on
 * every subprocess should apply setrlimit to the Eshkol host
 * process at init so all spawn paths inherit — ESHKOL_SUBPROC_*
 * consulted here is an in-process override for the fork+exec
 * branch only. Follow-up: either wrap posix_spawn in a tiny
 * fork-exec monitor that applies rlimits, or upstream a
 * posix_spawnattr rlimit attribute to Darwin / glibc.
 *
 *   RLIMIT_AS    virtual memory            (env ESHKOL_SUBPROC_MEM_MB,    default 4096)
 *   RLIMIT_CPU   CPU seconds               (env ESHKOL_SUBPROC_CPU_SEC,   default 300)
 *   RLIMIT_NOFILE file descriptors         (env ESHKOL_SUBPROC_NOFILE,    default 1024)
 *   RLIMIT_NPROC processes per user        (env ESHKOL_SUBPROC_NPROC,     default 512)
 *
 * Setting a limit > the hard limit is silently ignored so we don't
 * block legitimate tools on a host that already has lower caps. */
/**
 * @brief Apply default resource limits (RLIMIT_AS/CPU/NOFILE/NPROC) to the
 *        calling process, meant to be invoked in the child after fork().
 *
 * Limits are read from the ESHKOL_SUBPROC_MEM_MB / ESHKOL_SUBPROC_CPU_SEC /
 * ESHKOL_SUBPROC_NOFILE / ESHKOL_SUBPROC_NPROC environment variables (with
 * generous defaults) and only lowered, never raised, past the existing hard
 * limit. No-op on Windows. See the comment above this function for the
 * posix_spawn coverage gap.
 */
static void eshkol_apply_subproc_rlimits(void) {
#ifndef _WIN32
    struct rlimit r;
    const char* e;
    /* RLIMIT_AS — virtual memory */
    rlim_t mem_mb = 4096;
    if ((e = getenv("ESHKOL_SUBPROC_MEM_MB")) && *e) {
        long v = strtol(e, NULL, 10);
        if (v > 0) mem_mb = (rlim_t)v;
    }
    if (mem_mb > 0 && getrlimit(RLIMIT_AS, &r) == 0) {
        if (mem_mb <= ((rlim_t)-1) / (1024UL * 1024UL)) {
            rlim_t desired = mem_mb * 1024UL * 1024UL;
            if (r.rlim_max == RLIM_INFINITY || desired < r.rlim_max) {
                r.rlim_cur = desired;
                r.rlim_max = desired;
                (void)setrlimit(RLIMIT_AS, &r);
            }
        }
    }
    /* RLIMIT_CPU — CPU seconds */
    rlim_t cpu_sec = 300;
    if ((e = getenv("ESHKOL_SUBPROC_CPU_SEC")) && *e) {
        long v = strtol(e, NULL, 10);
        if (v > 0) cpu_sec = (rlim_t)v;
    }
    if (cpu_sec > 0 && getrlimit(RLIMIT_CPU, &r) == 0) {
        if (r.rlim_max == RLIM_INFINITY || cpu_sec < r.rlim_max) {
            r.rlim_cur = cpu_sec;
            r.rlim_max = cpu_sec;
            (void)setrlimit(RLIMIT_CPU, &r);
        }
    }
    /* RLIMIT_NOFILE — file descriptors */
    rlim_t nofile = 1024;
    if ((e = getenv("ESHKOL_SUBPROC_NOFILE")) && *e) {
        long v = strtol(e, NULL, 10);
        if (v > 0) nofile = (rlim_t)v;
    }
    if (nofile > 0 && getrlimit(RLIMIT_NOFILE, &r) == 0) {
        if (r.rlim_max == RLIM_INFINITY || nofile < r.rlim_max) {
            r.rlim_cur = nofile;
            r.rlim_max = nofile;
            (void)setrlimit(RLIMIT_NOFILE, &r);
        }
    }
    /* RLIMIT_NPROC — processes per real UID */
    rlim_t nproc = 512;
    if ((e = getenv("ESHKOL_SUBPROC_NPROC")) && *e) {
        long v = strtol(e, NULL, 10);
        if (v > 0) nproc = (rlim_t)v;
    }
    if (nproc > 0 && getrlimit(RLIMIT_NPROC, &r) == 0) {
        if (r.rlim_max == RLIM_INFINITY || nproc < r.rlim_max) {
            r.rlim_cur = nproc;
            r.rlim_max = nproc;
            (void)setrlimit(RLIMIT_NPROC, &r);
        }
    }
#endif
}

/* Env-scrub the list of vars that post-fork children must drop before
 * exec (audit C6). Used on fork+exec paths where we don't have the
 * posix_spawn attr machinery to pass a filtered env — call this in
 * the child process right before execvp/execlp. */
/**
 * @brief Unset dynamic-linker injection environment variables (LD_PRELOAD,
 *        DYLD_INSERT_LIBRARIES, etc.) in the calling process.
 *
 * Meant to be called in the child right before execvp/execlp on the
 * fork+exec path, where the posix_spawn attr machinery to pass a
 * pre-filtered environment isn't available. No-op on Windows.
 */
static void eshkol_unset_env_injection_vars(void) {
#ifndef _WIN32
    static const char* const kVars[] = {
        "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH", "LD_BIND_NOW",
        "LD_BIND_NOT", "LD_DEBUG", "LD_PROFILE", "LD_USE_LOAD_BIAS",
        "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
        "DYLD_FALLBACK_FRAMEWORK_PATH", "DYLD_FORCE_FLAT_NAMESPACE",
        "DYLD_PRINT_LIBRARIES", "DYLD_PRINT_LIBRARIES_POST_LAUNCH",
        "DYLD_PRINT_ENV", "DYLD_PRINT_BINDINGS", "DYLD_BIND_AT_LAUNCH",
        "DYLD_IMAGE_SUFFIX",
    };
    for (size_t i = 0; i < sizeof(kVars)/sizeof(kVars[0]); i++) {
        unsetenv(kVars[i]);
    }
#endif
}

/* Build a scrubbed environment for child processes (audit C6).
 *
 * Problem: posix_spawn(…, environ) blindly inherits the parent's full
 * env. If eshkol-run is invoked with LD_PRELOAD / DYLD_INSERT_LIBRARIES
 * / LD_AUDIT / LD_LIBRARY_PATH / DYLD_LIBRARY_PATH / DYLD_FRAMEWORK_PATH
 * / LD_BIND_NOW set — either maliciously or by a compromised shell
 * profile — every lean / git / python / cmake the agent launches
 * loads the injected library. Lateral movement into the tool chain.
 *
 * Fix: filter the dynamic-linker injection vars and known-problematic
 * DYLD_* / LD_* / *_PATH overrides out of the child env. Other env
 * vars (PATH, HOME, USER, LANG, etc.) still pass through so tools
 * keep working. Callers that truly need a specific LD_* var for a
 * child set it via an explicit (env ...) form in the Scheme wrapper.
 * That override form does not exist yet — tracked as ESH-0233
 * (.swarm/tasks/ESH-0233.json).
 *
 * The returned pointer is a malloc'd char** that callers must free
 * after posix_spawn / execvp returns. Entry strings themselves alias
 * the parent's `environ` — lifetime is fine because posix_spawn
 * consumes them synchronously.
 *
 * If allocation fails, we fall back to the raw `environ` — safer to
 * spawn with unfiltered env than to fail the spawn completely, and
 * the attacker-LD_PRELOAD case is still a privilege-escalation on
 * compromised hosts, not a standalone primitive.
 */
/**
 * @brief Return a freshly allocated copy of `environ` with dynamic-linker
 *        injection variables (LD_PRELOAD, DYLD_INSERT_LIBRARIES,
 *        LD_LIBRARY_PATH, etc.) removed, for use as the envp passed to
 *        posix_spawn.
 *
 * Built fresh on each call because `setenv()` / `unsetenv()` can mutate or
 * free individual entries in place without changing the `environ` pointer
 * itself. Callers must `free()` the returned array (not its element strings,
 * which alias `environ` synchronously during spawn). Returns NULL on Windows
 * or if `environ` is NULL or allocation fails.
 *
 * @return Newly allocated, NUL-terminated envp array (caller frees), or NULL.
 */
#ifndef _WIN32
static int eshkol_env_entry_is_blocked(const char* entry) {
    if (!entry) return 0;
    static const char* const kBlockedPrefixes[] = {
        "LD_PRELOAD=", "LD_AUDIT=", "LD_LIBRARY_PATH=",
        "LD_BIND_NOW=", "LD_BIND_NOT=", "LD_DEBUG=",
        "LD_PROFILE=", "LD_USE_LOAD_BIAS=",
        "DYLD_INSERT_LIBRARIES=", "DYLD_LIBRARY_PATH=",
        "DYLD_FALLBACK_LIBRARY_PATH=", "DYLD_FRAMEWORK_PATH=",
        "DYLD_FALLBACK_FRAMEWORK_PATH=", "DYLD_FORCE_FLAT_NAMESPACE=",
        "DYLD_PRINT_LIBRARIES=", "DYLD_PRINT_LIBRARIES_POST_LAUNCH=",
        "DYLD_PRINT_ENV=", "DYLD_PRINT_BINDINGS=",
        "DYLD_BIND_AT_LAUNCH=", "DYLD_IMAGE_SUFFIX=",
    };
    const size_t n_blocked = sizeof(kBlockedPrefixes) / sizeof(kBlockedPrefixes[0]);
    for (size_t i = 0; i < n_blocked; i++) {
        size_t plen = strlen(kBlockedPrefixes[i]);
        if (strncmp(entry, kBlockedPrefixes[i], plen) == 0) return 1;
    }
    return 0;
}
#endif

static char** eshkol_scrub_environ(void) {
#ifdef _WIN32
    return NULL;  /* Windows uses a different env API */
#else
    extern char** environ;
    if (!environ) return NULL;

    size_t count = 0;
    for (char** p = environ; *p; p++) count++;

    char** filtered = (char**)malloc((count + 1) * sizeof(char*));
    if (!filtered) return NULL;

    size_t j = 0;
    for (char** p = environ; *p; p++) {
        if (!eshkol_env_entry_is_blocked(*p)) filtered[j++] = *p;
    }
    filtered[j] = NULL;
    return filtered;
#endif
}

#ifndef _WIN32
static int packed_env_overrides_name(char* const* overrides, size_t count,
                                     const char* entry) {
    const char* equals = entry ? strchr(entry, '=') : NULL;
    if (!equals) return 0;
    size_t name_len = (size_t)(equals - entry);
    for (size_t i = 0; i < count; ++i) {
        const char* override_equals = strchr(overrides[i], '=');
        if (override_equals && (size_t)(override_equals - overrides[i]) == name_len &&
            strncmp(overrides[i], entry, name_len) == 0)
            return 1;
    }
    return 0;
}

static char** build_env_overlay(const char* packed_env) {
    extern char** environ;
    if (!packed_env || !packed_env[0]) return NULL;
    char* packed = strdup(packed_env);
    if (!packed) return NULL;

    size_t override_count = 1;
    for (const char* p = packed; *p; ++p) if (*p == '\t') override_count++;
    char** overrides = (char**)calloc(override_count, sizeof(char*));
    if (!overrides) { free(packed); return NULL; }
    size_t parsed = 0;
    char* cursor = packed;
    for (;;) {
        char* tab = strchr(cursor, '\t');
        if (tab) *tab = '\0';
        char* equals = strchr(cursor, '=');
        if (!*cursor || !equals || equals == cursor) {
            free(overrides); free(packed); return NULL;
        }
        overrides[parsed++] = cursor;
        if (!tab) break;
        cursor = tab + 1;
    }

    char** base = eshkol_scrub_environ();
    size_t base_count = 0;
    if (base) while (base[base_count]) base_count++;
    char** result = (char**)calloc(base_count + parsed + 1, sizeof(char*));
    if (!result) { free(base); free(overrides); free(packed); return NULL; }

    size_t written = 0;
    for (size_t i = 0; i < base_count; ++i) {
        if (!packed_env_overrides_name(overrides, parsed, base[i])) {
            result[written] = strdup(base[i]);
            if (!result[written]) {
                for (size_t j = 0; j < written; ++j) free(result[j]);
                free(result); free(base); free(overrides); free(packed); return NULL;
            }
            written++;
        }
    }
    free(base);
    for (size_t i = 0; i < parsed; ++i) {
        /* Reject dynamic-linker injection variables even in explicit overrides */
        if (eshkol_env_entry_is_blocked(overrides[i])) continue;
        result[written] = strdup(overrides[i]);
        if (!result[written]) {
            for (size_t j = 0; j < written; ++j) free(result[j]);
            free(result); free(overrides); free(packed); return NULL;
        }
        written++;
    }
    result[written] = NULL;
    free(overrides);
    free(packed);
    return result;
}

/* Complete child environment from a tab-packed NAME=VALUE list (see
 * ESHKOL_SPAWN_ENV_EXACT). Returns NULL on allocation failure or malformed
 * input; an empty list yields an environment with no entries. */
static char** build_env_exact(const char* packed_env) {
    size_t capacity = 1;
    if (packed_env) for (const char* p = packed_env; *p; ++p) if (*p == '\t') capacity++;
    char** result = (char**)calloc(capacity + 1, sizeof(char*));
    if (!result) return NULL;
    if (!packed_env || !packed_env[0]) return result;
    char* packed = strdup(packed_env);
    if (!packed) { free(result); return NULL; }
    size_t written = 0;
    char* cursor = packed;
    for (;;) {
        char* tab = strchr(cursor, '\t');
        if (tab) *tab = '\0';
        char* equals = strchr(cursor, '=');
        if (!*cursor || !equals || equals == cursor) {
            for (size_t j = 0; j < written; ++j) free(result[j]);
            free(result); free(packed); return NULL;
        }
        if (!eshkol_env_entry_is_blocked(cursor)) {
            result[written] = strdup(cursor);
            if (!result[written]) {
                for (size_t j = 0; j < written; ++j) free(result[j]);
                free(result); free(packed); return NULL;
            }
            written++;
        }
        if (!tab) break;
        cursor = tab + 1;
    }
    result[written] = NULL;
    free(packed);
    return result;
}

static void free_env_overlay(char** envp) {
    if (!envp) return;
    for (size_t i = 0; envp[i]; ++i) free(envp[i]);
    free(envp);
}

static void execvp_with_env(const char* file, char* const argv[], char* const envp[]) {
    if (strchr(file, '/')) {
        execve(file, argv, envp);
        return;
    }
    const char* path = NULL;
    for (char* const* item = envp; item && *item; ++item) {
        if (strncmp(*item, "PATH=", 5) == 0) { path = *item + 5; break; }
    }
    if (!path || !*path) path = "/usr/local/bin:/usr/bin:/bin";
    char* copy = strdup(path);
    if (!copy) return;
    for (char* part = copy; part;) {
        char* next = strchr(part, ':');
        if (next) *next++ = '\0';
        size_t dir_len = strlen(part);
        size_t file_len = strlen(file);
        char* candidate = (char*)malloc(dir_len + file_len + 2);
        if (!candidate) break;
        memcpy(candidate, part, dir_len);
        candidate[dir_len] = '/';
        memcpy(candidate + dir_len + 1, file, file_len + 1);
        execve(candidate, argv, envp);
        free(candidate);
        if (!next) break;
        part = next;
    }
    free(copy);
}
#endif

#ifdef _WIN32
static wchar_t* utf8_to_wide(const char* value);

static int windows_env_name_equal(const wchar_t* entry, const wchar_t* override) {
    if (!entry || !override) return 0;
    const wchar_t* entry_end = wcschr(entry, L'=');
    const wchar_t* override_end = wcschr(override, L'=');
    if (!entry_end || !override_end || entry_end - entry != override_end - override)
        return 0;
    return wcsncmp(entry, override, (size_t)(entry_end - entry)) == 0;
}

static wchar_t* build_windows_env_block(const char* packed_env) {
    if (!packed_env || !packed_env[0]) return NULL;
    char* packed = strdup(packed_env);
    if (!packed) return NULL;

    size_t override_count = 1;
    for (const char* p = packed; *p; ++p) if (*p == '\t') override_count++;
    wchar_t** overrides = (wchar_t**)calloc(override_count, sizeof(wchar_t*));
    if (!overrides) { free(packed); return NULL; }

    size_t parsed = 0;
    char* cursor = packed;
    for (;;) {
        char* tab = strchr(cursor, '\t');
        if (tab) *tab = '\0';
        char* equals = strchr(cursor, '=');
        if (!*cursor || !equals || equals == cursor) goto fail;
        overrides[parsed] = utf8_to_wide(cursor);
        if (!overrides[parsed]) goto fail;
        parsed++;
        if (!tab) break;
        cursor = tab + 1;
    }

    LPWCH system_env = GetEnvironmentStringsW();
    if (!system_env) goto fail;
    size_t base_len = 0;
    while (system_env[base_len] || system_env[base_len + 1]) base_len++;
    size_t capacity = base_len + 2;
    for (size_t i = 0; i < parsed; ++i) capacity += wcslen(overrides[i]) + 1;
    wchar_t* result = (wchar_t*)calloc(capacity + 1, sizeof(wchar_t));
    if (!result) {
        FreeEnvironmentStringsW(system_env);
        goto fail;
    }

    size_t written = 0;
    for (const wchar_t* entry = system_env; *entry; entry += wcslen(entry) + 1) {
        int replaced = 0;
        for (size_t i = 0; i < parsed; ++i) {
            if (windows_env_name_equal(entry, overrides[i])) {
                replaced = 1;
                break;
            }
        }
        if (!replaced) {
            size_t len = wcslen(entry);
            memcpy(result + written, entry, (len + 1) * sizeof(wchar_t));
            written += len + 1;
        }
    }
    for (size_t i = 0; i < parsed; ++i) {
        size_t len = wcslen(overrides[i]);
        memcpy(result + written, overrides[i], (len + 1) * sizeof(wchar_t));
        written += len + 1;
    }
    result[written] = L'\0';
    FreeEnvironmentStringsW(system_env);
    for (size_t i = 0; i < parsed; ++i) free(overrides[i]);
    free(overrides);
    free(packed);
    return result;

fail:
    for (size_t i = 0; i < parsed; ++i) free(overrides[i]);
    free(overrides);
    free(packed);
    return NULL;
}

static wchar_t* utf8_to_wide(const char* value) {
    if (!value) return NULL;
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                     value, -1, NULL, 0);
    if (needed <= 0) return NULL;
    wchar_t* wide = (wchar_t*)calloc((size_t)needed, sizeof(wchar_t));
    if (!wide) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                            value, -1, wide, needed) <= 0) {
        free(wide);
        return NULL;
    }
    return wide;
}

static int wide_append(wchar_t** out, size_t* len, size_t* cap,
                       const wchar_t* text, size_t count) {
    if (!out || !len || !cap || (!text && count != 0)) return 0;
    if (*len + count + 1 > *cap) {
        size_t next = *cap ? *cap : 128;
        while (next < *len + count + 1) {
            if (next > SIZE_MAX / 2) return 0;
            next *= 2;
        }
        wchar_t* grown = (wchar_t*)realloc(*out, next * sizeof(wchar_t));
        if (!grown) return 0;
        *out = grown;
        *cap = next;
    }
    if (count) memcpy(*out + *len, text, count * sizeof(wchar_t));
    *len += count;
    (*out)[*len] = L'\0';
    return 1;
}

/* Quote one argv element using CommandLineToArgvW's inverse rules. */
static int append_windows_arg(wchar_t** out, size_t* len, size_t* cap,
                              const wchar_t* arg) {
    size_t n = wcslen(arg);
    int quote = n == 0 || wcspbrk(arg, L" \t\n\v\"") != NULL;
    if (!quote) return wide_append(out, len, cap, arg, n);
    if (!wide_append(out, len, cap, L"\"", 1)) return 0;
    size_t slashes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (arg[i] == L'\\') {
            ++slashes;
            continue;
        }
        if (arg[i] == L'\"') {
            for (size_t j = 0; j < slashes * 2 + 1; ++j) {
                if (!wide_append(out, len, cap, L"\\", 1)) return 0;
            }
            slashes = 0;
            if (!wide_append(out, len, cap, L"\"", 1)) return 0;
            continue;
        }
        for (size_t j = 0; j < slashes; ++j) {
            if (!wide_append(out, len, cap, L"\\", 1)) return 0;
        }
        slashes = 0;
        if (!wide_append(out, len, cap, &arg[i], 1)) return 0;
    }
    for (size_t j = 0; j < slashes * 2; ++j) {
        if (!wide_append(out, len, cap, L"\\", 1)) return 0;
    }
    return wide_append(out, len, cap, L"\"", 1);
}

static wchar_t* build_windows_argv_command_line(const char* packed) {
    if (!packed || !*packed) return NULL;
    wchar_t* command_line = NULL;
    size_t len = 0, cap = 0;
    const char* start = packed;
    for (;;) {
        const char* end = strchr(start, '\t');
        size_t bytes = end ? (size_t)(end - start) : strlen(start);
        char* utf8 = (char*)malloc(bytes + 1);
        if (!utf8) { free(command_line); return NULL; }
        memcpy(utf8, start, bytes);
        utf8[bytes] = '\0';
        wchar_t* arg = utf8_to_wide(utf8);
        free(utf8);
        if (!arg) { free(command_line); return NULL; }
        if (len && !wide_append(&command_line, &len, &cap, L" ", 1)) {
            free(arg); free(command_line); return NULL;
        }
        if (!append_windows_arg(&command_line, &len, &cap, arg)) {
            free(arg); free(command_line); return NULL;
        }
        free(arg);
        if (!end) break;
        start = end + 1;
    }
    if (len >= 32767) { free(command_line); return NULL; }
    return command_line;
}

static int duplicate_pipe_fd(HANDLE source, int flags) {
    HANDLE current = GetCurrentProcess();
    HANDLE duplicate = NULL;
    if (!DuplicateHandle(current, source, current, &duplicate, 0, FALSE,
                         DUPLICATE_SAME_ACCESS)) return -1;
    int fd = _open_osfhandle((intptr_t)duplicate, flags | _O_BINARY);
    if (fd < 0) CloseHandle(duplicate);
    return fd;
}

static eshkol_subprocess_t* spawn_windows_command_line(
    eshkol_subprocess_t* proc, const wchar_t* application,
    wchar_t* command_line, const char* cwd_arg, int64_t flags,
    const wchar_t* environment) {
    if (!proc || !command_line) return NULL;
    int stdin_null = (flags & ESHKOL_SPAWN_STDIN_NULL) != 0;
    SECURITY_ATTRIBUTES sa = {sizeof(sa), NULL, TRUE};
    HANDLE stdin_read = INVALID_HANDLE_VALUE;
    HANDLE stdin_write = NULL;
    HANDLE stdout_read = NULL, stdout_write = NULL;
    HANDLE stderr_read = NULL, stderr_write = NULL;

    if (stdin_null) {
        stdin_read = CreateFileW(L"NUL", GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    } else if (!CreatePipe(&stdin_read, &stdin_write, &sa, 65536)) {
        return NULL;
    }
    if (stdin_read == INVALID_HANDLE_VALUE ||
        !CreatePipe(&stdout_read, &stdout_write, &sa, 65536) ||
        !CreatePipe(&stderr_read, &stderr_write, &sa, 65536)) {
        if (stdin_read != INVALID_HANDLE_VALUE) CloseHandle(stdin_read);
        if (stdin_write) CloseHandle(stdin_write);
        if (stdout_read) CloseHandle(stdout_read);
        if (stdout_write) CloseHandle(stdout_write);
        if (stderr_read) CloseHandle(stderr_read);
        if (stderr_write) CloseHandle(stderr_write);
        return NULL;
    }

    if (stdin_write) SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(stderr_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.hStdInput = stdin_read;
    si.hStdOutput = stdout_write;
    si.hStdError = stderr_write;
    si.dwFlags = STARTF_USESTDHANDLES;
    wchar_t* cwd = (cwd_arg && cwd_arg[0] && strcmp(cwd_arg, ".") != 0)
        ? utf8_to_wide(cwd_arg) : NULL;
    if (cwd_arg && cwd_arg[0] && strcmp(cwd_arg, ".") != 0 && !cwd) {
        CloseHandle(stdin_read); if (stdin_write) CloseHandle(stdin_write);
        CloseHandle(stdout_read); CloseHandle(stdout_write);
        CloseHandle(stderr_read); CloseHandle(stderr_write);
        return NULL;
    }

    DWORD creation_flags = CREATE_UNICODE_ENVIRONMENT |
                           CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED;
    BOOL created = CreateProcessW(application, command_line, NULL, NULL, TRUE,
                                  creation_flags, (void*)environment, cwd, &si, &pi);
    free(cwd);
    CloseHandle(stdin_read);
    CloseHandle(stdout_write);
    CloseHandle(stderr_write);
    if (!created) {
        if (stdin_write) CloseHandle(stdin_write);
        CloseHandle(stdout_read);
        CloseHandle(stderr_read);
        return NULL;
    }

    HANDLE job = CreateJobObjectW(NULL, NULL);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;
        memset(&limits, 0, sizeof(limits));
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                     &limits, sizeof(limits)) ||
            !AssignProcessToJobObject(job, pi.hProcess)) {
            CloseHandle(job);
            job = NULL;
        }
    }
    if (ResumeThread(pi.hThread) == (DWORD)-1) {
        TerminateProcess(pi.hProcess, 1);
        if (job) CloseHandle(job);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        if (stdin_write) CloseHandle(stdin_write);
        CloseHandle(stdout_read); CloseHandle(stderr_read);
        return NULL;
    }
    CloseHandle(pi.hThread);

    proc->pid = (int64_t)pi.dwProcessId;
    proc->hProcess = pi.hProcess;
    proc->hJob = job;
    proc->stdin_write = stdin_write;
    proc->stdout_read = stdout_read;
    proc->stderr_read = stderr_read;
    proc->stdin_fd = stdin_write ? duplicate_pipe_fd(stdin_write, _O_WRONLY) : -1;
    proc->stdout_fd = duplicate_pipe_fd(stdout_read, _O_RDONLY);
    proc->stderr_fd = duplicate_pipe_fd(stderr_read, _O_RDONLY);
    if (proc->stdout_fd < 0 || proc->stderr_fd < 0 ||
        (stdin_write && proc->stdin_fd < 0)) {
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        if (proc->stdin_fd >= 0) _close(proc->stdin_fd);
        if (proc->stdout_fd >= 0) _close(proc->stdout_fd);
        if (proc->stderr_fd >= 0) _close(proc->stderr_fd);
        if (stdin_write) CloseHandle(stdin_write);
        CloseHandle(stdout_read); CloseHandle(stderr_read);
        if (job) CloseHandle(job);
        CloseHandle(pi.hProcess);
        return NULL;
    }
    proc->exited = 0;
    proc->exit_code = -1;
    return proc;
}
#endif

/**
 * @brief Shared implementation behind qllm_process_spawn() and
 *        qllm_process_spawn_shell(): spawns @p command with stdin/stdout/
 *        stderr wired to pipes (or stdin to /dev/null when
 *        ESHKOL_SPAWN_STDIN_NULL is set in @p flags).
 *
 * On POSIX, uses posix_spawn on the hot path when @p cwd_arg is empty or
 * "." (no chdir needed), bypassing /bin/sh entirely when @p force_shell is
 * false and command_is_shell_safe(@p command) holds; otherwise falls back
 * to `/bin/sh -c command`. When a chdir is required, falls back to
 * fork+exec so the child can chdir before exec. The child's environment is
 * scrubbed via eshkol_scrub_environ() and, on the fork+exec path, resource
 * limits are applied via eshkol_apply_subproc_rlimits(). On Windows, uses
 * CreateProcessA with `cmd /c command`.
 *
 * @param command    Command string to run (shell form).
 * @param cwd_arg    Working directory for the child, or NULL/""/"." for
 *                   the parent's current directory.
 * @param flags      ESHKOL_SPAWN_STDIN_NULL or 0.
 * @param force_shell If nonzero, always go through /bin/sh -c even when
 *                    @p command has no shell metacharacters.
 * @return Newly allocated eshkol_subprocess_t handle, or NULL on failure
 *         (OOM, pipe/spawn/fork error); errno is set to the spawn error on
 *         posix_spawn failure paths.
 */
static eshkol_subprocess_t* qllm_process_spawn_command_impl(const char* command,
                                                            const char* cwd_arg,
                                                            int64_t flags,
                                                            int force_shell) {
    const char* cwd = cwd_arg;
    if (!command) return NULL;
    /* The gate for this layer. The Scheme wrappers in lib/agent/subprocess.esk
     * ask for the same capabilities, and this is the same question one level
     * down, at the point where the child is actually created, so a caller that
     * reaches the C entry point directly meets it too.
     *
     * `shell` is asked for exactly when a command interpreter will see the
     * command. On POSIX that is when the caller asked for a shell, and also
     * when the command carries shell grammar the direct-exec path cannot
     * reproduce — the fork fallback below reaches /bin/sh either way, so the
     * question is settled here, before the child exists, rather than in a
     * branch the child is already in. On Windows the command always goes to
     * ComSpec. */
    if (!subprocess_enforce_capability("subprocess", "process-spawn")) return NULL;
#if !defined(_WIN32)
    if (force_shell || !command_is_shell_safe(command)) {
        if (!subprocess_enforce_capability("shell", "process-spawn-shell")) return NULL;
    }
#else
    if (!subprocess_enforce_capability("shell", "process-spawn-shell")) return NULL;
#endif

    eshkol_subprocess_t* proc = (eshkol_subprocess_t*)calloc(1, sizeof(eshkol_subprocess_t));
    if (!proc) return NULL;
    if (!eshkol_spawn_slot_acquire()) {
        free(proc);
        return NULL;
    }
    proc->magic = ESHKOL_PROCESS_HANDLE_MAGIC;
    proc->spawn_slot_reserved = 1;

#ifndef _WIN32
    int stdin_null = (flags & ESHKOL_SPAWN_STDIN_NULL) ? 1 : 0;
    int stdin_pipe[2] = {-1,-1}, stdout_pipe[2] = {-1,-1}, stderr_pipe[2] = {-1,-1};
    int devnull_fd = -1;
    /* Partial-success pipe creation was leaking fds — #182. */
    if (!stdin_null) {
        if (pipe(stdin_pipe) != 0) { process_abort_spawn(proc); return NULL; }
    } else {
        /* Open /dev/null read-only once; the posix_spawn child dup2s
         * it onto STDIN_FILENO and it gets closed in the child via
         * addclose. Parent closes its copy after the spawn returns. */
        devnull_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (devnull_fd < 0) { process_abort_spawn(proc); return NULL; }
    }
    if (pipe(stdout_pipe) != 0) {
        if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
        else close(devnull_fd);
        process_abort_spawn(proc); return NULL;
    }
    if (pipe(stderr_pipe) != 0) {
        if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
        else close(devnull_fd);
        close(stdout_pipe[0]); close(stdout_pipe[1]);
        process_abort_spawn(proc); return NULL;
    }

    /* Prefer posix_spawn for the "no chdir needed" hot path — see the
     * comment above qllm_process_spawn_argv for why this cuts ~10 ms
     * off the round-trip inside a large host process like eshkol-run.
     * The chdir-required path keeps fork+exec since macOS's
     * posix_spawn_file_actions_addchdir_np is 14.0+ only and we
     * still want to compile on 13.x. */
    extern char** environ;
    eshkol_subproc_sandbox_spec_t sandbox;
    eshkol_resolve_subproc_sandbox(&sandbox);
#if defined(__APPLE__)
    char* seatbelt_profile = NULL;
    if (sandbox.active) {
        if (access("/usr/bin/sandbox-exec", X_OK) != 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            process_abort_spawn(proc);
            errno = EACCES;
            return NULL;
        }
        seatbelt_profile = eshkol_build_seatbelt_profile(&sandbox);
        if (!seatbelt_profile) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            process_abort_spawn(proc);
            errno = ENOMEM;
            return NULL;
        }
    }
#endif
    int no_chdir = (!cwd || !cwd[0] || (cwd[0] == '.' && cwd[1] == '\0'));
#if defined(__linux__)
    if (sandbox.active) no_chdir = 0;
#endif
    pid_t pid;
    int spawn_errno = 0;

    if (no_chdir) {
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        if (stdin_null) {
            posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDIN_FILENO);
        } else {
            posix_spawn_file_actions_adddup2(&fa, stdin_pipe[0], STDIN_FILENO);
        }
        posix_spawn_file_actions_adddup2(&fa, stdout_pipe[1], STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&fa, stderr_pipe[1], STDERR_FILENO);
#if defined(__APPLE__)
        /* Apple extension: make every fd not explicitly preserved by
         * an adddup2/addinherit_np close-on-exec in the child. Saves
         * six addclose entries per spawn (and the implicit fd-table
         * walk in the child) — measurable at the benchmark grain. */
        posix_spawnattr_t attr;
        posix_spawnattr_init(&attr);
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
#else
        /* Non-Darwin: no CLOEXEC_DEFAULT — list the explicit closes. */
        if (stdin_null) {
            posix_spawn_file_actions_addclose(&fa, devnull_fd);
        } else {
            posix_spawn_file_actions_addclose(&fa, stdin_pipe[0]);
            posix_spawn_file_actions_addclose(&fa, stdin_pipe[1]);
        }
        posix_spawn_file_actions_addclose(&fa, stdout_pipe[0]);
        posix_spawn_file_actions_addclose(&fa, stdout_pipe[1]);
        posix_spawn_file_actions_addclose(&fa, stderr_pipe[0]);
        posix_spawn_file_actions_addclose(&fa, stderr_pipe[1]);
#endif

        /* If the command has NO shell metacharacters (the common case
         * for benchmark and agent callers like `/usr/bin/lean /tmp/x.lean`
         * or `git rev-parse HEAD`), bypass /bin/sh -c entirely.
         * /bin/sh startup is 3-5 ms on a modern macOS — and every
         * round-trip Noesis / Aletheia does hits that cost, even
         * though the actual work could be direct posix_spawnp. */
        char** split_argv = NULL;
        int split_argc = 0;
        if (!force_shell && command_is_shell_safe(command)) {
            split_argv = split_shell_safe_command(command, &split_argc);
        }

#if defined(__APPLE__)
        posix_spawnattr_t* attr_ptr = &attr;
#else
        posix_spawnattr_t* attr_ptr = NULL;
#endif
        char** child_env = eshkol_scrub_environ();
        char** env_to_pass = child_env ? child_env : environ;
        if (split_argv) {
#if defined(__APPLE__)
            if (seatbelt_profile) {
                char** sb_argv = eshkol_wrap_argv_with_seatbelt(split_argv, seatbelt_profile);
                if (!sb_argv) {
                    spawn_errno = ENOMEM;
                } else {
                    spawn_errno = posix_spawn(&pid, "/usr/bin/sandbox-exec", &fa, attr_ptr,
                                              sb_argv, env_to_pass);
                    free(sb_argv);
                }
            } else
#endif
            {
                spawn_errno = posix_spawnp(&pid, split_argv[0], &fa, attr_ptr,
                                           split_argv, env_to_pass);
            }
            free(split_argv[0]); /* underlying buffer from strdup */
            free(split_argv);
        } else {
            char* sh_argv[] = {(char*)"/bin/sh", (char*)"-c", (char*)command, NULL};
#if defined(__APPLE__)
            if (seatbelt_profile) {
                char** sb_argv = eshkol_wrap_argv_with_seatbelt(sh_argv, seatbelt_profile);
                if (!sb_argv) {
                    spawn_errno = ENOMEM;
                } else {
                    spawn_errno = posix_spawn(&pid, "/usr/bin/sandbox-exec", &fa, attr_ptr,
                                              sb_argv, env_to_pass);
                    free(sb_argv);
                }
            } else
#endif
            {
                spawn_errno = posix_spawn(&pid, "/bin/sh", &fa, attr_ptr, sh_argv, env_to_pass);
            }
        }
        free(child_env);
        posix_spawn_file_actions_destroy(&fa);
#if defined(__APPLE__)
        posix_spawnattr_destroy(&attr);
        free(seatbelt_profile);
        seatbelt_profile = NULL;
#endif

        if (spawn_errno != 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            process_abort_spawn(proc);
            errno = spawn_errno;
            return NULL;
        }
    } else {
        char** fork_argv = NULL;
        int fork_argc = 0;
        if (!force_shell && command_is_shell_safe(command)) {
            fork_argv = split_shell_safe_command(command, &fork_argc);
        }
#if defined(__APPLE__)
        char** fork_sb_argv = NULL;
        if (seatbelt_profile && fork_argv) {
            fork_sb_argv = eshkol_wrap_argv_with_seatbelt(fork_argv, seatbelt_profile);
        }
#endif
        pid = fork();
        if (pid < 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            if (fork_argv) { free(fork_argv[0]); free(fork_argv); }
#if defined(__APPLE__)
            free(fork_sb_argv);
            free(seatbelt_profile);
#endif
            process_abort_spawn(proc);
            return NULL;
        }

        if (pid == 0) {
            if (stdin_null) {
                dup2(devnull_fd, STDIN_FILENO);
                close(devnull_fd);
            } else {
                close(stdin_pipe[1]);
                dup2(stdin_pipe[0], STDIN_FILENO);
                close(stdin_pipe[0]);
            }
            close(stdout_pipe[0]);
            close(stderr_pipe[0]);

            dup2(stdout_pipe[1], STDOUT_FILENO);
            dup2(stderr_pipe[1], STDERR_FILENO);

            close(stdout_pipe[1]);
            close(stderr_pipe[1]);

            if (cwd && cwd[0] && !(cwd[0] == '.' && cwd[1] == '\0')) {
                if (chdir(cwd) != 0) _exit(126);
            }
            eshkol_unset_env_injection_vars();  /* audit C6 */
            eshkol_apply_subproc_rlimits();     /* audit H7 */
#if defined(__linux__)
            if (sandbox.active && eshkol_apply_linux_sandbox(&sandbox) != 0) _exit(126);
#endif
#if defined(__APPLE__)
            if (seatbelt_profile) {
                if (fork_sb_argv) {
                    execv("/usr/bin/sandbox-exec", fork_sb_argv);
                    _exit(127);
                }
                execl("/usr/bin/sandbox-exec", "/usr/bin/sandbox-exec",
                      "-p", seatbelt_profile, "/bin/sh", "-c", command, (char*)NULL);
                _exit(127);
            }
#endif
            if (fork_argv) {
                execvp(fork_argv[0], fork_argv);
                _exit(127);
            }
            execlp("/bin/sh", "sh", "-c", command, (char*)NULL);
            _exit(127);
        }
        if (fork_argv) { free(fork_argv[0]); free(fork_argv); }
#if defined(__APPLE__)
        free(fork_sb_argv);
        free(seatbelt_profile);
        seatbelt_profile = NULL;
#endif
    }

    /* Parent process */
    if (stdin_null) {
        close(devnull_fd);
    } else {
        close(stdin_pipe[0]);  /* close read end of stdin */
    }
    close(stdout_pipe[1]);     /* close write end of stdout */
    close(stderr_pipe[1]);     /* close write end of stderr */

    /* Set stdout/stderr to non-blocking for read operations */
    fcntl(stdout_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);

    proc->pid = pid;
    proc->stdin_fd = stdin_null ? -1 : stdin_pipe[1];
    proc->stdout_fd = stdout_pipe[0];
    proc->stderr_fd = stderr_pipe[0];
    proc->exited = 0;
    proc->exit_code = -1;
    set_pipes_nonblocking(proc);
    return proc;
#else
    (void)force_shell;
    wchar_t comspec[MAX_PATH];
    DWORD got = GetEnvironmentVariableW(L"ComSpec", comspec, MAX_PATH);
    if (got == 0 || got >= MAX_PATH) wcscpy(comspec, L"C:\\Windows\\System32\\cmd.exe");
    wchar_t* wide_command = utf8_to_wide(command ? command : "");
    if (!wide_command) { process_abort_spawn(proc); return NULL; }
    size_t needed = wcslen(comspec) + wcslen(wide_command) + 16;
    wchar_t* cmdline = (wchar_t*)calloc(needed, sizeof(wchar_t));
    if (!cmdline) { free(wide_command); process_abort_spawn(proc); return NULL; }
    swprintf(cmdline, needed, L"\"%ls\" /d /s /c %ls", comspec, wide_command);
    free(wide_command);
    if (wcslen(cmdline) >= 32767) { free(cmdline); process_abort_spawn(proc); return NULL; }
    eshkol_subprocess_t* result = spawn_windows_command_line(
        proc, comspec, cmdline, cwd_arg, flags, NULL);
    free(cmdline);
    if (!result) process_abort_spawn(proc);
    return result;
#endif
}

/**
 * @brief Public qllm_process_spawn entry point: spawn @p command via the
 *        legacy shell-compatible path (may bypass /bin/sh when safe).
 *
 * Delegates to qllm_process_spawn_command_impl() with force_shell=0.
 * @p unused_arg is accepted for ABI compatibility with callers but ignored.
 *
 * @return New process handle, or NULL on failure.
 */
eshkol_subprocess_t* qllm_process_spawn(const char* command, const char* cwd_arg,
                                         const char* unused_arg, int64_t flags) {
    (void)unused_arg;
    return qllm_process_spawn_command_impl(command, cwd_arg, flags, 0);
}

/**
 * @brief Spawn @p command, always via the platform shell
 *        (/bin/sh -c on POSIX, cmd /c on Windows).
 *
 * Delegates to qllm_process_spawn_command_impl() with force_shell=1, so
 * shell grammar (pipes, redirection, globbing) is always honored.
 *
 * @return New process handle, or NULL on failure.
 */
eshkol_subprocess_t* qllm_process_spawn_shell(const char* command,
                                               const char* cwd_arg,
                                               int64_t flags) {
    return qllm_process_spawn_command_impl(command, cwd_arg, flags, 1);
}

/**
 * @brief Free a buffer previously returned by qllm_process_read_all_stdout()
 *        or qllm_process_read_all_stderr().
 */
void qllm_process_free_buffer(char* buf) {
    free(buf);
}

/* ═══════════════════════════════════════════════════════════════════
 * Safe Argv-based Spawn (#190)
 *
 * qllm_process_spawn_argv takes the argv packed into ONE string with
 * tab separators: "program\targ1\targ2\t…". We split on \t in the
 * child and call execvp directly — no shell, no expansion. This
 * eliminates the classical command-injection surface for callers
 * that don't actually need shell features.
 *
 * We use tab as the separator (rather than \0 or a count+offset
 * table) because the Eshkol FFI layer currently exposes `ptr` as a
 * C-string only; a NUL-separated representation would be truncated
 * at the first separator. Tab is not a valid character in program
 * names or typical arguments, and if a user really needs a tab in
 * an argument, they fall back to the shell form (where quoting is
 * their responsibility anyway).
 * ═══════════════════════════════════════════════════════════════════ */

#ifndef _WIN32
/**
 * @brief Split a tab-separated packed argv string into a NULL-terminated
 *        argv array for execvp.
 *
 * @p packed is a single C string of the form "program\targ1\targ2\t…";
 * tab is used as the separator because the FFI layer only exposes `ptr` as
 * a plain C string.
 *
 * @param packed    Tab-separated argv string.
 * @param argc_out  Out-parameter receiving the number of tokens (0 on
 *                  failure).
 * @return Newly allocated argv array, or NULL on NULL/empty input or OOM.
 *         Caller must free both the array and its underlying buffer via
 *         `free(argv[0]); free(argv);`.
 */
static char** parse_tab_argv(const char* packed, int* argc_out) {
    if (!packed) { *argc_out = 0; return NULL; }
    /* Count tabs + 1. */
    int argc = 1;
    for (const char* p = packed; *p; p++) if (*p == '\t') argc++;
    char** argv = (char**)calloc((size_t)argc + 1, sizeof(char*));
    if (!argv) { *argc_out = 0; return NULL; }

    char* dup = strdup(packed);
    if (!dup) { free(argv); *argc_out = 0; return NULL; }

    int i = 0;
    char* tok = dup;
    for (char* p = dup;; p++) {
        if (*p == '\t' || *p == '\0') {
            int last = (*p == '\0');
            *p = '\0';
            argv[i++] = tok;
            if (last) break;
            tok = p + 1;
        }
    }
    argv[i] = NULL;
    *argc_out = argc;
    /* Caller must free both argv and the underlying buffer (argv[0]). */
    return argv;
}
#endif

/**
 * @brief Spawn a program directly via execvp semantics (no shell), from a
 *        tab-packed argv string, with stdin/stdout/stderr wired to pipes
 *        (or stdin to /dev/null when ESHKOL_SPAWN_STDIN_NULL is set).
 *
 * Parses @p tab_packed_argv with parse_tab_argv() and execs argv[0]
 * directly — there is no shell expansion, so this is the safe entry point
 * for callers that interpolate untrusted values into arguments. Uses
 * posix_spawn on the hot path when @p cwd_arg is empty or ".", falling
 * back to fork+exec when a chdir is required (posix_spawn has no portable
 * chdir action here). Not implemented on Windows (returns NULL).
 *
 * @param tab_packed_argv Tab-separated "program\targ1\targ2\t…" string;
 *                        must be non-NULL and non-empty.
 * @param cwd_arg         Working directory for the child, or NULL/""/"."
 *                        for the parent's current directory.
 * @param flags           ESHKOL_SPAWN_STDIN_NULL or 0.
 * @return Newly allocated eshkol_subprocess_t handle, or NULL on failure.
 */
static eshkol_subprocess_t* qllm_process_spawn_argv_flags_impl(
    const char* tab_packed_argv, const char* cwd_arg, int64_t flags,
    const char* packed_env) {
    if (!tab_packed_argv || !tab_packed_argv[0]) return NULL;
    /* No shell is involved on this path: argv is exec'd directly. */
    if (!subprocess_enforce_capability("subprocess", "process-spawn-argv")) return NULL;

    eshkol_subprocess_t* proc = (eshkol_subprocess_t*)calloc(1, sizeof(eshkol_subprocess_t));
    if (!proc) return NULL;
    if (!eshkol_spawn_slot_acquire()) {
        free(proc);
        return NULL;
    }
    proc->magic = ESHKOL_PROCESS_HANDLE_MAGIC;
    proc->spawn_slot_reserved = 1;

#ifndef _WIN32
    int stdin_null = (flags & ESHKOL_SPAWN_STDIN_NULL) ? 1 : 0;
    int argc = 0;
    char** argv = parse_tab_argv(tab_packed_argv, &argc);
    if (!argv || argc == 0 || !argv[0]) {
        if (argv) { free(argv[0]); free(argv); }
        process_abort_spawn(proc);
        return NULL;
    }

    int stdin_pipe[2] = {-1,-1}, stdout_pipe[2] = {-1,-1}, stderr_pipe[2] = {-1,-1};
    int devnull_fd = -1;
    /* Same partial-success fd-leak guard as the shell-form spawn. */
    if (!stdin_null) {
        if (pipe(stdin_pipe) != 0) {
            free(argv[0]); free(argv); process_abort_spawn(proc); return NULL;
        }
    } else {
        devnull_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (devnull_fd < 0) {
            free(argv[0]); free(argv); process_abort_spawn(proc); return NULL;
        }
    }
    if (pipe(stdout_pipe) != 0) {
        if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
        else close(devnull_fd);
        free(argv[0]); free(argv); process_abort_spawn(proc); return NULL;
    }
    if (pipe(stderr_pipe) != 0) {
        if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
        else close(devnull_fd);
        close(stdout_pipe[0]); close(stdout_pipe[1]);
        free(argv[0]); free(argv); process_abort_spawn(proc); return NULL;
    }

    /* posix_spawn instead of fork+exec.
     *
     * Inside eshkol-run the address space is ~200 MB and a worker
     * thread pool is live. fork()'s COW page-table duplication and
     * the libsystem thread-state snapshot on macOS cost 10-15 ms in
     * that host process even though the equivalent work is <1 ms
     * from a small C test. posix_spawn on macOS/Linux uses a
     * lightweight (vfork-like on Darwin) code path that doesn't
     * touch page tables and doesn't snapshot every thread.
     *
     * Drops /bin/echo spawn-cost from ~2 ms to ~0.3 ms inside
     * eshkol-run; the whole run-command-capture round trip beats
     * Python's subprocess.run (which does a very similar thing
     * internally).
     *
     * The one subtlety: posix_spawn doesn't do chdir. When the
     * caller supplies a non-empty cwd we fall back to fork+exec —
     * much rarer path for Noesis/Moonlab-style benchmark loops,
     * which run from the current dir. */
    extern char** environ;
    eshkol_subproc_sandbox_spec_t sandbox;
    eshkol_resolve_subproc_sandbox(&sandbox);
#if defined(__APPLE__)
    char* seatbelt_profile = NULL;
    if (sandbox.active) {
        if (access("/usr/bin/sandbox-exec", X_OK) != 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            free(argv[0]); free(argv); process_abort_spawn(proc);
            errno = EACCES;
            return NULL;
        }
        seatbelt_profile = eshkol_build_seatbelt_profile(&sandbox);
        if (!seatbelt_profile) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            free(argv[0]); free(argv); process_abort_spawn(proc);
            errno = ENOMEM;
            return NULL;
        }
    }
#endif
    pid_t pid;
    int spawn_errno = 0;

    /* Treat cwd="." as "no chdir needed" so callers that pass the
     * default value (a common idiom) get the posix_spawn fast path
     * automatically. Drops /bin/echo round-trip from ~15 ms to
     * ~2 ms inside eshkol-run — beats Python's subprocess.run. */
    int no_chdir = (!cwd_arg || !cwd_arg[0] ||
                    (cwd_arg[0] == '.' && cwd_arg[1] == '\0'));
#if defined(__linux__)
    if (sandbox.active) no_chdir = 0;
#endif
    char** owned_env = NULL;
    char** child_env = NULL;
    char** env_to_pass = environ;
    const int env_exact = (flags & ESHKOL_SPAWN_ENV_EXACT) != 0;
    if (env_exact || (packed_env && packed_env[0])) {
        owned_env = env_exact ? build_env_exact(packed_env) : build_env_overlay(packed_env);
        if (!owned_env) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
#if defined(__APPLE__)
            free(seatbelt_profile);
#endif
            free(argv[0]); free(argv); process_abort_spawn(proc);
            errno = EINVAL;
            return NULL;
        }
        env_to_pass = owned_env;
    } else if (no_chdir) {
        child_env = eshkol_scrub_environ();
        if (child_env) env_to_pass = child_env;
    }
    if (no_chdir) {
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        if (stdin_null) {
            posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDIN_FILENO);
        } else {
            posix_spawn_file_actions_adddup2(&fa, stdin_pipe[0], STDIN_FILENO);
        }
        posix_spawn_file_actions_adddup2(&fa, stdout_pipe[1], STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&fa, stderr_pipe[1], STDERR_FILENO);
#if defined(__APPLE__)
        posix_spawnattr_t attr;
        posix_spawnattr_init(&attr);
        short attr_flags = POSIX_SPAWN_CLOEXEC_DEFAULT;
        if (flags & ESHKOL_SPAWN_NEW_PROCESS_GROUP) attr_flags |= POSIX_SPAWN_SETPGROUP;
        posix_spawnattr_setflags(&attr, attr_flags);
        if (flags & ESHKOL_SPAWN_NEW_PROCESS_GROUP) posix_spawnattr_setpgroup(&attr, 0);
        posix_spawnattr_t* attr_ptr = &attr;
#else
        if (stdin_null) {
            posix_spawn_file_actions_addclose(&fa, devnull_fd);
        } else {
            posix_spawn_file_actions_addclose(&fa, stdin_pipe[0]);
            posix_spawn_file_actions_addclose(&fa, stdin_pipe[1]);
        }
        posix_spawn_file_actions_addclose(&fa, stdout_pipe[0]);
        posix_spawn_file_actions_addclose(&fa, stderr_pipe[0]);
        posix_spawn_file_actions_addclose(&fa, stdout_pipe[1]);
        posix_spawn_file_actions_addclose(&fa, stderr_pipe[1]);
        posix_spawnattr_t group_attr;
        int group_attr_init = 0;
        posix_spawnattr_t* attr_ptr = NULL;
        if (flags & 2) {
            posix_spawnattr_init(&group_attr);
            posix_spawnattr_setflags(&group_attr, POSIX_SPAWN_SETPGROUP);
            posix_spawnattr_setpgroup(&group_attr, 0);
            attr_ptr = &group_attr;
            group_attr_init = 1;
        }
#endif

#if defined(__APPLE__)
        if (seatbelt_profile) {
            char** sb_argv = eshkol_wrap_argv_with_seatbelt(argv, seatbelt_profile);
            if (!sb_argv) {
                spawn_errno = ENOMEM;
            } else {
                spawn_errno = posix_spawn(&pid, "/usr/bin/sandbox-exec", &fa, attr_ptr,
                                          sb_argv, env_to_pass);
                free(sb_argv);
            }
        } else
#endif
        {
            spawn_errno = posix_spawnp(&pid, argv[0], &fa, attr_ptr, argv, env_to_pass);
        }
        free(child_env);
        child_env = NULL;
        free_env_overlay(owned_env);
        owned_env = NULL;
        posix_spawn_file_actions_destroy(&fa);
#if defined(__APPLE__)
        posix_spawnattr_destroy(&attr);
        free(seatbelt_profile);
        seatbelt_profile = NULL;
#else
        if (group_attr_init) posix_spawnattr_destroy(&group_attr);
#endif

        if (spawn_errno != 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
            free(argv[0]); free(argv); process_abort_spawn(proc);
            errno = spawn_errno;
            return NULL;
        }
    } else {
        /* Fallback fork+exec for callers that need a chdir in the
         * child. posix_spawn_file_actions_addchdir is Linux-only
         * (glibc 2.29+); until we wire a macOS-compatible path we
         * keep the fork+exec branch. Still pays page-table COW
         * cost inside eshkol-run, so benchmark callers should run
         * from cwd=\"\". */
        pid = fork();
        if (pid < 0) {
            if (!stdin_null) { close(stdin_pipe[0]); close(stdin_pipe[1]); }
            else close(devnull_fd);
            close(stdout_pipe[0]); close(stdout_pipe[1]);
            close(stderr_pipe[0]); close(stderr_pipe[1]);
#if defined(__APPLE__)
            free(seatbelt_profile);
#endif
            free_env_overlay(owned_env);
            free(argv[0]); free(argv); process_abort_spawn(proc);
            return NULL;
        }
        if (pid == 0) {
            if (stdin_null) {
                dup2(devnull_fd, STDIN_FILENO);
                close(devnull_fd);
            } else {
                close(stdin_pipe[1]);
                dup2(stdin_pipe[0], STDIN_FILENO);
                close(stdin_pipe[0]);
            }
            close(stdout_pipe[0]); close(stderr_pipe[0]);
            dup2(stdout_pipe[1], STDOUT_FILENO);
            dup2(stderr_pipe[1], STDERR_FILENO);
            close(stdout_pipe[1]); close(stderr_pipe[1]);
            if (cwd_arg && cwd_arg[0] && !(cwd_arg[0] == '.' && cwd_arg[1] == '\0')) {
                if (chdir(cwd_arg) != 0) _exit(126);
            }
            if (flags & 2) (void)setpgid(0, 0);
            eshkol_unset_env_injection_vars();  /* audit C6 */
            eshkol_apply_subproc_rlimits();     /* audit H7 */
#if defined(__linux__)
            if (sandbox.active && eshkol_apply_linux_sandbox(&sandbox) != 0) _exit(126);
#endif
#if defined(__APPLE__)
            if (seatbelt_profile) {
                char** sb_argv = eshkol_wrap_argv_with_seatbelt(argv, seatbelt_profile);
                if (!sb_argv) _exit(126);
                if (owned_env) {
                    execve("/usr/bin/sandbox-exec", sb_argv, env_to_pass);
                } else {
                    execv("/usr/bin/sandbox-exec", sb_argv);
                }
                _exit(127);
            }
#endif
            if (owned_env) {
                execvp_with_env(argv[0], argv, env_to_pass);
            } else {
                execvp(argv[0], argv);
            }
            _exit(127);
        }
        if (pid > 0 && (flags & 2)) (void)setpgid(pid, pid);
#if defined(__APPLE__)
        free(seatbelt_profile);
        seatbelt_profile = NULL;
#endif
        free_env_overlay(owned_env);
        owned_env = NULL;
    }

    /* Parent */
    if (stdin_null) close(devnull_fd);
    else close(stdin_pipe[0]);
    close(stdout_pipe[1]); close(stderr_pipe[1]);
    fcntl(stdout_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);

    free(argv[0]); free(argv);

    proc->pid = pid;
    proc->stdin_fd = stdin_null ? -1 : stdin_pipe[1];
    proc->stdout_fd = stdout_pipe[0];
    proc->stderr_fd = stderr_pipe[0];
    proc->exited = 0;
    proc->exit_code = -1;
    set_pipes_nonblocking(proc);
    return proc;
#else
    wchar_t* cmdline = build_windows_argv_command_line(tab_packed_argv);
    if (!cmdline) { process_abort_spawn(proc); return NULL; }
    if (flags & ESHKOL_SPAWN_ENV_EXACT) {
        /* An exact environment block is not implemented for CreateProcess. */
        free(cmdline);
        process_abort_spawn(proc);
        errno = ENOTSUP;
        return NULL;
    }
    wchar_t* environment = build_windows_env_block(packed_env);
    if (packed_env && packed_env[0] && !environment) {
        free(cmdline);
        process_abort_spawn(proc);
        return NULL;
    }
    eshkol_subprocess_t* result = spawn_windows_command_line(
        proc, NULL, cmdline, cwd_arg, flags, environment);
    free(environment);
    free(cmdline);
    if (!result) process_abort_spawn(proc);
    return result;
#endif
}

eshkol_subprocess_t* qllm_process_spawn_argv_flags(const char* tab_packed_argv,
                                                    const char* cwd_arg,
                                                    int64_t flags) {
    return qllm_process_spawn_argv_flags_impl(tab_packed_argv, cwd_arg, flags, NULL);
}

eshkol_subprocess_t* qllm_process_spawn_argv_env_flags(const char* tab_packed_argv,
                                                       const char* cwd_arg,
                                                       const char* packed_env,
                                                       int64_t flags) {
    return qllm_process_spawn_argv_flags_impl(tab_packed_argv, cwd_arg, flags, packed_env);
}

/* Back-compat shim: original 2-arg signature, still referenced by the
 * extern decl in subprocess.esk and the legacy callers. Delegates to
 * the _flags variant with flags=0 (wires a stdin pipe). */
/**
 * @brief Back-compat 2-argument entry point for argv-based spawn.
 *
 * Delegates to qllm_process_spawn_argv_flags() with flags=0 (stdin wired
 * to a pipe). Kept for the extern declaration in subprocess.esk and other
 * legacy callers.
 *
 * @return Newly allocated eshkol_subprocess_t handle, or NULL on failure.
 */
eshkol_subprocess_t* qllm_process_spawn_argv(const char* tab_packed_argv,
                                              const char* cwd_arg) {
    return qllm_process_spawn_argv_flags(tab_packed_argv, cwd_arg, 0);
}

/* ═══════════════════════════════════════════════════════════════════
 * Stdin Write / Close
 * ═══════════════════════════════════════════════════════════════════ */

/**
 * @brief Write @p len bytes from @p data to the child's stdin pipe.
 *
 * If the process was spawned with ESHKOL_SPAWN_STDIN_NULL (stdin wired to
 * /dev/null), the write is ignored and a one-time warning is printed to
 * stderr rather than silently losing data (audit H9).
 *
 * @return Number of bytes actually written, or -1 on a NULL/invalid
 *         argument or a write error (including the /dev/null-stdin case).
 */
int64_t qllm_process_write_stdin(eshkol_subprocess_t* proc, const char* data, int64_t len) {
    if (!process_handle_live(proc, "process-write-stdin") || !data || len <= 0) return -1;
#ifndef _WIN32
    if (proc->stdin_fd < 0) {
        /* audit H9: prior behaviour silently returned -1 when the
         * caller had spawned nostdin but later tried to write stdin.
         * That lost data invisibly. Warn once so the mistake surfaces
         * at development time without turning a stdin-write into a
         * hard error for production callers that check the return. */
        fprintf(stderr, "eshkol: process-write-stdin on a process whose "
                        "stdin is wired to /dev/null (spawned with "
                        "process-spawn-nostdin or run-*-capture); "
                        "write ignored\n");
        return -1;
    }
    ssize_t written = write(proc->stdin_fd, data, (size_t)len);
    return (int64_t)written;
#else
    DWORD written = 0;
    if (!WriteFile(proc->stdin_write, data, (DWORD)len, &written, NULL)) return -1;
    return (int64_t)written;
#endif
}

/**
 * @brief Close the child's stdin pipe/handle, signalling EOF to the child.
 */
void qllm_process_close_stdin(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-close-stdin")) return;
#ifndef _WIN32
    if (proc->stdin_fd >= 0) { close(proc->stdin_fd); proc->stdin_fd = -1; }
#else
    if (proc->stdin_write) { CloseHandle(proc->stdin_write); proc->stdin_write = NULL; }
    if (proc->stdin_fd >= 0) { _close(proc->stdin_fd); proc->stdin_fd = -1; }
#endif
}

#ifdef _WIN32
static int64_t read_pipe_available(HANDLE pipe, char* buf, int64_t buf_size,
                                   int* eof_flag) {
    if (!pipe || pipe == INVALID_HANDLE_VALUE || !buf || buf_size <= 0) return -1;
    DWORD available = 0;
    if (!PeekNamedPipe(pipe, NULL, 0, NULL, &available, NULL)) {
        DWORD error = GetLastError();
        if (error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED) {
            if (eof_flag) *eof_flag = 1;
        }
        return error == ERROR_NO_DATA ? 0 : -1;
    }
    if (available == 0) return 0;
    DWORD request = available;
    if ((uint64_t)request > (uint64_t)buf_size) request = (DWORD)buf_size;
    DWORD got = 0;
    if (!ReadFile(pipe, buf, request, &got, NULL)) {
        DWORD error = GetLastError();
        if (error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED) {
            if (eof_flag) *eof_flag = 1;
        }
        return -1;
    }
    return (int64_t)got;
}

static int append_pipe_available(HANDLE pipe, char** buffer, size_t* length,
                                 size_t* capacity, size_t retain_limit,
                                 int* eof_flag) {
    char chunk[8192];
    int read_any = 0;
    for (;;) {
        int64_t got = read_pipe_available(pipe, chunk, sizeof(chunk), eof_flag);
        if (got <= 0) break;
        read_any = 1;
        size_t keep = (size_t)got;
        if (retain_limit && *length + keep > retain_limit) {
            keep = *length < retain_limit ? retain_limit - *length : 0;
        }
        if (keep) {
            if (*length + keep + 1 > *capacity) {
                size_t next = *capacity ? *capacity * 2 : 4096;
                while (next < *length + keep + 1) next *= 2;
                if (retain_limit && next > retain_limit + 1) next = retain_limit + 1;
                char* grown = (char*)realloc(*buffer, next);
                if (!grown) return read_any;
                *buffer = grown;
                *capacity = next;
            }
            memcpy(*buffer + *length, chunk, keep);
            *length += keep;
            (*buffer)[*length] = '\0';
        }
    }
    return read_any;
}

static char* read_all_stream_windows(HANDLE pipe,
                                     char** inline_buffer,
                                     size_t* inline_length,
                                     size_t* inline_capacity,
                                     int* eof_flag,
                                     int64_t max_size,
                                     int64_t* out_len) {
    if (max_size <= 0) return NULL;
    size_t limit = (size_t)max_size;
    append_pipe_available(pipe, inline_buffer, inline_length, inline_capacity,
                          limit, eof_flag);
    size_t count = *inline_length < limit ? *inline_length : limit;
    char* result = (char*)malloc(count + 1);
    if (!result) return NULL;
    if (count) memcpy(result, *inline_buffer, count);
    result[count] = '\0';
    if (out_len) *out_len = (int64_t)count;
    free(*inline_buffer);
    *inline_buffer = NULL;
    *inline_length = 0;
    *inline_capacity = 0;
    return result;
}
#endif

/* ═══════════════════════════════════════════════════════════════════
 * Stdout / Stderr Read
 * ═══════════════════════════════════════════════════════════════════ */

/**
 * @brief Non-blocking read of up to @p buf_size bytes from the child's
 *        stdout pipe into @p buf.
 *
 * @return Number of bytes read, 0 if no data is currently available
 *         (EAGAIN), or -1 on a NULL/invalid argument, closed fd, or error.
 */
int64_t qllm_process_read_stdout(eshkol_subprocess_t* proc, char* buf, int64_t buf_size) {
    if (!process_handle_live(proc, "process-read-stdout") || !buf || buf_size <= 0) return -1;
#ifndef _WIN32
    if (proc->stdout_fd < 0) return -1;
    ssize_t n = read(proc->stdout_fd, buf, (size_t)buf_size);
    if (n < 0 && errno == EAGAIN) return 0; /* non-blocking: no data */
    return (int64_t)n;
#else
    return read_pipe_available(proc->stdout_read, buf, buf_size, &proc->stdout_eof);
#endif
}

/**
 * @brief Non-blocking read of up to @p buf_size bytes from the child's
 *        stderr pipe into @p buf.
 *
 * @return Number of bytes read, 0 if no data is currently available
 *         (EAGAIN), or -1 on a NULL/invalid argument, closed fd, or error.
 */
int64_t qllm_process_read_stderr(eshkol_subprocess_t* proc, char* buf, int64_t buf_size) {
    if (!process_handle_live(proc, "process-read-stderr") || !buf || buf_size <= 0) return -1;
#ifndef _WIN32
    if (proc->stderr_fd < 0) return -1;
    ssize_t n = read(proc->stderr_fd, buf, (size_t)buf_size);
    if (n < 0 && errno == EAGAIN) return 0;
    return (int64_t)n;
#else
    return read_pipe_available(proc->stderr_read, buf, buf_size, &proc->stderr_eof);
#endif
}

/* Read all available data. Returns whatever was drained during
 * qllm_process_wait plus any remainder still in the pipe. The buffer
 * is malloc'd for the caller to free; internal proc buffer is
 * zero'd after transfer so a second call returns empty string. */
/**
 * @brief Shared POSIX implementation behind qllm_process_read_all_stdout()
 *        and qllm_process_read_all_stderr(): return everything captured
 *        from @p fd so far, plus whatever remains in the pipe.
 *
 * First hands over the bytes already accumulated in `*inline_buf` (drained
 * by qllm_process_wait's drain loop), then, if the fd isn't at EOF, keeps
 * reading (briefly polling across EAGAIN) until EOF or @p max_size bytes
 * have been collected. The inline buffer is freed and reset afterward so a
 * second call on the same stream returns an empty string.
 *
 * @param fd          Pipe fd to read from (POSIX only; may be closed/-1).
 * @param inline_buf  In/out pointer to the proc's accumulated buffer.
 * @param inline_len  In/out length of `*inline_buf`.
 * @param inline_cap  In/out capacity of `*inline_buf`.
 * @param eof_flag    In/out EOF flag for this stream.
 * @param max_size    Maximum number of bytes to return.
 * @param out_len     Optional out-parameter receiving the returned length.
 * @return Newly malloc'd, NUL-terminated buffer (caller frees), or NULL on
 *         OOM or non-positive @p max_size. Always NULL on Windows.
 */
static char* read_all_stream_posix(int fd,
                                   char** inline_buf, size_t* inline_len, size_t* inline_cap,
                                   int* eof_flag,
                                   int64_t max_size, int64_t* out_len) {
#ifndef _WIN32
    if (max_size <= 0) return NULL;

    /* If the pipe fd was closed already (EOF detected during wait),
     * transfer the inline buffer and bail. */
    size_t cap = (size_t)max_size;
    char* buf = (char*)malloc(cap + 1);
    if (!buf) return NULL;
    size_t total = 0;

    /* Hand over what we already drained during wait. */
    if (*inline_buf && *inline_len) {
        size_t take = (*inline_len > cap) ? cap : *inline_len;
        memcpy(buf, *inline_buf, take);
        total = take;
    }

    /* Drain any remainder the child wrote after the last wait tick.
     * Pipe is already non-blocking (drain_proc_pipes set the flag).
     * We keep reading until EAGAIN or EOF so the child's final output
     * lands in the caller's buffer. */
    if (fd >= 0 && !*eof_flag && total < cap) {
        while (total < cap) {
            ssize_t n = read(fd, buf + total, cap - total);
            if (n > 0) { total += (size_t)n; continue; }
            if (n == 0) { *eof_flag = 1; break; }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                /* Child may still be flushing. Briefly poll so we don't
                 * return half its output. Cheap because the process has
                 * already been marked exited by this point in practice. */
                struct pollfd pf = { fd, POLLIN, 0 };
                int p = poll(&pf, 1, 100);
                if (p <= 0) break;
                continue;
            }
            break;
        }
    }

    buf[total] = '\0';
    if (out_len) *out_len = (int64_t)total;

    /* Reset the inline buffer so a second read_all call returns empty
     * (matches pre-fix semantics: "read EOF → subsequent reads empty"). */
    if (*inline_buf) {
        free(*inline_buf);
        *inline_buf = NULL;
        *inline_len = 0;
        *inline_cap = 0;
    }

    return buf;
#else
    (void)fd; (void)inline_buf; (void)inline_len; (void)inline_cap;
    (void)eof_flag; (void)max_size; (void)out_len;
    return NULL;
#endif
}

/**
 * @brief Return all stdout output captured for @p proc so far (accumulated
 *        during qllm_process_wait plus any pipe remainder), up to
 *        @p max_size bytes.
 *
 * @param out_len Optional out-parameter receiving the returned length.
 * @return Newly malloc'd, NUL-terminated buffer (caller frees via
 *         qllm_process_free_buffer), or NULL on NULL @p proc, OOM, or
 *         non-positive @p max_size. Always NULL on Windows.
 */
char* qllm_process_read_all_stdout(eshkol_subprocess_t* proc, int64_t max_size, int64_t* out_len) {
    if (!process_handle_live(proc, "process-read-all-stdout")) return NULL;
#ifndef _WIN32
    int64_t native_len = 0;
    char* result = read_all_stream_posix(proc->stdout_fd,
                                 &proc->stdout_buf, &proc->stdout_len, &proc->stdout_cap,
                                 &proc->stdout_eof,
                                 max_size, out_len ? out_len : &native_len);
    proc->last_stdout_read_len = result ? (size_t)(out_len ? *out_len : native_len) : 0;
    return result;
#else
    int64_t native_len = 0;
    char* result = read_all_stream_windows(proc->stdout_read,
                                   &proc->stdout_buf, &proc->stdout_len,
                                   &proc->stdout_cap, &proc->stdout_eof,
                                   max_size, out_len ? out_len : &native_len);
    proc->last_stdout_read_len = result ? (size_t)(out_len ? *out_len : native_len) : 0;
    return result;
#endif
}

/**
 * @brief Return all stderr output captured for @p proc so far (accumulated
 *        during qllm_process_wait plus any pipe remainder), up to
 *        @p max_size bytes.
 *
 * @param out_len Optional out-parameter receiving the returned length.
 * @return Newly malloc'd, NUL-terminated buffer (caller frees via
 *         qllm_process_free_buffer), or NULL on NULL @p proc, OOM, or
 *         non-positive @p max_size. Always NULL on Windows.
 */
char* qllm_process_read_all_stderr(eshkol_subprocess_t* proc, int64_t max_size, int64_t* out_len) {
    if (!process_handle_live(proc, "process-read-all-stderr")) return NULL;
#ifndef _WIN32
    int64_t native_len = 0;
    char* result = read_all_stream_posix(proc->stderr_fd,
                                 &proc->stderr_buf, &proc->stderr_len, &proc->stderr_cap,
                                 &proc->stderr_eof,
                                 max_size, out_len ? out_len : &native_len);
    proc->last_stderr_read_len = result ? (size_t)(out_len ? *out_len : native_len) : 0;
    return result;
#else
    int64_t native_len = 0;
    char* result = read_all_stream_windows(proc->stderr_read,
                                   &proc->stderr_buf, &proc->stderr_len,
                                   &proc->stderr_cap, &proc->stderr_eof,
                                   max_size, out_len ? out_len : &native_len);
    proc->last_stderr_read_len = result ? (size_t)(out_len ? *out_len : native_len) : 0;
    return result;
#endif
}

/**
 * @brief Return the byte count from the most recent stdout read-all call.
 *
 * The count is captured before the malloc-owned buffer crosses the FFI, so a
 * caller can copy embedded NUL bytes with a length-aware string primitive.
 */
int64_t qllm_process_last_stdout_read_length(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-last-stdout-read-length")) return -1;
    return (int64_t)proc->last_stdout_read_len;
}

/**
 * @brief Return the byte count from the most recent stderr read-all call.
 */
int64_t qllm_process_last_stderr_read_length(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-last-stderr-read-length")) return -1;
    return (int64_t)proc->last_stderr_read_len;
}

/* ═══════════════════════════════════════════════════════════════════
 * Pipe Draining (POSIX)
 *
 * Why: see eshkol_subprocess_t comment. qllm_process_wait MUST drain
 * stdout/stderr while the child is running or any non-trivial output
 * deadlocks the child on write. We attach a growable buffer to the
 * proc struct and opportunistically read into it whenever there's
 * data. The buffer is later returned by qllm_process_read_all_stdout
 * / read_all_stderr so callers see exactly what the child wrote.
 * ═══════════════════════════════════════════════════════════════════ */
#ifndef _WIN32
/* No-op SIGALRM handler. The *purpose* is solely to make delivery
 * interrupt a blocking syscall with EINTR rather than killing us (the
 * SIGALRM default). Defined at file scope so its address is usable
 * inside nested functions. */
/**
 * @brief No-op SIGALRM handler; installed only so signal delivery
 *        interrupts a blocking syscall with EINTR instead of terminating
 *        the process (SIGALRM's default disposition).
 *
 * @param sig Unused; present to match the sa_handler signature.
 */
static void eshkol_subprocess_alrm_noop(int sig) { (void)sig; }

/**
 * @brief Drain all currently-available bytes from non-blocking fd @p fd
 *        into the growable buffer described by @p buf/@p len/@p cap,
 *        stopping at EAGAIN, EOF, or a hard read error.
 *
 * Once @p len reaches @p max_bytes, continues reading (and discarding) so
 * the child is never blocked on a full pipe, without growing the buffer
 * further. Sets `*eof_flag` on EOF or a hard error.
 *
 * @param fd        Non-blocking pipe fd to read from.
 * @param buf       In/out pointer to the (possibly reallocated) buffer.
 * @param len       In/out number of valid bytes in `*buf`.
 * @param cap       In/out allocated capacity of `*buf`.
 * @param max_bytes Cap on retained bytes (0 means unlimited).
 * @param eof_flag  In/out EOF flag for this fd.
 * @return Nonzero if any bytes were read (retained or discarded) this
 *         call, 0 otherwise.
 */
static int drain_fd_nonblocking(int fd,
                                char** buf, size_t* len, size_t* cap,
                                size_t max_bytes,
                                int* eof_flag) {
    if (fd < 0 || *eof_flag) return 0;
    char tmp[4096];
    int got_any = 0;
    while (1) {
        if (max_bytes > 0 && *len >= max_bytes) {
            /* We've reached the caller's cap — drop extra bytes but
             * keep reading so the child isn't blocked. */
            ssize_t n = read(fd, tmp, sizeof(tmp));
            if (n > 0) { got_any = 1; continue; }
            if (n == 0) { *eof_flag = 1; break; }
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            break;
        }
        size_t room = (max_bytes > 0) ? (max_bytes - *len) : sizeof(tmp);
        if (room > sizeof(tmp)) room = sizeof(tmp);
        ssize_t n = read(fd, tmp, room);
        if (n > 0) {
            if (*len + (size_t)n + 1 > *cap) {
                size_t newcap = (*cap == 0) ? 4096 : (*cap * 2);
                while (newcap < *len + (size_t)n + 1) newcap *= 2;
                char* nb = (char*)realloc(*buf, newcap);
                if (!nb) break;
                *buf = nb;
                *cap = newcap;
            }
            memcpy(*buf + *len, tmp, (size_t)n);
            *len += (size_t)n;
            (*buf)[*len] = '\0';
            got_any = 1;
            continue;
        }
        if (n == 0) { *eof_flag = 1; break; }
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        /* Hard error — stop reading this fd. */
        *eof_flag = 1;
        break;
    }
    return got_any;
}

/* Fds are set O_NONBLOCK once at spawn time (see the spawn sites that set
 * `nonblock_set`); drain_proc_pipes therefore runs in the hot path without
 * any per-iteration fcntl() cost. The earlier version re-tested every
 * iteration which turned out to dominate the 20-call loop benchmark. */
/**
 * @brief Opportunistically drain both @p proc's stdout and stderr pipes
 *        (up to @p max_per_stream bytes each) into their accumulation
 *        buffers.
 *
 * Called repeatedly from qllm_process_wait's event loop so a chatty child
 * never blocks on a full pipe while the parent waits for it to exit.
 */
static void drain_proc_pipes(eshkol_subprocess_t* proc, size_t max_per_stream) {
    if (!proc) return;
    drain_fd_nonblocking(proc->stdout_fd,
                         &proc->stdout_buf, &proc->stdout_len, &proc->stdout_cap,
                         max_per_stream, &proc->stdout_eof);
    drain_fd_nonblocking(proc->stderr_fd,
                         &proc->stderr_buf, &proc->stderr_len, &proc->stderr_cap,
                         max_per_stream, &proc->stderr_eof);
}

/* Set both stdout/stderr pipe fds to O_NONBLOCK. Call once at spawn. */
/**
 * @brief Put @p proc's stdout and stderr pipe fds into O_NONBLOCK mode.
 *
 * Called once at spawn time so later drain/read paths never pay a
 * per-iteration fcntl() cost.
 */
static void set_pipes_nonblocking(eshkol_subprocess_t* proc) {
    if (!proc) return;
    for (int which = 0; which < 2; which++) {
        int fd = (which == 0) ? proc->stdout_fd : proc->stderr_fd;
        if (fd < 0) continue;
        int f = fcntl(fd, F_GETFL);
        if (f >= 0 && !(f & O_NONBLOCK)) {
            fcntl(fd, F_SETFL, f | O_NONBLOCK);
        }
    }
}

/* Re-enable blocking mode on a single fd. Used by the pthread drainer
 * so blocking `read()` can wait for bytes instead of spinning on
 * EAGAIN. The fd goes back to non-blocking after the drain thread
 * exits, so callers observing pipes post-wait still see the
 * non-blocking behaviour the older drain-in-wait path relied on. */
/**
 * @brief Re-enable blocking mode on @p fd.
 *
 * Used by the pthread drain path so a helper thread's read() can sleep
 * waiting for bytes instead of spinning on EAGAIN; the fd is expected to
 * go back to non-blocking afterward via set_pipes_nonblocking-style logic.
 */
static void set_fd_blocking(int fd) {
    if (fd < 0) return;
    int f = fcntl(fd, F_GETFL);
    if (f >= 0 && (f & O_NONBLOCK)) {
        fcntl(fd, F_SETFL, f & ~O_NONBLOCK);
    }
}

/* ─── Pthread drainer ───
 *
 * Canonical POSIX subprocess pattern (matches CPython's subprocess and
 * Go's os/exec): spawn one thread per pipe (stdout, stderr), each
 * doing blocking reads into a growable buffer until EOF. The parent's
 * main thread blocks in waitpid(). This eliminates every polling
 * artefact — no sigaction, no setitimer, no backoff loop, no
 * scheduler-latency roundoff — and lets trivial `/bin/echo hello`
 * complete in microseconds on top of the 2–3 ms fork+exec cost. */
typedef struct {
    int fd;
    char** buf;
    size_t* len;
    size_t* cap;
    size_t max_bytes;
    int* eof_flag;
} drain_thread_arg_t;

/**
 * @brief Pthread entry point that blockingly reads from one pipe fd into
 *        a growable buffer until EOF, for the Linux/non-kqueue fallback
 *        drain path of qllm_process_wait.
 *
 * @p vp is a drain_thread_arg_t*. Sets the fd to blocking mode first, then
 * loops on read(), growing `*buf` as needed (dropping bytes past
 * `max_bytes` once reached) until read() returns 0 (EOF) or a non-EINTR
 * error, setting `*eof_flag` accordingly.
 *
 * @return Always NULL.
 */
static void* drain_thread_fn(void* vp) {
    drain_thread_arg_t* a = (drain_thread_arg_t*)vp;
    if (!a || a->fd < 0) return NULL;
    /* Blocking reads so the thread sleeps on the pipe instead of
     * spinning. When the child closes its write end (exit, close,
     * exec failure), read() returns 0 and the thread exits. */
    set_fd_blocking(a->fd);
    char tmp[16384];
    while (1) {
        ssize_t n = read(a->fd, tmp, sizeof(tmp));
        if (n > 0) {
            if (a->max_bytes > 0 && *a->len >= a->max_bytes) {
                /* Cap reached — keep reading so the child doesn't
                 * stall, but drop bytes past the cap. */
                continue;
            }
            size_t take = (size_t)n;
            if (a->max_bytes > 0 && *a->len + take > a->max_bytes) {
                take = a->max_bytes - *a->len;
            }
            if (*a->len + take + 1 > *a->cap) {
                size_t newcap = (*a->cap == 0) ? 4096 : (*a->cap * 2);
                while (newcap < *a->len + take + 1) newcap *= 2;
                char* nb = (char*)realloc(*a->buf, newcap);
                if (!nb) continue;
                *a->buf = nb;
                *a->cap = newcap;
            }
            memcpy(*a->buf + *a->len, tmp, take);
            *a->len += take;
            (*a->buf)[*a->len] = '\0';
            continue;
        }
        if (n == 0) { *a->eof_flag = 1; break; }
        if (errno == EINTR) continue;
        /* Hard error — mark EOF and stop. */
        *a->eof_flag = 1;
        break;
    }
    return NULL;
}
#endif /* !_WIN32 */

/* ═══════════════════════════════════════════════════════════════════
 * Process Status
 * ═══════════════════════════════════════════════════════════════════ */

/**
 * @brief Non-blocking check of whether @p proc's child has exited, updating
 *        `proc->exited` / `proc->exit_code` if so.
 *
 * Uses waitpid(..., WNOHANG) on POSIX and GetExitCodeProcess on Windows.
 * No-op if @p proc is NULL or already marked exited.
 */
static void check_exit_status(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-status") || proc->exited) return;
#ifndef _WIN32
    int status;
    pid_t result = waitpid((pid_t)proc->pid, &status, WNOHANG);
    if (result == proc->pid) {
        proc->exited = 1;
        if (WIFEXITED(status)) {
            proc->exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            proc->exit_code = 128 + WTERMSIG(status);
        }
        eshkol_spawn_slot_release(proc);
    }
#else
    DWORD code;
    if (GetExitCodeProcess(proc->hProcess, &code) && code != STILL_ACTIVE) {
        proc->exited = 1;
        proc->exit_code = (int)code;
        eshkol_spawn_slot_release(proc);
    }
#endif
}

/* Contract (matches lib/agent/subprocess.esk:process-wait docstring):
 *   return 0  — child exited (caller uses qllm_process_exit_code to read code)
 *   return 1  — timeout hit before child exited
 *   return -1 — error (null proc, waitpid failure)
 *
 * Previously this function returned `proc->exit_code` on exit, so the
 * common case of a child exiting with status 1 (bad-proof, test-failure,
 * etc.) collided with the "timeout" sentinel `1` that run-command-capture
 * checks — every legitimate non-zero exit was reported as a 124 timeout
 * to callers. Noesis v5 audit BUG A (2026-04-19).
 *
 * This implementation ALSO drains stdout/stderr pipes while waiting so a
 * chatty child (> ~64 KB output) doesn't deadlock blocking on write.
 */
/**
 * @brief Wait for @p proc's child to exit, up to @p timeout_ms
 *        milliseconds, while draining its stdout/stderr pipes so a chatty
 *        child never deadlocks on a full pipe.
 *
 * On macOS/FreeBSD, uses a single kqueue with EVFILT_PROC (NOTE_EXIT) and
 * EVFILT_READ on both pipes so one syscall wakes on exit or new output. On
 * other POSIX platforms, falls back to one blocking-read pthread per pipe
 * (drain_thread_fn) alongside a SIGALRM-based waitpid timeout. On Windows,
 * uses WaitForSingleObject.
 *
 * @param timeout_ms Milliseconds to wait, or a negative value to block
 *                   indefinitely.
 * @return 0 if the child exited (read the code via
 *         qllm_process_exit_code), 1 if @p timeout_ms elapsed first, or -1
 *         on error (NULL @p proc, waitpid failure, kqueue setup failure).
 */
int32_t qllm_process_wait(eshkol_subprocess_t* proc, int32_t timeout_ms) {
    if (!process_handle_live(proc, "process-wait")) return -1;
    if (proc->exited) return 0;
#ifndef _WIN32
    /* Per-stream byte cap. 16 MB is well above any reasonable tool
     * output; past this the drain loop keeps reading but drops
     * bytes so the child doesn't stall on a full pipe. */
    const size_t drain_cap = 16UL * 1024UL * 1024UL;

    /* Previously this path spawned two drain threads per call
     * (pthread_create + pthread_join × 2) and armed SIGALRM. Inside
     * a large host process (eshkol-run holds LLVM + MLIR + a worker
     * pool), those pthread_create / join syscalls cost 5-10 ms per
     * pair — a tight C test with the same code hits 2.5 ms, so the
     * overhead was entirely thread setup + signal-handler
     * bookkeeping, not fork+exec. The canonical pattern for this
     * shape is kqueue/epoll on the child's pid + pipe fds:
     *
     *   macOS: EVFILT_PROC NOTE_EXIT on the child pid, joined with
     *          EVFILT_READ on stdout_fd and stderr_fd, all waited
     *          via one kevent() call.
     *   Linux: pidfd_open + poll() on pidfd + stdout_fd + stderr_fd.
     *
     * Neither needs a helper thread. The parent blocks on one
     * syscall, wakes up on any of: child exit, stdout data,
     * stderr data. Drain readable fds immediately and loop. When
     * the PROC event fires, child has exited; final drain + exit.
     * Timeout is expressed directly in the kevent/poll timeout —
     * no sigaction / setitimer round-trip.
     *
     * On macOS, kqueue with EVFILT_PROC is the right primitive. On
     * Linux we fall back to signalfd(SIGCHLD) + poll since pidfd
     * only arrived in 5.3. */
    int result = 1; /* default: timed out */
    int status;
    pid_t r;

#if defined(__APPLE__) || defined(__FreeBSD__)
    int kq = kqueue();
    if (kq < 0) {
        /* kqueue() exhausted — fall back to a simple blocking
         * waitpid. Pipe drainage is skipped; caller gets correct
         * exit code but may deadlock on a chatty child. Rare enough
         * (EMFILE/ENOMEM) that a single log line is fine. */
        do { r = waitpid((pid_t)proc->pid, &status, 0); }
        while (r < 0 && errno == EINTR);
        if (r == proc->pid) {
            proc->exited = 1;
            if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
            else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
            return 0;
        }
        return -1;
    }

    struct kevent evs[3];
    int nev = 0;
    EV_SET(&evs[nev++], proc->pid, EVFILT_PROC, EV_ADD | EV_ENABLE | EV_ONESHOT,
           NOTE_EXIT, 0, NULL);
    if (proc->stdout_fd >= 0 && !proc->stdout_eof) {
        EV_SET(&evs[nev++], proc->stdout_fd, EVFILT_READ, EV_ADD | EV_ENABLE,
               0, 0, NULL);
    }
    if (proc->stderr_fd >= 0 && !proc->stderr_eof) {
        EV_SET(&evs[nev++], proc->stderr_fd, EVFILT_READ, EV_ADD | EV_ENABLE,
               0, 0, NULL);
    }
    kevent(kq, evs, nev, NULL, 0, NULL);

    /* Race guard: the child may have already exited between spawn/kill and
     * the EVFILT_PROC registration above (common after process-kill, and
     * under load for any short-lived child). On macOS a NOTE_EXIT that fired
     * before the filter was added is never delivered, so the kevent() loop
     * below would block until timeout and spuriously report "timed out" for a
     * process that is already dead. Probe once with WNOHANG immediately after
     * registration; if the child is already a zombie, drain, reap, and report
     * exited. Any exit strictly after this probe is still caught by kevent
     * (the filter was registered before the probe), so there is no gap. */
    r = waitpid((pid_t)proc->pid, &status, WNOHANG);
    if (r == proc->pid) {
        drain_proc_pipes(proc, drain_cap);
        proc->exited = 1;
        if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
        close(kq);
        return 0;
    }

    struct timespec* tmo_ptr = NULL;
    struct timespec tmo;
    if (timeout_ms >= 0) {
        tmo.tv_sec = timeout_ms / 1000;
        tmo.tv_nsec = (timeout_ms % 1000) * 1000 * 1000L;
        tmo_ptr = &tmo;
    }

    struct kevent fired[3];
    while (1) {
        int n = kevent(kq, NULL, 0, fired, 3, tmo_ptr);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            /* Timeout (or spurious wake with nothing ready). Before declaring
             * a timeout, re-check with WNOHANG in case a NOTE_EXIT was lost
             * (e.g. the child exited in the narrow window around registration
             * on a loaded machine). If it is actually dead, report exited. */
            r = waitpid((pid_t)proc->pid, &status, WNOHANG);
            if (r == proc->pid) {
                drain_proc_pipes(proc, drain_cap);
                proc->exited = 1;
                if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
                else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
                result = 0;
                break;
            }
            /* Final drain so caller sees what the child had already written. */
            drain_proc_pipes(proc, drain_cap);
            result = 1;
            break;
        }
        int got_exit = 0;
        for (int i = 0; i < n; i++) {
            if (fired[i].filter == EVFILT_READ) {
                drain_proc_pipes(proc, drain_cap);
            } else if (fired[i].filter == EVFILT_PROC) {
                got_exit = 1;
            }
        }
        if (got_exit) {
            /* Child exited. Collect status (blocking is fine — it's
             * already dead) and do one final drain so any bytes the
             * child wrote between the last kevent and the exit are
             * captured. */
            drain_proc_pipes(proc, drain_cap);
            do { r = waitpid((pid_t)proc->pid, &status, 0); }
            while (r < 0 && errno == EINTR);
            if (r == proc->pid) {
                proc->exited = 1;
                if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
                else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
                result = 0;
            } else {
                result = -1;
            }
            break;
        }
    }
    close(kq);
#else  /* Linux / others — fall back to the previous pthread-drain
        * path. pidfd would be cleaner but requires kernel ≥ 5.3. */
    pthread_t out_tid = 0, err_tid = 0;
    drain_thread_arg_t out_arg = {
        proc->stdout_fd,
        &proc->stdout_buf, &proc->stdout_len, &proc->stdout_cap,
        drain_cap, &proc->stdout_eof
    };
    drain_thread_arg_t err_arg = {
        proc->stderr_fd,
        &proc->stderr_buf, &proc->stderr_len, &proc->stderr_cap,
        drain_cap, &proc->stderr_eof
    };
    int out_launched = 0, err_launched = 0;
    if (proc->stdout_fd >= 0 && !proc->stdout_eof) {
        if (pthread_create(&out_tid, NULL, drain_thread_fn, &out_arg) == 0) {
            out_launched = 1;
        }
    }
    if (proc->stderr_fd >= 0 && !proc->stderr_eof) {
        if (pthread_create(&err_tid, NULL, drain_thread_fn, &err_arg) == 0) {
            err_launched = 1;
        }
    }

    if (timeout_ms < 0) {
        do { r = waitpid((pid_t)proc->pid, &status, 0); }
        while (r < 0 && errno == EINTR);
        if (r == proc->pid) {
            proc->exited = 1;
            if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
            else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
            result = 0;
        } else {
            result = -1;
        }
    } else {
        struct sigaction old_sa, new_sa;
        memset(&new_sa, 0, sizeof(new_sa));
        new_sa.sa_handler = eshkol_subprocess_alrm_noop;
        sigaction(SIGALRM, &new_sa, &old_sa);

        struct itimerval old_it, new_it;
        memset(&new_it, 0, sizeof(new_it));
        new_it.it_value.tv_sec = timeout_ms / 1000;
        new_it.it_value.tv_usec = (timeout_ms % 1000) * 1000;
        setitimer(ITIMER_REAL, &new_it, &old_it);

        r = waitpid((pid_t)proc->pid, &status, 0);

        memset(&new_it, 0, sizeof(new_it));
        setitimer(ITIMER_REAL, &new_it, NULL);
        setitimer(ITIMER_REAL, &old_it, NULL);
        sigaction(SIGALRM, &old_sa, NULL);

        if (r == proc->pid) {
            proc->exited = 1;
            if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
            else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
            result = 0;
        } else {
            result = 1;
        }
    }

    if (result == 1) {
        if (proc->stdout_fd >= 0) { close(proc->stdout_fd); proc->stdout_fd = -1; }
        if (proc->stderr_fd >= 0) { close(proc->stderr_fd); proc->stderr_fd = -1; }
    }
    if (out_launched) pthread_join(out_tid, NULL);
    if (err_launched) pthread_join(err_tid, NULL);
#endif
    return result;
#else
    const size_t drain_cap = 16UL * 1024UL * 1024UL;
    ULONGLONG start = GetTickCount64();
    for (;;) {
        append_pipe_available(proc->stdout_read, &proc->stdout_buf,
                              &proc->stdout_len, &proc->stdout_cap,
                              drain_cap, &proc->stdout_eof);
        append_pipe_available(proc->stderr_read, &proc->stderr_buf,
                              &proc->stderr_len, &proc->stderr_cap,
                              drain_cap, &proc->stderr_eof);
        check_exit_status(proc);
        if (proc->exited) {
            /* A final drain captures bytes written immediately before exit. */
            for (int i = 0; i < 4; ++i) {
                int out = append_pipe_available(proc->stdout_read, &proc->stdout_buf,
                                                &proc->stdout_len, &proc->stdout_cap,
                                                drain_cap, &proc->stdout_eof);
                int err = append_pipe_available(proc->stderr_read, &proc->stderr_buf,
                                                &proc->stderr_len, &proc->stderr_cap,
                                                drain_cap, &proc->stderr_eof);
                if (!out && !err) break;
            }
            return 0;
        }
        DWORD slice = 10;
        if (timeout_ms >= 0) {
            ULONGLONG elapsed = GetTickCount64() - start;
            if (elapsed >= (ULONGLONG)timeout_ms) return 1;
            ULONGLONG remaining = (ULONGLONG)timeout_ms - elapsed;
            if (remaining < slice) slice = (DWORD)remaining;
        }
        DWORD res = WaitForSingleObject(proc->hProcess, slice);
        if (res == WAIT_FAILED) return -1;
    }
#endif
}

/**
 * @brief Report whether @p proc's child is still running.
 *
 * Refreshes exit status via check_exit_status() first.
 * @return 1 if still running (or @p proc has no recorded exit yet), 0 if
 *         it has exited or @p proc is NULL.
 */
int32_t qllm_process_running(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-running")) return 0;
    check_exit_status(proc);
    return !proc->exited;
}

/**
 * @brief Return @p proc's child exit code, refreshing exit status first.
 *
 * @return The child's exit code (128+signal if it was signaled), -1 if
 *         @p proc is NULL, or the still-pending sentinel if it hasn't
 *         exited yet.
 */
int32_t qllm_process_exit_code(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-exit-code")) return -1;
    check_exit_status(proc);
    return proc->exit_code;
}

/* ═══════════════════════════════════════════════════════════════════
 * Process Kill / Destroy
 * ═══════════════════════════════════════════════════════════════════ */

/**
 * @brief Send @p signal to @p proc's child process.
 *
 * On POSIX this is kill((pid_t)proc->pid, signal); on Windows @p signal is
 * ignored and TerminateProcess is used unconditionally. No-op if @p proc
 * is NULL.
 */
void qllm_process_kill(eshkol_subprocess_t* proc, int32_t signal) {
    if (!process_handle_live(proc, "process-kill")) return;
#ifndef _WIN32
    kill((pid_t)proc->pid, signal);
#else
    if (signal == SIGINT || signal == SIGTERM) {
        if (!GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, (DWORD)proc->pid)) {
            TerminateProcess(proc->hProcess, (UINT)(128 + signal));
        }
    } else {
        TerminateProcess(proc->hProcess, (UINT)(signal > 0 ? 128 + signal : 1));
    }
#endif
}

/* Real OS process identity. Returns 0 for a NULL handle so the caller
 * can distinguish "not spawned / already destroyed" from a real PID
 * (live OS PIDs are always > 0). On Windows this is dwProcessId, on
 * POSIX the pid_t from fork()/posix_spawn() — both fit in int64_t.
 *
 * Why this exists: the agent needs PID for (a) building child-aware
 * trace IDs, (b) external observability (pgrep, top), (c) correlation
 * across log streams, and (d) emitting WARN if a stale handle outlives
 * its OS process. Without an accessor, callers were either parsing
 * the proc handle pointer (meaningless) or rolling a synthetic ID. */
/**
 * @brief Return the OS process identity (PID / dwProcessId) of @p proc's
 *        child.
 *
 * Exists so callers can build child-aware trace IDs, support external
 * observability (pgrep, top), correlate log streams, and detect a stale
 * handle whose OS process has already gone away.
 *
 * @return The child's PID (always > 0 for a live OS process), or 0 if
 *         @p proc is NULL.
 */
int64_t qllm_process_pid(eshkol_subprocess_t* proc) {
    if (!process_handle_live(proc, "process-pid")) return 0;
    return proc->pid;
}

int32_t qllm_process_stdout_fd(eshkol_subprocess_t* proc) {
    return proc ? proc->stdout_fd : -1;
}

int32_t qllm_process_stderr_fd(eshkol_subprocess_t* proc) {
    return proc ? proc->stderr_fd : -1;
}

/**
 * @brief Tear down @p proc: terminate the child if still running, close
 *        all pipe fds/handles, free accumulated drain buffers, and free
 *        the handle itself.
 *
 * On POSIX, a still-running child is first sent SIGTERM and given up to
 * ~500ms (50 * 10ms polls) to exit gracefully before SIGKILL is used to
 * force it. On Windows, a still-active process is terminated via
 * TerminateProcess with a 5-second wait. process-destroy is a hard cleanup
 * boundary; callers wanting a graceful shutdown should signal/wait
 * explicitly beforehand. No-op if @p proc is NULL.
 */
void qllm_process_destroy(eshkol_subprocess_t* proc) {
    if (!proc) {
        fprintf(stderr, "process-destroy: invalid NULL process handle\n");
        return;
    }
    if (proc->magic != ESHKOL_PROCESS_HANDLE_MAGIC) {
        fprintf(stderr, "process-destroy: invalid process handle\n");
        return;
    }
    if (proc->closed) {
        fprintf(stderr, "process-destroy: process handle is already closed\n");
        return;
    }
#ifndef _WIN32
    check_exit_status(proc);
    if (!proc->exited && proc->pid > 0) {
        int status = 0;
        pid_t r;

        /* process-destroy is a cleanup boundary: callers that still need
         * graceful shutdown should signal/wait explicitly before destroying
         * the handle. Here we first give SIGTERM a short chance, then force
         * SIGKILL so the native handle cannot orphan a live child. */
        (void)kill((pid_t)proc->pid, SIGTERM);
        for (int i = 0; i < 50; i++) {
            r = waitpid((pid_t)proc->pid, &status, WNOHANG);
            if (r == proc->pid) {
                proc->exited = 1;
                if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
                else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
                break;
            }
            if (r < 0 && errno != EINTR) {
                proc->exited = 1;
                break;
            }
            const struct timespec ts = {0, 10 * 1000 * 1000};
            nanosleep(&ts, NULL);
        }
        if (!proc->exited) {
            (void)kill((pid_t)proc->pid, SIGKILL);
            do { r = waitpid((pid_t)proc->pid, &status, 0); }
            while (r < 0 && errno == EINTR);
            if (r == proc->pid) {
                proc->exited = 1;
                if (WIFEXITED(status)) proc->exit_code = WEXITSTATUS(status);
                else if (WIFSIGNALED(status)) proc->exit_code = 128 + WTERMSIG(status);
            }
        }
    }
    if (proc->stdin_fd >= 0) close(proc->stdin_fd);
    if (proc->stdout_fd >= 0) close(proc->stdout_fd);
    if (proc->stderr_fd >= 0) close(proc->stderr_fd);
    /* Free any pipe-drain buffers that the wait loop accumulated but the
     * caller never asked for (read_all_* would have transferred them). */
    if (proc->stdout_buf) free(proc->stdout_buf);
    if (proc->stderr_buf) free(proc->stderr_buf);
#else
    check_exit_status(proc);
    if (proc->hProcess && !proc->exited) {
        DWORD code = 0;
        if (GetExitCodeProcess(proc->hProcess, &code) && code == STILL_ACTIVE) {
            TerminateProcess(proc->hProcess, 1);
            WaitForSingleObject(proc->hProcess, 5000);
        }
        check_exit_status(proc);
    }
    if (proc->stdin_write) CloseHandle(proc->stdin_write);
    if (proc->stdout_read) CloseHandle(proc->stdout_read);
    if (proc->stderr_read) CloseHandle(proc->stderr_read);
    if (proc->hProcess) CloseHandle(proc->hProcess);
    if (proc->stdin_fd >= 0) _close(proc->stdin_fd);
    if (proc->stdout_fd >= 0) _close(proc->stdout_fd);
    if (proc->stderr_fd >= 0) _close(proc->stderr_fd);
    if (proc->hJob) CloseHandle(proc->hJob);
    if (proc->stdout_buf) free(proc->stdout_buf);
    if (proc->stderr_buf) free(proc->stderr_buf);
#endif
    eshkol_spawn_slot_release(proc);
    proc->pid = 0;
    proc->closed = 1;
}

/* Scoped streaming shares the launcher above, but never starts its capture
 * readers. A managed owner and one exclusive lease cover both output pipes. */
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
#include <limits.h>

typedef struct process_stream_record {
    eshkol_handle_id_t id;
    uint64_t lease;
    int64_t loop;
    eshkol_subprocess_t* proc;
    int out_registered, err_registered, loop_retained;
    int closed, terminal, close_error, exit_reported;
    int cancel_requested, term_sent, kill_sent;
    int cancel_clock_started, cancel_grace_ms;
    int64_t kill_deadline;
    int exit_code;
    struct process_stream_record* next;
} process_stream_record;

/* PROCESS and socket owners share one public identity domain. This pointer
 * borrows the process-wide registry; stream shutdown never destroys it. */
static eshkol_handle_registry_t* stream_registry;
#define PROCESS_STREAM_TAG UINT32_C(1)
static process_stream_record* stream_records;
static size_t stream_record_count;
static pthread_mutex_t stream_owner_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_t stream_owner;
static int stream_owner_set, stream_shutdown;

static int stream_thread(void) {
    int result = 0;
    pthread_mutex_lock(&stream_owner_mutex);
    if (!stream_owner_set) {
        stream_owner = pthread_self();
        stream_owner_set = 1;
    }
    if (stream_owner_set && !pthread_equal(stream_owner, pthread_self()))
        result = ESHKOL_PROCESS_STREAM_ETHREAD;
    pthread_mutex_unlock(&stream_owner_mutex);
    return result;
}

static int stream_authorized(void) {
    return eshkol_capability_runtime_allows &&
           eshkol_capability_runtime_allows("subprocess");
}

static int64_t stream_now(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return -1;
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static process_stream_record* stream_find(int64_t id) {
    if (id <= 0) return NULL;
    for (process_stream_record* r = stream_records; r; r = r->next) {
        if (r->id != (uint64_t)id) continue;
        /* Terminal cleanup records outlive the retired registry identity. */
        if (r->terminal) return r;
        eshkol_handle_kind_t kind;
        uint32_t tag;
        if (!stream_registry || eshkol_handle_get_kind(stream_registry, r->id,
                &kind, &tag) != ESHKOL_HANDLE_OK ||
            kind != ESHKOL_HANDLE_KIND_PROCESS || tag != PROCESS_STREAM_TAG)
            return NULL;
        return r;
    }
    return NULL;
}

static int stream_reap(process_stream_record* r) {
    if (!r->proc || r->proc->exited) return 0;
    errno = 0;
    check_exit_status(r->proc);
    return !r->proc->exited && errno && errno != EINTR
        ? ESHKOL_PROCESS_STREAM_ESYSTEM : 0;
}

static int stream_signal(process_stream_record* r, int sig) {
    if (kill((pid_t)r->proc->pid, sig) == 0 || errno == ESRCH) return 0;
    return ESHKOL_PROCESS_STREAM_ESYSTEM;
}

static int stream_advance(process_stream_record* r) {
    int result = stream_reap(r);
    if (result || !r->proc || r->proc->exited || !r->cancel_requested)
        return result;
    if (!r->term_sent) {
        result = stream_signal(r, SIGTERM);
        if (result) return result;
        r->term_sent = 1;
    }
    int64_t now = stream_now();
    if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    if (!r->cancel_clock_started) {
        r->kill_deadline = now + r->cancel_grace_ms;
        r->cancel_clock_started = 1;
    }
    if (!r->kill_sent && now >= r->kill_deadline) {
        result = stream_signal(r, SIGKILL);
        if (result) return result;
        r->kill_sent = 1;
    }
    return stream_reap(r);
}

static int stream_request_cancel(process_stream_record* r, int32_t grace_ms) {
    if (!r->cancel_requested) {
        /* Retain intent even if obtaining the deadline fails. Cleanup retries
         * initialize it once a monotonic reading is available. */
        r->cancel_requested = 1;
        r->cancel_grace_ms = grace_ms;
    }
    return stream_advance(r);
}

static void stream_close_fd(int* fd, process_stream_record* r) {
    if (*fd < 0) return;
    int value = *fd;
    *fd = -1;
    /* close(EINTR) has an uncertain close state; do not close a reused fd. */
    if (close(value) != 0) r->close_error = 1;
}

static int stream_remove_watch(eshkol_event_loop_t* loop, int fd, int* registered) {
    if (!*registered) return 0;
    if (!loop) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    int rc = eshkol_event_loop_remove(loop, fd);
    if (rc != ESHKOL_EVENT_LOOP_OK && rc != ESHKOL_EVENT_LOOP_ENOENT)
        return ESHKOL_PROCESS_STREAM_ESYSTEM;
    *registered = 0;
    return 0;
}

static int stream_detach(process_stream_record* r) {
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(r->loop);
    int out = stream_remove_watch(loop, r->proc ? r->proc->stdout_fd : -1,
                                  &r->out_registered);
    int err = stream_remove_watch(loop, r->proc ? r->proc->stderr_fd : -1,
                                  &r->err_registered);
    /* A failed removal leaves the kernel registration and its descriptor owned.
     * Keep the loop pin and lifetime lease until a later cleanup attempt succeeds. */
    if (out || err) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    if (r->proc) {
        stream_close_fd(&r->proc->stdin_fd, r);
        stream_close_fd(&r->proc->stdout_fd, r);
        stream_close_fd(&r->proc->stderr_fd, r);
    }
    if (r->loop_retained) {
        if (eshkol_event_loop_release_handle(r->loop) != 0)
            return ESHKOL_PROCESS_STREAM_ESYSTEM;
        r->loop_retained = 0;
    }
    if (r->lease) {
        if (eshkol_handle_release(stream_registry, r->id, r->lease) != 0)
            return ESHKOL_PROCESS_STREAM_ESYSTEM;
        r->lease = 0;
    }
    return 0;
}

static int stream_owner_close(eshkol_handle_kind_t kind, uintptr_t native,
                              void* unused) {
    (void)unused;
    process_stream_record* r = (process_stream_record*)native;
    if (kind != ESHKOL_HANDLE_KIND_PROCESS ||
        (r->proc && !r->proc->exited)) return -1;
    if (r->proc) {
        r->exit_code = r->proc->exit_code;
        qllm_process_destroy(r->proc);
        free(r->proc); /* Safe mode exposes only the registry identity. */
        r->proc = NULL;
    }
    return 0;
}

static int stream_finish(process_stream_record* r) {
    if (r->terminal)
        return r->close_error ? ESHKOL_PROCESS_STREAM_ESYSTEM : 0;
    /* Progress cancellation/reaping even when detaching a watch must retry. */
    int rc = stream_advance(r);
    int detached = r->closed ? stream_detach(r) : 0;
    if (rc) return rc;
    if (detached) return detached;
    if (r->proc && !r->proc->exited) return ESHKOL_PROCESS_STREAM_PENDING;
    if (r->lease) return ESHKOL_PROCESS_STREAM_EBUSY;
    /* Only a confirmed reap permits the registry's terminal close callback. */
    int closed = eshkol_handle_close(stream_registry, r->id);
    if (closed != ESHKOL_HANDLE_OK && closed != ESHKOL_HANDLE_ECLOSE)
        return ESHKOL_PROCESS_STREAM_ESYSTEM;
    if (closed == ESHKOL_HANDLE_ECLOSE) r->close_error = 1;
    r->terminal = 1;
    return r->close_error ? ESHKOL_PROCESS_STREAM_ESYSTEM : 0;
}

static void stream_forget(process_stream_record* r) {
    process_stream_record** entry = &stream_records;
    while (*entry && *entry != r) entry = &(*entry)->next;
    if (*entry) {
        *entry = r->next;
        --stream_record_count;
        free(r);
    }
}

static int stream_managed_loop(int64_t handle, eshkol_event_loop_t* loop) {
    int managed = 0;
    for (process_stream_record* r = stream_records; r; r = r->next) {
        if (r->loop == handle) {
            if (r->out_registered && !eshkol_event_loop_registration_matches(
                    loop, r->proc->stdout_fd, ESHKOL_EVENT_READ, r->id)) return 0;
            if (r->err_registered && !eshkol_event_loop_registration_matches(
                    loop, r->proc->stderr_fd, ESHKOL_EVENT_READ, r->id)) return 0;
            managed += r->out_registered + r->err_registered;
        }
    }
    /* Common socket waits also own registrations on a caller's loop. Validate
     * those independently, while preserving rejection of unmanaged watches. */
    int shared = eshkol_resource_managed_registration_count(handle);
    return shared >= 0 && eshkol_event_loop_count(loop) == managed + shared;
}

static int stream_wait_step(eshkol_event_loop_t* loop, int64_t deadline) {
    int64_t now = stream_now();
    if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    int64_t remaining = deadline - now;
    int delay = remaining > 10 ? 10 : remaining > 0 ? (int)remaining : 0;
    const eshkol_event_t* events;
    int count;
    return eshkol_event_loop_poll(loop, delay, &events, &count) == 0
        ? 0 : ESHKOL_PROCESS_STREAM_ESYSTEM;
}

int64_t eshkol_process_stream_open(int64_t handle, const char* argv,
                                   const char* cwd, const char* env) {
    if (!argv || !*argv || handle <= 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    if (!stream_authorized()) return ESHKOL_PROCESS_STREAM_EDENIED;
    int rc = stream_thread();
    if (rc) return rc;
    if (stream_shutdown) return ESHKOL_PROCESS_STREAM_EBUSY;
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(handle);
    if (!loop) return ESHKOL_PROCESS_STREAM_EINVAL;
    if (!stream_managed_loop(handle, loop)) return ESHKOL_PROCESS_STREAM_EBUSY;
    if (stream_record_count >= eshkol_spawn_limit()) return ESHKOL_PROCESS_STREAM_ELIMIT;
    if (!stream_registry) stream_registry = eshkol_resource_registry();
    if (!stream_registry) return ESHKOL_PROCESS_STREAM_ELIMIT;
    process_stream_record* r = (process_stream_record*)calloc(1, sizeof(*r));
    if (!r) return ESHKOL_PROCESS_STREAM_ELIMIT;
    r->loop = handle;
    r->exit_code = ESHKOL_PROCESS_STREAM_WOULD_BLOCK;
    if (eshkol_event_loop_retain_handle(handle) != 0) { free(r); return ESHKOL_PROCESS_STREAM_EINVAL; }
    r->loop_retained = 1;
    int64_t adopted = eshkol_resource_adopt(ESHKOL_HANDLE_KIND_PROCESS,
        PROCESS_STREAM_TAG, (uintptr_t)r, stream_owner_close, NULL);
    if (adopted <= 0) {
        eshkol_event_loop_release_handle(handle); free(r);
        return ESHKOL_PROCESS_STREAM_ELIMIT;
    }
    r->id = (eshkol_handle_id_t)adopted;
    r->next = stream_records;
    stream_records = r;
    ++stream_record_count;
    uintptr_t native;
    /* Some existing FFI i64 results pass through binary64 numeric boxing. */
    if (r->id > UINT64_C(9007199254740991) || eshkol_handle_borrow(stream_registry, r->id,
                                                &native, &r->lease) != 0) {
        r->closed = 1; stream_detach(r); stream_finish(r);
        if (r->terminal) stream_forget(r);
        return ESHKOL_PROCESS_STREAM_ELIMIT;
    }
    r->proc = qllm_process_spawn_argv_flags_impl(argv, cwd,
                                                ESHKOL_SPAWN_STDIN_NULL, env);
    if (!r->proc) {
        r->closed = 1; stream_detach(r); stream_finish(r);
        if (r->terminal) stream_forget(r);
        return ESHKOL_PROCESS_STREAM_ESYSTEM;
    }
    int descriptors[2] = {r->proc->stdout_fd, r->proc->stderr_fd};
    rc = 0;
    for (int i = 0; i < 2; ++i) {
        int flags = fcntl(descriptors[i], F_GETFL);
        int fdflags = fcntl(descriptors[i], F_GETFD);
        if (flags < 0 || fdflags < 0 ||
            fcntl(descriptors[i], F_SETFL, flags | O_NONBLOCK) < 0 ||
            fcntl(descriptors[i], F_SETFD, fdflags | FD_CLOEXEC) < 0) {
            rc = ESHKOL_PROCESS_STREAM_ESYSTEM; break;
        }
        int added = eshkol_event_loop_add(loop, descriptors[i], ESHKOL_EVENT_READ, r->id);
        if (added != 0) {
            rc = added == ESHKOL_EVENT_LOOP_EFULL ? ESHKOL_PROCESS_STREAM_ELIMIT
                                                : ESHKOL_PROCESS_STREAM_ESYSTEM;
            break;
        }
        if (i == 0) r->out_registered = 1; else r->err_registered = 1;
    }
    if (rc) {
        /* Record already roots ownership; failed registration cannot orphan it. */
        eshkol_process_stream_close((int64_t)r->id, 0, 0);
        if (r->terminal) stream_forget(r);
        return rc;
    }
    return (int64_t)r->id;
}

int64_t eshkol_process_stream_read(int64_t id, int32_t which,
                                   void* buffer, int64_t capacity) {
    int rc = stream_thread();
    if (rc) return rc;
    if (!stream_authorized()) return ESHKOL_PROCESS_STREAM_EDENIED;
    process_stream_record* r = stream_find(id);
    if (!r || r->closed || !buffer || capacity <= 0 || capacity > INT32_MAX ||
        (which != ESHKOL_PROCESS_STREAM_STDOUT && which != ESHKOL_PROCESS_STREAM_STDERR))
        return ESHKOL_PROCESS_STREAM_EINVAL;
    int* fd = which == ESHKOL_PROCESS_STREAM_STDOUT ? &r->proc->stdout_fd : &r->proc->stderr_fd;
    int* eof = which == ESHKOL_PROCESS_STREAM_STDOUT ? &r->proc->stdout_eof : &r->proc->stderr_eof;
    int* registered = which == ESHKOL_PROCESS_STREAM_STDOUT ? &r->out_registered : &r->err_registered;
    if (*eof) {
        eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(r->loop);
        if (stream_remove_watch(loop, *fd, registered)) return ESHKOL_PROCESS_STREAM_ESYSTEM;
        stream_close_fd(fd, r);
        return 0;
    }
    ssize_t count = read(*fd, buffer, (size_t)capacity);
    if (count > 0) return count;
    if (count < 0)
        return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR
            ? ESHKOL_PROCESS_STREAM_WOULD_BLOCK : ESHKOL_PROCESS_STREAM_ESYSTEM;
    *eof = 1;
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(r->loop);
    if (stream_remove_watch(loop, *fd, registered)) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    stream_close_fd(fd, r);
    return 0;
}

int32_t eshkol_process_stream_poll(int64_t id, int32_t timeout_ms) {
    int rc = stream_thread();
    if (rc) return rc;
    if (!stream_authorized()) return ESHKOL_PROCESS_STREAM_EDENIED;
    process_stream_record* r = stream_find(id);
    if (!r || r->closed || timeout_ms < 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(r->loop);
    if (!loop || !stream_managed_loop(r->loop, loop)) return ESHKOL_PROCESS_STREAM_EBUSY;
    int64_t start = stream_now();
    if (start < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    int64_t deadline = start + timeout_ms;
    for (;;) {
        rc = stream_advance(r);
        if (rc) return rc;
        int mask = r->proc->exited && !r->exit_reported ? ESHKOL_PROCESS_STREAM_EXITED : 0;
        int64_t now = stream_now();
        if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
        int64_t remaining = deadline - now;
        int wait_ms = mask || remaining <= 0 ? 0 : remaining > 10 ? 10 : (int)remaining;
        const eshkol_event_t* events;
        int count;
        if (eshkol_event_loop_poll(loop, wait_ms, &events, &count) != 0)
            return ESHKOL_PROCESS_STREAM_ESYSTEM;
        for (int i = 0; i < count; ++i) {
            if (events[i].user_data != r->id) continue;
            if (events[i].fd == r->proc->stdout_fd) mask |= ESHKOL_PROCESS_STREAM_STDOUT;
            if (events[i].fd == r->proc->stderr_fd) mask |= ESHKOL_PROCESS_STREAM_STDERR;
        }
        rc = stream_advance(r);
        if (rc) return rc;
        if (r->proc->exited && !r->exit_reported) mask |= ESHKOL_PROCESS_STREAM_EXITED;
        if (mask) {
            if (mask & ESHKOL_PROCESS_STREAM_EXITED) r->exit_reported = 1;
            return mask;
        }
        now = stream_now();
        if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
        if (!timeout_ms || now >= deadline) return 0;
    }
}

int32_t eshkol_process_stream_exit_code(int64_t id) {
    int rc = stream_thread();
    if (rc) return rc;
    if (!stream_authorized()) return ESHKOL_PROCESS_STREAM_EDENIED;
    process_stream_record* r = stream_find(id);
    if (!r || r->closed) return ESHKOL_PROCESS_STREAM_EINVAL;
    rc = stream_advance(r);
    if (rc) return rc;
    return r->proc->exited ? r->proc->exit_code : ESHKOL_PROCESS_STREAM_WOULD_BLOCK;
}

int32_t eshkol_process_stream_cancel(int64_t id, int32_t grace_ms) {
    int rc = stream_thread();
    if (rc) return rc;
    if (!stream_authorized()) return ESHKOL_PROCESS_STREAM_EDENIED;
    process_stream_record* r = stream_find(id);
    if (!r || r->closed || grace_ms < 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    return stream_request_cancel(r, grace_ms);
}

int32_t eshkol_process_stream_close(int64_t id, int32_t timeout_ms, int32_t grace_ms) {
    int rc = stream_thread();
    if (rc) return rc;
    process_stream_record* r = stream_find(id);
    if (!r || timeout_ms < 0 || grace_ms < 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    if (r->closed) return stream_finish(r);
    r->closed = 1;
    int detached = stream_detach(r);
    rc = stream_request_cancel(r, grace_ms);
    if (rc) return rc;
    if (detached) return detached;
    int64_t now = stream_now();
    if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    int64_t deadline = now + timeout_ms;
    for (;;) {
        rc = stream_finish(r);
        if (rc != ESHKOL_PROCESS_STREAM_PENDING) return rc;
        now = stream_now();
        if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
        if (!timeout_ms || now >= deadline) return ESHKOL_PROCESS_STREAM_PENDING;
        eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(r->loop);
        /* The loop cannot disappear concurrently on the owner thread. */
        if (!loop) return ESHKOL_PROCESS_STREAM_PENDING;
        rc = stream_wait_step(loop, deadline);
        if (rc) return rc;
    }
}

int64_t eshkol_process_cleanup_next(int64_t after) {
    int rc = stream_thread();
    if (rc) return rc;
    if (after < 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    uint64_t best = INT64_MAX;
    for (process_stream_record* r = stream_records; r; r = r->next)
        if (r->closed && r->id > (uint64_t)after && r->id < best) best = r->id;
    return best == INT64_MAX ? 0 : (int64_t)best;
}

int32_t eshkol_process_cleanup_status(int64_t id) {
    int rc = stream_thread();
    if (rc) return rc;
    process_stream_record* r = stream_find(id);
    if (!r || !r->closed) return ESHKOL_PROCESS_STREAM_EINVAL;
    return stream_finish(r);
}

int32_t eshkol_process_cleanup_drain(int64_t handle, int32_t timeout_ms) {
    int rc = stream_thread();
    if (rc) return rc;
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(handle);
    if (!loop || timeout_ms < 0) return ESHKOL_PROCESS_STREAM_EINVAL;
    int64_t now = stream_now();
    if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
    int64_t deadline = now + timeout_ms;
    for (;;) {
        int pending = 0;
        for (process_stream_record* r = stream_records; r; r = r->next) {
            if (!r->closed) continue;
            rc = stream_finish(r);
            if (rc < 0) return rc;
            pending += rc == ESHKOL_PROCESS_STREAM_PENDING;
        }
        now = stream_now();
        if (now < 0) return ESHKOL_PROCESS_STREAM_ESYSTEM;
        if (!pending || !timeout_ms || now >= deadline) return pending;
        rc = stream_wait_step(loop, deadline);
        if (rc) return rc;
    }
}

int32_t eshkol_process_cleanup_consume(int64_t id) {
    int rc = stream_thread();
    if (rc) return rc;
    process_stream_record* r = stream_find(id);
    if (!r || !r->closed) return ESHKOL_PROCESS_STREAM_EINVAL;
    if (!r->terminal) return ESHKOL_PROCESS_STREAM_EBUSY;
    stream_forget(r);
    return 0;
}

int32_t eshkol_process_stream_runtime_shutdown(void) {
    int rc = stream_thread();
    if (rc) return rc;
    if (stream_records) return ESHKOL_PROCESS_STREAM_EBUSY;
    /* The PROCESS list is empty, so only our module's borrowed registry pointer
     * is released. SOCKET and other shared owners remain valid. */
    stream_registry = NULL;
    stream_shutdown = 1;
    return 0;
}
#else
int64_t eshkol_process_stream_open(int64_t loop, const char* argv, const char* cwd, const char* env) {
    (void)loop; (void)argv; (void)cwd; (void)env; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int64_t eshkol_process_stream_read(int64_t id, int32_t which, void* buffer, int64_t capacity) {
    (void)id; (void)which; (void)buffer; (void)capacity; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int32_t eshkol_process_stream_poll(int64_t id, int32_t timeout_ms) {
    (void)id; (void)timeout_ms; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int32_t eshkol_process_stream_exit_code(int64_t id) { (void)id; return ESHKOL_PROCESS_STREAM_ENOTSUP; }
int32_t eshkol_process_stream_cancel(int64_t id, int32_t grace_ms) {
    (void)id; (void)grace_ms; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int32_t eshkol_process_stream_close(int64_t id, int32_t timeout_ms, int32_t grace_ms) {
    (void)id; (void)timeout_ms; (void)grace_ms; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int64_t eshkol_process_cleanup_next(int64_t after) { (void)after; return ESHKOL_PROCESS_STREAM_ENOTSUP; }
int32_t eshkol_process_cleanup_status(int64_t id) { (void)id; return ESHKOL_PROCESS_STREAM_ENOTSUP; }
int32_t eshkol_process_cleanup_drain(int64_t loop, int32_t timeout_ms) {
    (void)loop; (void)timeout_ms; return ESHKOL_PROCESS_STREAM_ENOTSUP;
}
int32_t eshkol_process_cleanup_consume(int64_t id) { (void)id; return ESHKOL_PROCESS_STREAM_ENOTSUP; }
int32_t eshkol_process_stream_runtime_shutdown(void) { return ESHKOL_PROCESS_STREAM_ENOTSUP; }
#endif
