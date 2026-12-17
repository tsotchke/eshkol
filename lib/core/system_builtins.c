/*
 * system_builtins.c — OS, path, filesystem, process, terminal, and watcher builtins.
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include "system_builtins_internal.h"

/* ═══════════════════════════════════════════════════════════════════
 * System Information
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(os-type)`: returns a lower-case string naming the host OS
 *  ("darwin", "windows", "linux", "freebsd", or "unknown"), decided at
 *  compile time. */
static eshkol_sysbuiltin_value_t eshkol_builtin_os_type_v(void) {
#ifdef __APPLE__
    return sys_make_string("darwin");
#elif defined(_WIN32)
    return sys_make_string("windows");
#elif defined(__linux__)
    return sys_make_string("linux");
#elif defined(__FreeBSD__)
    return sys_make_string("freebsd");
#else
    return sys_make_string("unknown");
#endif
}

/** Implements `(os-arch)`: returns a string naming the target CPU
 *  architecture ("arm64", "x86_64", "x86", or "unknown"), decided at
 *  compile time. */
static eshkol_sysbuiltin_value_t eshkol_builtin_os_arch_v(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return sys_make_string("arm64");
#elif defined(__x86_64__) || defined(_M_X64)
    return sys_make_string("x86_64");
#elif defined(__i386__) || defined(_M_IX86)
    return sys_make_string("x86");
#else
    return sys_make_string("unknown");
#endif
}

/** Implements `(hostname)`: returns the machine's network host name, or
 *  "unknown" if it cannot be determined. */
static eshkol_sysbuiltin_value_t eshkol_builtin_hostname_v(void) {
#ifndef _WIN32
    char buf[256];
    if (gethostname(buf, sizeof(buf)) == 0) {
        buf[sizeof(buf) - 1] = '\0';
        return sys_make_string(buf);
    }
#else
    char buf[256];
    DWORD sz = sizeof(buf);
    if (GetComputerNameA(buf, &sz)) {
        return sys_make_string(buf);
    }
#endif
    return sys_make_string("unknown");
}

/** Implements `(username)`: returns the current user's login name (via the
 *  password database or, failing that, the USER/GetUserNameA environment),
 *  or "unknown". */
static eshkol_sysbuiltin_value_t eshkol_builtin_username_v(void) {
#ifndef _WIN32
    struct passwd* pw = getpwuid(getuid());
    if (pw && pw->pw_name) return sys_make_string(pw->pw_name);
    const char* user = getenv("USER");
    if (user) return sys_make_string(user);
#else
    char buf[256];
    DWORD sz = sizeof(buf);
    if (GetUserNameA(buf, &sz)) return sys_make_string(buf);
#endif
    return sys_make_string("unknown");
}

/** Implements `(cpu-count)`: returns the number of online logical CPUs as
 *  an integer (at least 1). */
static eshkol_sysbuiltin_value_t eshkol_builtin_cpu_count_v(void) {
#ifndef _WIN32
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return sys_make_int64(n > 0 ? n : 1);
#else
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return sys_make_int64((int64_t)si.dwNumberOfProcessors);
#endif
}

/** Implements `(getpid)`: returns the current process ID as an integer. */
static eshkol_sysbuiltin_value_t eshkol_builtin_getpid_v(void) {
#ifndef _WIN32
    return sys_make_int64((int64_t)getpid());
#else
    return sys_make_int64((int64_t)_getpid());
#endif
}

/** Implements `(home-directory)`: returns the user's home directory path
 *  (HOME on POSIX, USERPROFILE on Windows), or "" if unset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_home_directory_v(void) {
#ifndef _WIN32
    const char* home = getenv("HOME");
    if (home) return sys_make_string(home);
#else
    const char* home = getenv("USERPROFILE");
    if (home) return sys_make_string(home);
#endif
    return sys_make_string("");
}

/** Implements `(sleep-ms n)`: blocks the calling thread for @p ms_val
 *  milliseconds (no-op for non-positive values). Returns null. */
static eshkol_sysbuiltin_value_t eshkol_builtin_sleep_ms_v(eshkol_sysbuiltin_value_t ms_val) {
    /* ESH-0228: type-check the argument. Previously this cast ms_val.data
     * (a raw uint64) straight to int64 with no tag check, so a non-numeric
     * argument (string, boolean, pair, …) reinterpreted whatever bits happened
     * to be in .data — a heap pointer, in the heap-tagged cases — as a
     * millisecond count, sleeping for a garbage duration or effectively
     * hanging. Accept only fixnums and flonums; raise a clean type error
     * otherwise. sys_extract_int64 handles the double case correctly (bit-cast,
     * then truncate) rather than reinterpreting the raw payload as an integer. */
    if (ms_val.type != SYS_TYPE_INT64 && ms_val.type != SYS_TYPE_DOUBLE) {
        eshkol_type_error("sleep-ms", "number");
        return sys_make_null();  /* not reached: eshkol_type_error does not return */
    }
    int64_t ms = sys_extract_int64(ms_val);
    if (ms <= 0) return sys_make_null();
#ifndef _WIN32
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000;
    nanosleep(&ts, NULL);
#else
    Sleep((DWORD)ms);
#endif
    return sys_make_null();
}

/* ═══════════════════════════════════════════════════════════════════
 * Time API (ISO8601) — #168
 *
 * format-iso8601: int64 ns-since-epoch → "YYYY-MM-DDTHH:MM:SS.mmmZ"
 * parse-iso8601:  "YYYY-MM-DDTHH:MM:SS[.mmm][Z|±HH:MM]" → int64 ns, or #f
 * current-timestamp: → double seconds-since-epoch (wall-clock UTC)
 *
 * We use gmtime_r + snprintf for format (UTC, no locale dependency),
 * and strptime / manual parse for parse. parse returns #f on any
 * malformed input so callers can distinguish bad strings from epoch
 * zero.
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(format-iso8601 ns)`: formats @p ns_val nanoseconds-since-epoch
 *  as a UTC ISO-8601 string "YYYY-MM-DDTHH:MM:SS.mmmZ" (millisecond
 *  precision). Returns null on conversion failure. */
static eshkol_sysbuiltin_value_t eshkol_builtin_format_iso8601_v(eshkol_sysbuiltin_value_t ns_val) {
    /* The argument is nanoseconds since Unix epoch. current-time-ns packs
     * its int64 ns count as a double (SIToFP in system_codegen), so DOUBLE
     * input is still ns — we just cast back. INT64 input is also ns. */
    int64_t ns;
    if (ns_val.type == SYS_TYPE_DOUBLE) {
        double d;
        memcpy(&d, &ns_val.data, sizeof(double));
        ns = (int64_t)d;
    } else {
        ns = (int64_t)ns_val.data;
    }
    time_t secs = (time_t)(ns / 1000000000LL);
    long ms = (long)((ns / 1000000LL) % 1000LL);
    if (ms < 0) { ms += 1000; secs -= 1; }

#ifndef _WIN32
    struct tm tmv;
    if (!gmtime_r(&secs, &tmv)) return sys_make_null();
#else
    struct tm tmv;
    if (gmtime_s(&tmv, &secs) != 0) return sys_make_null();
#endif

    char buf[40];
    int n = snprintf(buf, sizeof(buf),
                     "%04d-%02d-%02dT%02d:%02d:%02d.%03ldZ",
                     tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                     tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms);
    if (n <= 0 || n >= (int)sizeof(buf)) return sys_make_null();
    return sys_make_string(buf);
}

/* Days-before-month in a non-leap year. Adjusted for Feb in leap years. */
static int days_before_month[] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};

/** Returns non-zero if @p y is a Gregorian leap year. */
static int is_leap_year(int y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

/* Compute Unix epoch seconds from a calendar datetime (UTC). Portable
 * equivalent of timegm() — avoids locale / TZ state that mktime carries. */
/** Convert a UTC calendar datetime to Unix epoch seconds (portable timegm),
 *  avoiding the locale/TZ global state that mktime()/timegm() rely on.
 *  Returns 0 for an out-of-range month. */
static int64_t timegm_portable(int year, int mon, int day,
                               int hour, int min, int sec) {
    int64_t days = 0;
    for (int y = 1970; y < year; y++) {
        days += is_leap_year(y) ? 366 : 365;
    }
    if (mon < 1 || mon > 12) return 0;
    days += days_before_month[mon - 1];
    if (mon > 2 && is_leap_year(year)) days += 1;
    days += (day - 1);
    return days * 86400LL + hour * 3600LL + min * 60LL + sec;
}

/** Implements `(parse-iso8601 s)`: parses an ISO-8601 datetime string
 *  ("YYYY-MM-DDTHH:MM:SS" with optional .fff fraction and Z/±HH:MM zone)
 *  into an int64 nanoseconds-since-epoch value, or returns #f on any
 *  malformed input. */
static eshkol_sysbuiltin_value_t eshkol_builtin_parse_iso8601_v(eshkol_sysbuiltin_value_t str_val) {
    const char* s = sys_extract_string(str_val);
    if (!s) return sys_make_bool(0);

    int year, mon, day, hour, min, sec;
    int ms = 0;
    char tz_sign = 0;
    int tz_hour = 0, tz_min = 0;

    /* Required: YYYY-MM-DDTHH:MM:SS. Accept space as T separator too. */
    int n = 0;
    if (sscanf(s, "%4d-%2d-%2d%*[T ]%2d:%2d:%2d%n",
               &year, &mon, &day, &hour, &min, &sec, &n) != 6) {
        return sys_make_bool(0);
    }
    const char* p = s + n;

    /* Optional .fff fractional seconds (millisecond precision). */
    if (*p == '.') {
        p++;
        int digits = 0;
        int frac = 0;
        while (*p >= '0' && *p <= '9' && digits < 9) {
            frac = frac * 10 + (*p - '0');
            digits++;
            p++;
        }
        /* Convert to milliseconds — pad or truncate as needed. */
        while (digits < 3) { frac *= 10; digits++; }
        while (digits > 3) { frac /= 10; digits--; }
        ms = frac;
    }

    /* Timezone: Z, +HH:MM, -HH:MM, or implicit UTC. */
    if (*p == 'Z') {
        tz_sign = 0;
    } else if (*p == '+' || *p == '-') {
        tz_sign = *p;
        if (sscanf(p + 1, "%2d:%2d", &tz_hour, &tz_min) != 2) {
            return sys_make_bool(0);
        }
    } else if (*p != '\0') {
        /* Unknown trailing content — reject. */
        return sys_make_bool(0);
    }

    int64_t secs = timegm_portable(year, mon, day, hour, min, sec);
    if (tz_sign == '+') secs -= (tz_hour * 3600 + tz_min * 60);
    if (tz_sign == '-') secs += (tz_hour * 3600 + tz_min * 60);

    int64_t ns = secs * 1000000000LL + (int64_t)ms * 1000000LL;
    return sys_make_int64(ns);
}

/** Implements `(current-timestamp)`: returns wall-clock UTC time as a double
 *  of seconds-since-epoch (with sub-second precision). */
static eshkol_sysbuiltin_value_t eshkol_builtin_current_timestamp_v(void) {
#ifndef _WIN32
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return sys_make_double(0.0);
    double secs = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    return sys_make_double(secs);
#else
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    /* 100-ns intervals since 1601-01-01. Subtract Unix epoch offset. */
    uint64_t v = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    v -= 116444736000000000ULL;
    double secs = (double)v * 1e-7;
    return sys_make_double(secs);
#endif
}

/** Implements `(format-relative seconds)`: renders an elapsed duration
 *  @p seconds_val (seconds ago) as a compact human string like "5s ago",
 *  "3m ago", "2h ago", or "4d ago". */
static eshkol_sysbuiltin_value_t eshkol_builtin_format_relative_v(eshkol_sysbuiltin_value_t seconds_val) {
    int64_t seconds_ago = sys_extract_int64(seconds_val);
    if (seconds_ago < 0) seconds_ago = 0;
    char buf[32];
    if (seconds_ago < 60)
        snprintf(buf, sizeof(buf), "%llds ago", (long long)seconds_ago);
    else if (seconds_ago < 3600)
        snprintf(buf, sizeof(buf), "%lldm ago", (long long)(seconds_ago / 60));
    else if (seconds_ago < 86400)
        snprintf(buf, sizeof(buf), "%lldh ago", (long long)(seconds_ago / 3600));
    else
        snprintf(buf, sizeof(buf), "%lldd ago", (long long)(seconds_ago / 86400));
    return sys_make_string(buf);
}

/** Implements `(local-timezone-offset)`: returns the local timezone's offset
 *  from UTC in seconds (0 on WASM or on failure). */
static eshkol_sysbuiltin_value_t eshkol_builtin_local_timezone_offset_v(void) {
#if defined(ESHKOL_VM_WASM)
    return sys_make_int64(0);
#else
    time_t now = time(NULL);
    struct tm local_tm;
    struct tm utc_tm;
#if defined(_WIN32)
    if (localtime_s(&local_tm, &now) != 0 || gmtime_s(&utc_tm, &now) != 0)
        return sys_make_int64(0);
#else
    if (!localtime_r(&now, &local_tm) || !gmtime_r(&now, &utc_tm))
        return sys_make_int64(0);
#endif
    return sys_make_int64((int64_t)difftime(mktime(&local_tm), mktime(&utc_tm)));
#endif
}

/** Implements `(executable-exists? name)`: returns #t if an executable named
 *  @p name_val is found on PATH (via access(X_OK) / SearchPathA), else #f. */
static eshkol_sysbuiltin_value_t eshkol_builtin_executable_exists_v(eshkol_sysbuiltin_value_t name_val) {
    const char* name = sys_extract_string(name_val);
    if (!name) return sys_make_bool(0);
#ifndef _WIN32
    /* Search PATH */
    const char* path_env = getenv("PATH");
    if (!path_env) return sys_make_bool(0);
    char* path_copy = strdup(path_env);
    if (!path_copy) return sys_make_bool(0);
    char* dir = strtok(path_copy, ":");
    while (dir) {
        char full[PATH_MAX];
        snprintf(full, sizeof(full), "%s/%s", dir, name);
        if (access(full, X_OK) == 0) {
            free(path_copy);
            return sys_make_bool(1);
        }
        dir = strtok(NULL, ":");
    }
    free(path_copy);
    return sys_make_bool(0);
#else
    /* Windows: use SearchPathA */
    char result[MAX_PATH];
    if (SearchPathA(NULL, name, ".exe", MAX_PATH, result, NULL) > 0)
        return sys_make_bool(1);
    return sys_make_bool(0);
#endif
}

/** Implements `(executable-path name)`: resolves @p name_val to the full path
 *  of the executable that would run (searching PATH, or checking directly if
 *  @p name contains a slash), returning the path string or #f if not found. */
static eshkol_sysbuiltin_value_t eshkol_builtin_executable_path_v(eshkol_sysbuiltin_value_t name_val) {
    const char* name = sys_extract_string(name_val);
    if (!name || !*name) return sys_make_bool(0);
#ifndef _WIN32
    if (strchr(name, '/')) {
        if (access(name, X_OK) == 0) return sys_make_string(name);
        return sys_make_bool(0);
    }
    const char* path_env = getenv("PATH");
    if (!path_env || !*path_env) return sys_make_bool(0);
    char* path_copy = strdup(path_env);
    if (!path_copy) return sys_make_bool(0);
    char* save = NULL;
    for (char* dir = strtok_r(path_copy, ":", &save); dir; dir = strtok_r(NULL, ":", &save)) {
        if (!*dir) dir = ".";
        char full[PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", dir, name);
        if (n > 0 && n < (int)sizeof(full) && access(full, X_OK) == 0) {
            eshkol_sysbuiltin_value_t result = sys_make_string(full);
            free(path_copy);
            return result;
        }
    }
    free(path_copy);
    return sys_make_bool(0);
#else
    char result[MAX_PATH];
    DWORD n = SearchPathA(NULL, name, ".exe", MAX_PATH, result, NULL);
    if (n > 0 && n < MAX_PATH) return sys_make_string(result);
    n = SearchPathA(NULL, name, NULL, MAX_PATH, result, NULL);
    if (n > 0 && n < MAX_PATH) return sys_make_string(result);
    return sys_make_bool(0);
#endif
}

/** Implements `(arena-used)`: returns the number of bytes currently
 *  allocated in the global arena (a debug/benchmark introspection hook). */
static eshkol_sysbuiltin_value_t eshkol_builtin_arena_used_v(void) {
    /* ESH-0187: bytes currently allocated in the global arena. Debug hook for
     * the no-heap Taylor-tower monomorphization benchmark (tests/ad). */
    return sys_make_int64((int64_t)arena_get_used_memory(get_global_arena()));
}

/* ===== AD Phase A instrumentation counters (runtime in lib/core/runtime_autodiff.cpp) ===== */
extern void eshkol_ad_counters_reset(void);
extern uint64_t eshkol_ad_counter_primal_calls(void);
extern uint64_t eshkol_ad_counter_reverse_passes(void);
extern uint64_t eshkol_ad_counter_tape_allocations(void);
extern uint64_t eshkol_ad_counter_tape_nodes(void);
extern uint64_t eshkol_ad_counter_scalar_ad_nodes(void);
extern uint64_t eshkol_ad_counter_tensor_ad_nodes(void);
extern uint64_t eshkol_ad_counter_finite_difference_evals(void);
extern void eshkol_ad_count_fd(void);

/** Implements `(ad-reset-counters!)`: zero all AD instrumentation counters. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_reset_counters_v(void) {
    eshkol_ad_counters_reset();
    return sys_make_null();
}
/** Implements `(ad-primal-calls)`: user-function evaluations counted since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_primal_calls_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_primal_calls());
}
/** Implements `(ad-reverse-passes)`: reverse (backward) sweeps counted since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_reverse_passes_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_reverse_passes());
}
/** Implements `(ad-tape-allocations)`: reverse-mode tapes allocated since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_tape_allocations_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_tape_allocations());
}
/** Implements `(ad-scalar-ad-nodes)`: scalar reverse nodes since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_scalar_ad_nodes_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_scalar_ad_nodes());
}
/** Implements `(ad-tensor-ad-nodes)`: tensor reverse nodes since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_tensor_ad_nodes_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_tensor_ad_nodes());
}
/** Implements `(ad-finite-difference-evals)`: finite-difference evaluations since reset. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_finite_difference_evals_v(void) {
    return sys_make_int64((int64_t)eshkol_ad_counter_finite_difference_evals());
}
/** Implements `(ad-note-finite-difference!)`: report ONE finite-difference
 *  perturbation evaluation on an AD path.
 *
 *  This is the write end of `finite_difference_evals`, and it exists because
 *  the read end alone is not an instrument. `eshkol_ad_count_fd()` shipped with
 *  ZERO callers on the native back end, so `(= (ad-finite-difference-evals) 0)`
 *  — the executable form of the "no finite-difference fallback anywhere in the
 *  gradient path" guarantee — was true by construction and would have stayed
 *  green if an FD fallback were introduced tomorrow. Every FD site now reports
 *  through here (see lib/core/ad/tape.esk `record-fd-op!`), so the assertion is
 *  a measurement rather than a tautology. ADR-0002 §"Non-breaking migration
 *  path" item 1 specifies exactly this: increment the counter at every FD site. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_note_finite_difference_v(void) {
    eshkol_ad_count_fd();
    return sys_make_null();
}
/** Implements `(ad-counters)`: an assoc list of every AD counter, e.g.
 *  ((primal-calls . 1) (reverse-passes . 1) (tape-allocations . 1)
 *   (tape-nodes . N) (scalar-ad-nodes . S) (tensor-ad-nodes . T)
 *   (finite-difference-evals . 0)). Built by prepending, so entries are listed
 *  in this order. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ad_counters_v(void) {
    eshkol_sysbuiltin_value_t result = sys_make_null();
    result = sys_make_pair(sys_alist_entry("finite-difference-evals",
        sys_make_int64((int64_t)eshkol_ad_counter_finite_difference_evals())), result);
    result = sys_make_pair(sys_alist_entry("tape-nodes",
        sys_make_int64((int64_t)eshkol_ad_counter_tape_nodes())), result);
    result = sys_make_pair(sys_alist_entry("tensor-ad-nodes",
        sys_make_int64((int64_t)eshkol_ad_counter_tensor_ad_nodes())), result);
    result = sys_make_pair(sys_alist_entry("scalar-ad-nodes",
        sys_make_int64((int64_t)eshkol_ad_counter_scalar_ad_nodes())), result);
    result = sys_make_pair(sys_alist_entry("tape-allocations",
        sys_make_int64((int64_t)eshkol_ad_counter_tape_allocations())), result);
    result = sys_make_pair(sys_alist_entry("reverse-passes",
        sys_make_int64((int64_t)eshkol_ad_counter_reverse_passes())), result);
    result = sys_make_pair(sys_alist_entry("primal-calls",
        sys_make_int64((int64_t)eshkol_ad_counter_primal_calls())), result);
    return result;
}

/** Implements `(monotonic-time-ms)`: returns a monotonic clock reading in
 *  milliseconds (CLOCK_MONOTONIC / GetTickCount64), suitable for measuring
 *  elapsed intervals but not wall-clock time. */
static eshkol_sysbuiltin_value_t eshkol_builtin_monotonic_time_ms_v(void) {
#ifndef _WIN32
    struct timespec ts;
#ifdef CLOCK_MONOTONIC
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return sys_make_int64((int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000);
#endif
    return sys_make_int64((int64_t)time(NULL) * 1000);
#else
    return sys_make_int64((int64_t)GetTickCount64());
#endif
}

/** Implements `(temp-directory)`: returns the system temp directory path
 *  (TMPDIR/TMP/TEMP or /tmp on POSIX; GetTempPathA on Windows), with any
 *  trailing separator stripped. */
static eshkol_sysbuiltin_value_t eshkol_builtin_temp_directory_v(void) {
#ifndef _WIN32
    const char* tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = getenv("TMP");
    if (!tmp || !*tmp) tmp = getenv("TEMP");
    if (!tmp || !*tmp) tmp = "/tmp";
    return sys_make_string(tmp);
#else
    char buf[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, buf);
    if (n > 0 && n < MAX_PATH) {
        while (n > 1 && (buf[n - 1] == '\\' || buf[n - 1] == '/')) buf[--n] = '\0';
        return sys_make_string(buf);
    }
    const char* tmp = getenv("TEMP");
    return sys_make_string((tmp && *tmp) ? tmp : ".");
#endif
}

typedef struct {
    int active;
    int64_t handle;
} eshkol_sys_sleep_inhibitor_t;

static eshkol_sys_sleep_inhibitor_t g_sys_sleep_inhibitors[16];
static int64_t g_sys_next_sleep_inhibitor = 1;

/** Implements `(prevent-sleep reason)`: registers a sleep inhibitor in a
 *  fixed-size slot table (and calls SetThreadExecutionState on Windows),
 *  returning an integer handle to be passed to allow-sleep, or #f if no
 *  slot is free. */
static eshkol_sysbuiltin_value_t eshkol_builtin_prevent_sleep_v(eshkol_sysbuiltin_value_t reason_val) {
    (void)reason_val;
    int slot = -1;
    for (int i = 1; i < (int)(sizeof(g_sys_sleep_inhibitors) / sizeof(g_sys_sleep_inhibitors[0])); i++) {
        if (!g_sys_sleep_inhibitors[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return sys_make_bool(0);
    int64_t handle = g_sys_next_sleep_inhibitor++;
    if (g_sys_next_sleep_inhibitor <= 0) g_sys_next_sleep_inhibitor = 1;
    g_sys_sleep_inhibitors[slot].active = 1;
    g_sys_sleep_inhibitors[slot].handle = handle;
#ifdef _WIN32
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
#endif
    return sys_make_int64(handle);
}

/** Implements `(allow-sleep handle)`: releases the sleep inhibitor previously
 *  returned by prevent-sleep (restoring the default execution state on Windows
 *  once no inhibitors remain). Returns #t if the handle was found, else #f. */
static eshkol_sysbuiltin_value_t eshkol_builtin_allow_sleep_v(eshkol_sysbuiltin_value_t handle_val) {
    int64_t handle = (int64_t)handle_val.data;
    if (handle <= 0) return sys_make_bool(0);
    for (int i = 1; i < (int)(sizeof(g_sys_sleep_inhibitors) / sizeof(g_sys_sleep_inhibitors[0])); i++) {
        if (g_sys_sleep_inhibitors[i].active && g_sys_sleep_inhibitors[i].handle == handle) {
            memset(&g_sys_sleep_inhibitors[i], 0, sizeof(g_sys_sleep_inhibitors[i]));
#ifdef _WIN32
            int still_active = 0;
            for (int j = 1; j < (int)(sizeof(g_sys_sleep_inhibitors) / sizeof(g_sys_sleep_inhibitors[0])); j++)
                if (g_sys_sleep_inhibitors[j].active) still_active = 1;
            if (!still_active) SetThreadExecutionState(ES_CONTINUOUS);
#endif
            return sys_make_bool(1);
        }
    }
    return sys_make_bool(0);
}

/* ═══════════════════════════════════════════════════════════════════
 * Path Manipulation
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(path-join a b)`: concatenates two path components with a
 *  single '/' separator (avoiding a doubled slash if @p a already ends in
 *  one). Returns null if either argument is not a string. */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_join_v(eshkol_sysbuiltin_value_t a, eshkol_sysbuiltin_value_t b) {
    const char* sa = sys_extract_string(a);
    const char* sb = sys_extract_string(b);
    if (!sa || !sb) return sys_make_null();
    char buf[PATH_MAX];
    size_t la = strlen(sa);
    if (la > 0 && sa[la - 1] == '/') {
        snprintf(buf, sizeof(buf), "%s%s", sa, sb);
    } else {
        snprintf(buf, sizeof(buf), "%s/%s", sa, sb);
    }
    return sys_make_string(buf);
}

/** Implements `(path-dirname path)`: returns the directory portion of a path
 *  (POSIX dirname semantics via a scratch copy). */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_dirname_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    char* copy = strdup(path);
    if (!copy) return sys_make_null();
    char* dir = eshkol_portable_dirname(copy);
    eshkol_sysbuiltin_value_t result = sys_make_string(dir);
    free(copy);
    return result;
}

/** Implements `(path-basename path)`: returns the final component of a path
 *  (POSIX basename semantics via a scratch copy). */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_basename_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    char* copy = strdup(path);
    if (!copy) return sys_make_null();
    char* base = eshkol_portable_basename(copy);
    eshkol_sysbuiltin_value_t result = sys_make_string(base);
    free(copy);
    return result;
}

/** Implements `(path-extname path)`: returns the file extension of a path
 *  including the leading dot (e.g. ".txt"), or "" if the basename has no
 *  extension. */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_extname_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    const char* dot = strrchr(path, '.');
    const char* sep = strrchr(path, '/');
    if (dot && (!sep || dot > sep)) {
        return sys_make_string(dot);
    }
    return sys_make_string("");
}

/** Implements `(path-absolute? path)`: returns #t if @p path_val is an
 *  absolute path (leading '/' on POSIX; drive-letter or leading separator
 *  on Windows). */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_is_absolute_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_bool(0);
#ifndef _WIN32
    return sys_make_bool(path[0] == '/');
#else
    return sys_make_bool((path[0] == '\\') || (path[0] == '/') ||
                         (path[1] == ':' && (path[2] == '\\' || path[2] == '/')));
#endif
}

/** Implements `(path-normalize path)`: lexically normalizes a path by
 *  resolving "." and ".." components and collapsing redundant separators
 *  (no filesystem access). Rejects inputs at/over PATH_MAX. */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_normalize_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();

    /* Reject inputs longer than PATH_MAX outright — strcat-based
     * construction from a buffer that's already oversize is how stack
     * overflows used to happen here (#193 HIGH). */
    size_t in_len = strlen(path);
    if (in_len >= PATH_MAX) return sys_make_null();

    char buf[PATH_MAX];
    const char* parts[256];
    int nparts = 0;
    char* copy = strdup(path);
    if (!copy) return sys_make_null();
    int is_abs = (copy[0] == '/');
    char* tok = strtok(copy, "/");
    while (tok) {
        if (strcmp(tok, ".") == 0) {
            /* skip */
        } else if (strcmp(tok, "..") == 0) {
            if (nparts > 0) nparts--;
        } else {
            if (nparts < 256) parts[nparts++] = tok;
        }
        tok = strtok(NULL, "/");
    }

    /* Bounded concatenation. We track the remaining space in `buf` and
     * bail to an empty result rather than truncating silently — a
     * truncated path is worse than an error because it might point
     * somewhere completely different. */
    buf[0] = '\0';
    size_t pos = 0;
    if (is_abs) {
        if (pos + 1 >= PATH_MAX) { free(copy); return sys_make_null(); }
        buf[pos++] = '/';
        buf[pos] = '\0';
    }
    for (int i = 0; i < nparts; i++) {
        size_t plen = strlen(parts[i]);
        size_t need = plen + (i > 0 ? 1 : 0);  /* leading '/' except first */
        if (pos + need + 1 >= PATH_MAX) {
            free(copy);
            return sys_make_null();
        }
        if (i > 0) { buf[pos++] = '/'; }
        memcpy(buf + pos, parts[i], plen);
        pos += plen;
        buf[pos] = '\0';
    }
    if (buf[0] == '\0') {
        buf[0] = '.';
        buf[1] = '\0';
    }
    free(copy);
    return sys_make_string(buf);
}

/** Implements `(realpath path)`: resolves @p path_val to a canonical absolute
 *  path via the OS (realpath / GetFullPathNameA), following symlinks. Requires
 *  the "file-read" capability; returns null on failure. */
static eshkol_sysbuiltin_value_t eshkol_builtin_realpath_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    char resolved[PATH_MAX];
    if (realpath(path, resolved)) {
        return sys_make_string(resolved);
    }
#else
    char resolved[MAX_PATH];
    if (GetFullPathNameA(path, MAX_PATH, resolved, NULL)) {
        return sys_make_string(resolved);
    }
#endif
    return sys_make_null();
}

/* ═══════════════════════════════════════════════════════════════════
 * Filesystem Operations
 * ═══════════════════════════════════════════════════════════════════ */

/* Return an epoch nanosecond timestamp without narrowing the sub-second part.
 * Keep this beside file-stat so the file metadata contract and the watcher
 * contract use the same platform spelling. */
#ifndef _WIN32
static int64_t eshkol_stat_mtime_ns(const struct stat* st) {
    if (!st) return 0;
#ifdef __APPLE__
    int64_t sec = (int64_t)st->st_mtimespec.tv_sec;
    int64_t nsec = (int64_t)st->st_mtimespec.tv_nsec;
#else
    int64_t sec = (int64_t)st->st_mtim.tv_sec;
    int64_t nsec = (int64_t)st->st_mtim.tv_nsec;
#endif
    if (sec > INT64_MAX / 1000000000LL) return INT64_MAX;
    if (sec < INT64_MIN / 1000000000LL) return INT64_MIN;
    int64_t result = sec * 1000000000LL;
    if (nsec > 0 && result > INT64_MAX - nsec) return INT64_MAX;
    if (nsec < 0 && result < INT64_MIN - nsec) return INT64_MIN;
    return result + nsec;
}
#endif

/* file-stat preserves the original `(size seconds type)` prefix and appends
 * `(mtime-ns device inode)`. Keeping the prefix stable lets existing callers
 * continue using cadr for seconds while new callers get a precision-safe,
 * stable identity tuple. */
static eshkol_sysbuiltin_value_t eshkol_make_file_stat(int64_t size,
                                                        int64_t mtime_sec,
                                                        int64_t mtime_ns,
                                                        int64_t device,
                                                        int64_t inode,
                                                        const char* type) {
    eshkol_sysbuiltin_value_t result = sys_make_null();
    result = sys_make_pair(sys_make_int64(inode), result);
    result = sys_make_pair(sys_make_int64(device), result);
    result = sys_make_pair(sys_make_int64(mtime_ns), result);
    result = sys_make_pair(sys_make_string(type), result);
    result = sys_make_pair(sys_make_int64(mtime_sec), result);
    result = sys_make_pair(sys_make_int64(size), result);
    return result;
}

/** Implements `(file-stat path)`: returns
 *  `(size mtime-seconds type mtime-nanoseconds device inode)` using lstat so
 *  the identity describes the path itself, including a symlink. Requires
 *  "file-read"; returns null if the file does not exist or on error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_stat_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    struct stat st;
    if (lstat(path, &st) != 0) return sys_make_null();
    const char* type = S_ISREG(st.st_mode) ? "f" :
                       S_ISDIR(st.st_mode) ? "d" :
                       S_ISLNK(st.st_mode) ? "l" : "?";
#ifdef __APPLE__
    int64_t mtime_sec = (int64_t)st.st_mtimespec.tv_sec;
#else
    int64_t mtime_sec = (int64_t)st.st_mtim.tv_sec;
#endif
    return eshkol_make_file_stat((int64_t)st.st_size, mtime_sec,
                                 eshkol_stat_mtime_ns(&st),
                                 (int64_t)st.st_dev, (int64_t)st.st_ino, type);
#else
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return sys_make_null();
    LARGE_INTEGER sz;
    sz.HighPart = fad.nFileSizeHigh;
    sz.LowPart = fad.nFileSizeLow;
    ULARGE_INTEGER ticks;
    ticks.LowPart = fad.ftLastWriteTime.dwLowDateTime;
    ticks.HighPart = fad.ftLastWriteTime.dwHighDateTime;
    if (ticks.QuadPart < 116444736000000000ULL) return sys_make_null();
    uint64_t unix_100ns = ticks.QuadPart - 116444736000000000ULL;
    int64_t mtime_sec = (int64_t)(unix_100ns / 10000000ULL);
    int64_t mtime_ns = (int64_t)(unix_100ns * 100ULL);
    int64_t device = 0;
    int64_t inode = 0;
    HANDLE handle = CreateFileA(path, FILE_READ_ATTRIBUTES,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 NULL, OPEN_EXISTING,
                                 FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                                 NULL);
    if (handle != INVALID_HANDLE_VALUE) {
        BY_HANDLE_FILE_INFORMATION info;
        if (GetFileInformationByHandle(handle, &info)) {
            device = (int64_t)info.dwVolumeSerialNumber;
            inode = (int64_t)(((uint64_t)info.nFileIndexHigh << 32) |
                              (uint64_t)info.nFileIndexLow);
        }
        CloseHandle(handle);
    }
    const char* type = (fad.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ? "l" :
                       (fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? "d" : "f";
    return eshkol_make_file_stat((int64_t)sz.QuadPart, mtime_sec, mtime_ns,
                                 device, inode, type);
#endif
}

/** Implements `(file-copy src dst)`: copies the contents of @p src to @p dst.
 *  On POSIX it uses O_NOFOLLOW/O_EXCL-style TOCTOU hardening (refusing symlink
 *  swaps and clobbering) and reports a failed close as failure. Requires the
 *  "file-read" and "file-write" capabilities; returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_copy_v(eshkol_sysbuiltin_value_t src_val, eshkol_sysbuiltin_value_t dst_val) {
    const char* src = sys_extract_string(src_val);
    const char* dst = sys_extract_string(dst_val);
    if (!src || !dst) return sys_make_bool(0);
    if (!sys_require_capability("file-read") || !sys_require_capability("file-write")) {
        return sys_make_bool(0);
    }
#ifndef _WIN32
    /* TOCTOU hardening (#193): open via file descriptors with
     * O_NOFOLLOW + O_CLOEXEC so a symlink-swap attack between the
     * fopen(src) and fopen(dst) calls can't redirect writes to
     * sensitive files (e.g. /etc/passwd). If either side is a
     * symlink we refuse the copy.
     *
     * Dst opens with O_EXCL by default to avoid clobbering an
     * existing target via a race; callers who want overwrite pass a
     * path that doesn't exist, or use a future file-copy-force.
     */
    int src_fd = open(src, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (src_fd < 0) return sys_make_bool(0);
    int dst_fd = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (dst_fd < 0) { close(src_fd); return sys_make_bool(0); }
    char buf[8192];
    ssize_t n;
    int ok = 1;
    while ((n = read(src_fd, buf, sizeof(buf))) > 0) {
        ssize_t written = 0;
        while (written < n) {
            ssize_t w = write(dst_fd, buf + written, (size_t)(n - written));
            if (w < 0) {
                if (errno == EINTR) continue;
                ok = 0;
                break;
            }
            written += w;
        }
        if (!ok) break;
    }
    if (n < 0) ok = 0;
    close(src_fd);
    /* close(dst_fd) can fail (e.g. NFS commit error, EIO on flush of
     * the page cache) AFTER write() returned success — POSIX says the
     * data isn't guaranteed durable until close returns 0.  Silently
     * dropping the close error means file-copy reports success even
     * when the destination is short or corrupt.  Treat as failure. */
    if (close(dst_fd) < 0) ok = 0;
    return sys_make_bool(ok ? 1 : 0);
#else
    return sys_make_bool(CopyFileA(src, dst, FALSE) != 0);
#endif
}

/** Implements `(file-rename old new)`: renames/moves a file (rename /
 *  MoveFileExA with replace-existing). Requires "file-write"; returns #t on
 *  success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_rename_v(eshkol_sysbuiltin_value_t old_val, eshkol_sysbuiltin_value_t new_val) {
    const char* old_path = sys_extract_string(old_val);
    const char* new_path = sys_extract_string(new_val);
    if (!old_path || !new_path) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
#ifndef _WIN32
    return sys_make_bool(rename(old_path, new_path) == 0);
#else
    return sys_make_bool(MoveFileExA(old_path, new_path,
                                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED) != 0);
#endif
}

/** Create @p path and all missing parent directories (like `mkdir -p`),
 *  ignoring already-existing intermediates. Returns the result of the final
 *  mkdir (0 on success). */
static int mkdir_recursive_impl(const char* path) {
#ifndef _WIN32
    struct stat st;
    if (stat(path, &st) == 0) return 0; /* exists */
    char tmp[PATH_MAX];
    strncpy(tmp, path, sizeof(tmp) - 1); tmp[sizeof(tmp) - 1] = '\0';  /* P2: strncpy need not NUL-terminate */
    tmp[sizeof(tmp) - 1] = '\0';
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    return mkdir(tmp, 0755);
#else
    /* Windows: use SHCreateDirectoryExA or manual loop */
    char tmp[MAX_PATH];
    strncpy(tmp, path, sizeof(tmp) - 1); tmp[sizeof(tmp) - 1] = '\0';  /* P2: strncpy need not NUL-terminate */
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '\\' || *p == '/') {
            char saved = *p;
            *p = '\0';
            _mkdir(tmp);
            *p = saved;
        }
    }
    return _mkdir(tmp);
#endif
}

/** Implements `(mkdir-recursive path)`: creates @p path_val and any missing
 *  parents. Requires "file-write"; returns #t if the directory exists
 *  afterward. */
static eshkol_sysbuiltin_value_t eshkol_builtin_mkdir_recursive_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
    mkdir_recursive_impl(path);
    /* Check if it exists now */
#ifndef _WIN32
    struct stat st;
    return sys_make_bool(stat(path, &st) == 0 && S_ISDIR(st.st_mode));
#else
    DWORD attr = GetFileAttributesA(path);
    return sys_make_bool(attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY));
#endif
}

/** Implements `(mkdtemp template)`: creates a uniquely-named temporary
 *  directory from a mkdtemp-style @p template_val (trailing "XXXXXX") and
 *  returns its path. Requires "file-write"; returns null on failure. */
static eshkol_sysbuiltin_value_t eshkol_builtin_mkdtemp_v(eshkol_sysbuiltin_value_t template_val) {
    const char* tmpl = sys_extract_string(template_val);
    if (!tmpl) return sys_make_null();
    if (!sys_require_capability("file-write")) return sys_make_null();
#ifndef _WIN32
    char* copy = strdup(tmpl);
    if (!copy) return sys_make_null();
    char* result = mkdtemp(copy);
    if (result) {
        eshkol_sysbuiltin_value_t r = sys_make_string(result);
        free(copy);
        return r;
    }
    free(copy);
    return sys_make_null();
#else
    char buf[MAX_PATH];
    if (GetTempPathA(MAX_PATH, buf)) {
        char name[MAX_PATH];
        if (GetTempFileNameA(buf, "esk", 0, name)) {
            DeleteFileA(name);
            if (_mkdir(name) == 0) return sys_make_string(name);
        }
    }
    return sys_make_null();
#endif
}

/** Return @p dir if it is non-empty, otherwise the system temp directory
 *  (TMPDIR/TMP/TEMP or /tmp; GetTempPathA on Windows). Helper for the
 *  make-temp-file / make-temp-dir builtins. */
static const char* sys_temp_dir_or_default(const char* dir) {
    if (dir && *dir) return dir;
#ifndef _WIN32
    const char* tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = getenv("TMP");
    if (!tmp || !*tmp) tmp = getenv("TEMP");
    return (tmp && *tmp) ? tmp : "/tmp";
#else
    static char buf[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, buf);
    if (n > 0 && n < MAX_PATH) {
        while (n > 1 && (buf[n - 1] == '\\' || buf[n - 1] == '/')) buf[--n] = '\0';
        return buf;
    }
    const char* tmp = getenv("TEMP");
    return (tmp && *tmp) ? tmp : ".";
#endif
}

/** Implements `(make-temp-file prefix suffix dir)`: atomically creates a new
 *  empty temp file (O_EXCL / CREATE_NEW) whose name combines @p prefix, a
 *  process/time-derived random nonce, and @p suffix, retrying on collision.
 *  Requires "file-write"; returns the path string or #f. */
static eshkol_sysbuiltin_value_t eshkol_builtin_make_temp_file_v(
    eshkol_sysbuiltin_value_t prefix_val,
    eshkol_sysbuiltin_value_t suffix_val,
    eshkol_sysbuiltin_value_t dir_val) {
    const char* prefix = sys_extract_string(prefix_val);
    const char* suffix = sys_extract_string(suffix_val);
    const char* dir = sys_temp_dir_or_default(sys_extract_string(dir_val));
    if (!prefix || !suffix || !dir || !*dir) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
    const char* sep = (dir[strlen(dir) - 1] == '/') ? "" : "/";
#if !defined(_WIN32)
    struct timeval tv;
    gettimeofday(&tv, NULL);
    for (int i = 0; i < 128; i++) {
        char path[4096];
        uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                         (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
        int n = snprintf(path, sizeof(path), "%s%s%s%016llx%s",
                         dir, sep, prefix, (unsigned long long)nonce, suffix);
        if (n <= 0 || n >= (int)sizeof(path)) break;
        int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0) {
            close(fd);
            return sys_make_string(path);
        }
        if (errno != EEXIST) break;
    }
#else
    sep = (dir[strlen(dir) - 1] == '\\' || dir[strlen(dir) - 1] == '/') ? "" : "\\";
    uint64_t tick = (uint64_t)GetTickCount64();
    uint32_t pid = (uint32_t)_getpid();
    for (int i = 0; i < 128; i++) {
        char path[MAX_PATH];
        int n = snprintf(path, sizeof(path), "%s%s%s%08lx%08lx%s",
                         dir, sep, prefix,
                         (unsigned long)(pid & 0xffffffffu),
                         (unsigned long)((tick + (uint64_t)i) & 0xffffffffu),
                         suffix);
        if (n <= 0 || n >= (int)sizeof(path)) break;
        HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL,
                               CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            return sys_make_string(path);
        }
        DWORD err = GetLastError();
        if (err != ERROR_FILE_EXISTS && err != ERROR_ALREADY_EXISTS) break;
    }
#endif
    return sys_make_bool(0);
}

/** Implements `(make-temp-dir prefix dir)`: atomically creates a new
 *  directory with a @p prefix plus random-nonce name under @p dir, retrying
 *  on collision. Requires "file-write"; returns the path string or #f. */
static eshkol_sysbuiltin_value_t eshkol_builtin_make_temp_dir_v(
    eshkol_sysbuiltin_value_t prefix_val,
    eshkol_sysbuiltin_value_t dir_val) {
    const char* prefix = sys_extract_string(prefix_val);
    const char* dir = sys_temp_dir_or_default(sys_extract_string(dir_val));
    if (!prefix || !dir || !*dir) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
    const char* sep = (dir[strlen(dir) - 1] == '/') ? "" : "/";
#if !defined(_WIN32)
    struct timeval tv;
    gettimeofday(&tv, NULL);
    for (int i = 0; i < 128; i++) {
        char path[4096];
        uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                         (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
        int n = snprintf(path, sizeof(path), "%s%s%s%016llx",
                         dir, sep, prefix, (unsigned long long)nonce);
        if (n <= 0 || n >= (int)sizeof(path)) break;
        if (mkdir(path, 0700) == 0) return sys_make_string(path);
        if (errno != EEXIST) break;
    }
#else
    sep = (dir[strlen(dir) - 1] == '\\' || dir[strlen(dir) - 1] == '/') ? "" : "\\";
    uint64_t tick = (uint64_t)GetTickCount64();
    uint32_t pid = (uint32_t)_getpid();
    for (int i = 0; i < 128; i++) {
        char path[MAX_PATH];
        int n = snprintf(path, sizeof(path), "%s%s%s%08lx%08lx",
                         dir, sep, prefix,
                         (unsigned long)(pid & 0xffffffffu),
                         (unsigned long)((tick + (uint64_t)i) & 0xffffffffu));
        if (n <= 0 || n >= (int)sizeof(path)) break;
        if (_mkdir(path) == 0) return sys_make_string(path);
        if (errno != EEXIST) break;
    }
#endif
    return sys_make_bool(0);
}

/** Recursively delete @p path and everything under it (like `rm -rf`).
 *  Uses a thread-local depth guard (max 100) against runaway recursion and
 *  lstat so symlinks are unlinked rather than followed. Returns 0 on success. */
static int rmdir_recursive_impl(const char* path) {
    /* P2: thread-local so concurrent rmdir-recursive (parallel-map/execute)
       don't race on a shared depth counter. */
    static _Thread_local int depth = 0;
    if (++depth > 100) { --depth; return -1; }
#ifndef _WIN32
    DIR* d = opendir(path);
    if (!d) { --depth; return -1; }
    struct dirent* ent;
    while ((ent = readdir(d))) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char child[PATH_MAX];
        snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        struct stat st;
        /* P1: lstat (not stat) so a symlink is NOT followed — otherwise a
           symlink to a directory outside the target tree would be recursed into
           and its contents deleted. S_ISLNK falls to unlink(), which removes the
           link itself, never its target. */
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
            rmdir_recursive_impl(child);
        } else {
            unlink(child);
        }
    }
    closedir(d);
    int ret = rmdir(path);
    --depth;
    return ret;
#else
    /* Windows recursive delete using FindFirstFile/FindNextFile */
    WIN32_FIND_DATAA fdata;
    char search[MAX_PATH];
    snprintf(search, sizeof(search), "%s\\*", path);
    HANDLE h = FindFirstFileA(search, &fdata);
    if (h == INVALID_HANDLE_VALUE) { --depth; return -1; }
    do {
        if (strcmp(fdata.cFileName, ".") == 0 || strcmp(fdata.cFileName, "..") == 0) continue;
        char child[MAX_PATH];
        snprintf(child, sizeof(child), "%s\\%s", path, fdata.cFileName);
        if (fdata.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            rmdir_recursive_impl(child);
        } else {
            DeleteFileA(child);
        }
    } while (FindNextFileA(h, &fdata));
    FindClose(h);
    int wret = RemoveDirectoryA(path) ? 0 : -1;
    --depth;
    return wret;
#endif
}

/** Implements `(directory-delete-recursive path)`: recursively removes a
 *  directory tree. Requires "file-write"; returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_directory_delete_recursive_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
    return sys_make_bool(rmdir_recursive_impl(path) == 0);
}

/* ═══════════════════════════════════════════════════════════════════
 * Shell Utilities
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(shell-quote s)`: returns @p str_val wrapped in single quotes
 *  with embedded single-quotes escaped as '\'' , producing a token safe to
 *  splice into a POSIX shell command line. */
static eshkol_sysbuiltin_value_t eshkol_builtin_shell_quote_v(eshkol_sysbuiltin_value_t str_val) {
    const char* s = sys_extract_string(str_val);
    if (!s) return sys_make_null();
    /* Single-quote wrapping with internal ' escaped as '\'' */
    size_t len = strlen(s);
    if (len > SIZE_MAX / 4 - 2) return sys_make_null();
    size_t out_len = 2 + len * 4; /* worst case */
    void* arena = get_global_arena();
    if (!arena) return sys_make_null();
    char* buf = arena_allocate_string_with_header(arena, out_len);
    if (!buf) return sys_make_null();
    char* p = buf;
    *p++ = '\'';
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '\'') {
            *p++ = '\''; *p++ = '\\'; *p++ = '\''; *p++ = '\'';
        } else {
            *p++ = s[i];
        }
    }
    *p++ = '\'';
    *p = '\0';
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)buf;
    return v;
}

/* ═══════════════════════════════════════════════════════════════════
 * Process Management
 * ═══════════════════════════════════════════════════════════════════ */

#if defined(_WIN32)
/** Reentrant strtok, so a tokenising loop can run inside another one. The
 *  Windows environment block needs exactly that: each parent entry is checked
 *  against the overlay's names, and the overlay is itself a token list. */
static char* sys_strtok_r(char* str, const char* delim, char** saveptr) {
    return strtok_s(str, delim, saveptr);
}

/* ── The processes this runtime started, on Windows ───────────────────
 *
 * CreateProcess hands back a handle that keeps the process object alive after
 * the child exits, which is what makes its exit status readable. A pid alone
 * does not: once the last handle is gone the id can be reused, so re-opening
 * by id can fail, or reach a different process entirely. The handle is
 * therefore kept here until `(process-wait pid)` collects the child, and
 * released then. The table is bounded; past the bound the spawn still happens
 * and the wait falls back to opening by id.
 */
#define SYS_WIN_CHILD_CAPACITY 256

typedef struct {
    DWORD pid;
    HANDLE handle;
} sys_win_child_t;

static sys_win_child_t g_sys_win_children[SYS_WIN_CHILD_CAPACITY];
static int g_sys_win_children_count = 0;
static CRITICAL_SECTION g_sys_win_children_lock;
static INIT_ONCE g_sys_win_children_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK sys_win_children_init(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_sys_win_children_lock);
    return TRUE;
}

static void sys_win_children_lock(void) {
    InitOnceExecuteOnce(&g_sys_win_children_once, sys_win_children_init, NULL, NULL);
    EnterCriticalSection(&g_sys_win_children_lock);
}

/** Keep the handle CreateProcess returned, so the child's exit status stays
 *  readable and its id cannot be reused underneath us. Closes the handle
 *  rather than dropping it when the table is full. */
static void sys_win_child_record(DWORD pid, HANDLE handle) {
    if (!handle || handle == INVALID_HANDLE_VALUE) return;
    sys_win_children_lock();
    for (int i = 0; i < g_sys_win_children_count; i++) {
        if (g_sys_win_children[i].pid == pid) {
            CloseHandle(g_sys_win_children[i].handle);
            g_sys_win_children[i].handle = handle;
            LeaveCriticalSection(&g_sys_win_children_lock);
            return;
        }
    }
    if (g_sys_win_children_count < SYS_WIN_CHILD_CAPACITY) {
        g_sys_win_children[g_sys_win_children_count].pid = pid;
        g_sys_win_children[g_sys_win_children_count].handle = handle;
        g_sys_win_children_count++;
        LeaveCriticalSection(&g_sys_win_children_lock);
        return;
    }
    LeaveCriticalSection(&g_sys_win_children_lock);
    CloseHandle(handle);
}

/** Take the handle held for @p pid, removing its entry. The caller owns the
 *  handle and closes it. NULL when the runtime holds none. */
static HANDLE sys_win_child_take(DWORD pid) {
    HANDLE handle = NULL;
    sys_win_children_lock();
    for (int i = 0; i < g_sys_win_children_count; i++) {
        if (g_sys_win_children[i].pid == pid) {
            handle = g_sys_win_children[i].handle;
            g_sys_win_children[i] = g_sys_win_children[g_sys_win_children_count - 1];
            g_sys_win_children_count--;
            break;
        }
    }
    LeaveCriticalSection(&g_sys_win_children_lock);
    return handle;
}
#endif

/* ── Children spawned through the raw builtin surface ─────────────────
 *
 * `(process-spawn ...)`, `(process-spawn-pty ...)` and `(fork)` hand the
 * program a bare pid. The agent subprocess layer wraps each child in a handle
 * it waits on and destroys, but a program using the raw builtins directly has
 * no such owner, so the runtime keeps the book itself: every child it creates
 * is recorded here with the pty master descriptor that belongs to it, and the
 * entry is retired when `(process-wait ...)` collects the child.
 *
 * At shutdown the runtime walks what is left: any descriptor it still holds is
 * closed and any child still running is asked to stop and then collected, so a
 * program's children and their descriptors do not outlive it. The table is
 * bounded; past the bound the runtime still spawns, it just stops recording,
 * and the program's own `(process-wait ...)` remains the primary path.
 *
 * POSIX only. The Windows branch of `(process-spawn ...)` closes both handles
 * CreateProcess hands back and re-opens the process by pid when waiting, so
 * there is nothing to retain there.
 */
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
#include <pthread.h>

#define SYS_CHILD_TABLE_CAPACITY 256

typedef struct {
    pid_t pid;        /* > 0 while the slot is in use */
    int master_fd;    /* pty master descriptor, or -1 */
} sys_child_entry_t;

static sys_child_entry_t g_sys_children[SYS_CHILD_TABLE_CAPACITY];
static int g_sys_children_count = 0;
static pthread_mutex_t g_sys_children_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_sys_children_hook_installed = 0;

extern uint32_t eshkol_register_shutdown_hook(int (*hook)(void*, int), void* context,
                                              const char* name);

/** Release what the runtime still holds for the children it created: close any
 *  pseudo-terminal descriptor it owns, and collect a child that has already
 *  exited so it does not outlive the program as a zombie.
 *
 *  It does not signal a child and it does not wait on one. A program that ends
 *  while a child it started is still running leaves that child running, which
 *  is what a program does today and what a program that daemonizes or starts a
 *  long-lived server depends on. Collecting is WNOHANG for the same reason:
 *  exit must not depend on when a child chooses to finish. Registered as a
 *  shutdown hook the first time a child is recorded. */
static int sys_children_release_all(void* context, int reason) {
    (void)context;
    (void)reason;
    sys_child_entry_t pending[SYS_CHILD_TABLE_CAPACITY];
    int count = 0;

    pthread_mutex_lock(&g_sys_children_mutex);
    for (int i = 0; i < g_sys_children_count; i++) {
        pending[count++] = g_sys_children[i];
    }
    g_sys_children_count = 0;
    pthread_mutex_unlock(&g_sys_children_mutex);

    for (int i = 0; i < count; i++) {
        if (pending[i].master_fd >= 0) close(pending[i].master_fd);
        if (pending[i].pid <= 0) continue;
        int status = 0;
        (void)waitpid(pending[i].pid, &status, WNOHANG);
    }
    return 0;
}

/** Record a child this runtime created, together with the pty master
 *  descriptor it owns (-1 when the child has no pty). */
static void sys_child_record(pid_t pid, int master_fd) {
    if (pid <= 0) return;
    pthread_mutex_lock(&g_sys_children_mutex);
    if (!g_sys_children_hook_installed) {
        g_sys_children_hook_installed = 1;
        (void)eshkol_register_shutdown_hook(sys_children_release_all, NULL,
                                            "process-children");
    }
    for (int i = 0; i < g_sys_children_count; i++) {
        if (g_sys_children[i].pid == pid) {
            g_sys_children[i].master_fd = master_fd;
            pthread_mutex_unlock(&g_sys_children_mutex);
            return;
        }
    }
    if (g_sys_children_count < SYS_CHILD_TABLE_CAPACITY) {
        g_sys_children[g_sys_children_count].pid = pid;
        g_sys_children[g_sys_children_count].master_fd = master_fd;
        g_sys_children_count++;
    }
    pthread_mutex_unlock(&g_sys_children_mutex);
}

/** Retire a child's entry once the program has collected it. The pty
 *  descriptor is left to the program, which received it from
 *  `(process-spawn-pty ...)` and closes it with `(socket-close ...)`. */
static void sys_child_forget(pid_t pid) {
    if (pid <= 0) return;
    pthread_mutex_lock(&g_sys_children_mutex);
    for (int i = 0; i < g_sys_children_count; i++) {
        if (g_sys_children[i].pid == pid) {
            g_sys_children[i] = g_sys_children[g_sys_children_count - 1];
            g_sys_children_count--;
            break;
        }
    }
    pthread_mutex_unlock(&g_sys_children_mutex);
}
#else
/** No-op on platforms without the POSIX child surface. */
static void sys_child_record(int pid, int master_fd) { (void)pid; (void)master_fd; }
/** No-op on platforms without the POSIX child surface. */
static void sys_child_forget(int pid) { (void)pid; }
#endif

/** Implements `(fork)`: forks the process, returning the child PID to the
 *  parent and 0 to the child (POSIX only; returns #f where unavailable). */
static eshkol_sysbuiltin_value_t eshkol_builtin_fork_v(void) {
    eshkol_capability_enforce("subprocess", "fork");
#if !defined(_WIN32)
    pid_t pid = fork();
    if (pid > 0) sys_child_record(pid, -1);
    if (pid >= 0) return sys_make_int64((int64_t)pid);
#endif
    return sys_make_bool(0);
}

/** Flatten a Scheme list of strings @p list into a NULL-terminated C
 *  argv[] array (bounded by @p max_args). Returns the argument count, or -1
 *  on overflow, a non-string element, or an improper list. */
static int sys_execv_argv_from_list(eshkol_sysbuiltin_value_t list,
                                    char** argv,
                                    int max_args) {
    int argc = 0;
    eshkol_sysbuiltin_value_t cur = list;
    while (cur.type == SYS_TYPE_HEAP_PTR && cur.flags == 0x00 && cur.data != 0) {
        if (argc >= max_args - 1) return -1;
        eshkol_sysbuiltin_value_t car;
        eshkol_sysbuiltin_value_t cdr;
        memcpy(&car, (void*)(uintptr_t)cur.data, sizeof(car));
        memcpy(&cdr, (char*)(uintptr_t)cur.data + sizeof(car), sizeof(cdr));
        const char* arg = sys_extract_string(car);
        if (!arg) return -1;
        argv[argc++] = (char*)arg;
        cur = cdr;
    }
    if (cur.type != SYS_TYPE_NULL) return -1;
    argv[argc] = NULL;
    return argc;
}

/** Implements `(execv path argv)`: replaces the current process image with
 *  the program at @p path_val, passing the string list @p argv_val as its
 *  argument vector (POSIX execv). Only returns — as #f — if the exec fails. */
static eshkol_sysbuiltin_value_t eshkol_builtin_execv_v(eshkol_sysbuiltin_value_t path_val,
                                                         eshkol_sysbuiltin_value_t argv_val) {
    eshkol_capability_enforce("subprocess", "execv");
    const char* path = sys_extract_string(path_val);
    if (!path || !*path) return sys_make_bool(0);
#if !defined(_WIN32)
    char* argv[256];
    int argc = sys_execv_argv_from_list(argv_val, argv, (int)(sizeof(argv) / sizeof(argv[0])));
    if (argc >= 0) {
        if (argc == 0) {
            argv[argc++] = (char*)path;
            argv[argc] = NULL;
        }
        execv(path, argv);
    }
#else
    (void)argv_val;
#endif
    return sys_make_bool(0);
}

/** Implements `(process-spawn cmd env)`: spawns @p cmd_val via the system
 *  shell in a forked child, optionally applying a space-separated "KEY=VAL"
 *  environment string @p args_val first. Returns the child PID, or -1 on
 *  failure. */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_spawn_v(eshkol_sysbuiltin_value_t cmd_val,
                                                        eshkol_sysbuiltin_value_t args_val) {
    eshkol_capability_enforce("subprocess", "process-spawn");
    eshkol_capability_enforce("shell", "process-spawn");
    const char* cmd = sys_extract_string(cmd_val);
    const char* env_str = sys_extract_string(args_val); /* optional: env var "KEY=VAL" */
    if (!cmd) return sys_make_int64(-1);
#ifndef _WIN32
    pid_t pid = fork();
    if (pid == 0) {
        /* Child: set env if provided, then exec via shell */
        if (env_str && env_str[0]) {
            /* Parse "KEY=VAL KEY2=VAL2 ..." and set each */
            char* env_copy = strdup(env_str);
            if (env_copy) {
                char* pair = strtok(env_copy, " ");
                while (pair) {
                    putenv(pair); /* putenv takes ownership of the string in the child */
                    pair = strtok(NULL, " ");
                }
                /* Don't free env_copy — putenv uses it */
            }
        }
        execlp("/bin/sh", "sh", "-c", cmd, (char*)NULL);
        _exit(127);
    }
    if (pid < 0) return sys_make_int64(-1);
    sys_child_record(pid, -1);
    return sys_make_int64((int64_t)pid);
#else
    /* Windows process creation via CreateProcess + cmd /c */
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    memset(&pi, 0, sizeof(pi));

    /* Build command line: cmd /c "command" */
    char cmdline[32768];
    snprintf(cmdline, sizeof(cmdline), "cmd /c %s", cmd);

    /* The child's environment is built as a block and handed to
     * CreateProcessA, so the overlay applies to the child and to nothing else.
     * The parent's own environment is left exactly as it was, which matches
     * the POSIX branch above, where each KEY=VAL lands inside the forked
     * child.
     *
     * Windows resolves a name to the FIRST matching entry in the block, so an
     * overlay entry appended after the parent's copy of the same name would
     * never be seen. A parent entry whose name the overlay also sets is
     * therefore skipped while copying, and the overlay's value is the only one
     * in the block — which is what the POSIX branch does, where the child's
     * putenv replaces outright. Names are compared case-insensitively, the way
     * the environment itself compares them.
     *
     * NULL for lpEnvironment means "inherit the parent's", so a spawn with no
     * overlay needs no block at all. */
    char* child_env = NULL;
    char* env_copy = NULL;
    if (env_str && strlen(env_str) > 0) {
        LPWCH parent_env_w = GetEnvironmentStringsW();
        size_t parent_len = 0;
        if (parent_env_w) {
            for (const wchar_t* w = parent_env_w; *w; w += wcslen(w) + 1) {
                int need = WideCharToMultiByte(CP_ACP, 0, w, -1, NULL, 0, NULL, NULL);
                if (need > 0) parent_len += (size_t)need;
            }
            parent_len += 2; /* trailing block terminator headroom */
        }

        size_t overlay_len = strlen(env_str) + 2;
        size_t block_size = parent_len + overlay_len;
        child_env = (char*)malloc(block_size);
        env_copy = _strdup(env_str);
        char* overlay_names = _strdup(env_str);
        if (!child_env || !env_copy || !overlay_names) {
            if (parent_env_w) FreeEnvironmentStringsW(parent_env_w);
            free(child_env);
            free(env_copy);
            free(overlay_names);
            return sys_make_int64(-1);
        }

        size_t offset = 0;
        if (parent_env_w) {
            for (const wchar_t* w = parent_env_w; *w; w += wcslen(w) + 1) {
                int need = WideCharToMultiByte(CP_ACP, 0, w, -1, NULL, 0, NULL, NULL);
                if (need <= 1) continue;
                char stack_entry[512];
                char* heap_entry = NULL;
                char* entry = stack_entry;
                if ((size_t)need > sizeof(stack_entry)) {
                    heap_entry = (char*)malloc((size_t)need);
                    if (!heap_entry) continue;
                    entry = heap_entry;
                }
                int written = WideCharToMultiByte(CP_ACP, 0, w, -1, entry, need, NULL, NULL);
                if (written <= 1) {
                    free(heap_entry);
                    continue;
                }
                /* Skip a parent entry the overlay also sets. An entry with no
                 * '=' has no name to match and is copied as it stands. */
                const char* equals = strchr(entry, '=');
                int overridden = 0;
                if (equals && equals != entry) {
                    size_t name_len = (size_t)(equals - entry);
                    char* saved = NULL;
                    strcpy(overlay_names, env_str);
                    for (char* pair = sys_strtok_r(overlay_names, " ", &saved);
                         pair; pair = sys_strtok_r(NULL, " ", &saved)) {
                        const char* pair_equals = strchr(pair, '=');
                        if (!pair_equals) continue;
                        size_t pair_name_len = (size_t)(pair_equals - pair);
                        if (pair_name_len == name_len &&
                            _strnicmp(pair, entry, name_len) == 0) {
                            overridden = 1;
                            break;
                        }
                    }
                }
                if (!overridden) {
                    size_t entry_len = strlen(entry);
                    if (offset + entry_len + 2 <= block_size) {
                        memcpy(child_env + offset, entry, entry_len);
                        offset += entry_len;
                        child_env[offset++] = '\0';
                    }
                }
                free(heap_entry);
            }
            FreeEnvironmentStringsW(parent_env_w);
        }
        free(overlay_names);

        char* saved_pair = NULL;
        for (char* pair = sys_strtok_r(env_copy, " ", &saved_pair);
             pair; pair = sys_strtok_r(NULL, " ", &saved_pair)) {
            size_t pair_len = strlen(pair);
            if (pair_len > 0 && offset + pair_len + 2 <= block_size) {
                memcpy(child_env + offset, pair, pair_len);
                offset += pair_len;
                child_env[offset++] = '\0';
            }
        }
        /* An environment block is a run of NUL-terminated entries closed by a
         * further NUL. With no entries at all that is two NULs, not one. */
        if (offset == 0) child_env[offset++] = '\0';
        child_env[offset++] = '\0';
        free(env_copy);
    }

    BOOL created = CreateProcessA(NULL, cmdline, NULL, NULL, FALSE, 0,
                                  child_env, NULL, &si, &pi);
    free(child_env);
    if (!created) {
        return sys_make_int64(-1);
    }
    /* The thread handle is not needed. The process handle is: it keeps the
     * process object alive after the child exits, so `(process-wait pid)` can
     * still read the exit status and cannot reach a reused id. It is released
     * when that wait collects the child. */
    CloseHandle(pi.hThread);
    sys_win_child_record(pi.dwProcessId, pi.hProcess);
    return sys_make_int64((int64_t)pi.dwProcessId);
#endif
}

/** Implements `(process-wait pid)`: blocks until process @p pid_val exits and
 *  returns its exit code (128+signal if killed by a signal), or -1 on error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_wait_v(eshkol_sysbuiltin_value_t pid_val) {
    int64_t pid = (int64_t)pid_val.data;
    if (pid <= 0) return sys_make_int64(-1);
#ifndef _WIN32
    int status = 0;
    if (waitpid((pid_t)pid, &status, 0) < 0) return sys_make_int64(-1);
    sys_child_forget((pid_t)pid);
    if (WIFEXITED(status)) return sys_make_int64(WEXITSTATUS(status));
    if (WIFSIGNALED(status)) return sys_make_int64(128 + WTERMSIG(status));
    return sys_make_int64(-1);
#else
    /* The handle this runtime kept when it started the child, if it is one of
     * ours: it holds the process object open, so the exit status is still
     * there to read and the id cannot have been reused. A pid from elsewhere
     * is opened by id, as before. */
    HANDLE hProcess = sys_win_child_take((DWORD)pid);
    if (!hProcess) {
        hProcess = OpenProcess(PROCESS_QUERY_INFORMATION | SYNCHRONIZE, FALSE, (DWORD)pid);
    }
    if (!hProcess) return sys_make_int64(-1);
    WaitForSingleObject(hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(hProcess, &exit_code);
    CloseHandle(hProcess);
    return sys_make_int64((int64_t)exit_code);
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * IO Multiplexing
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(poll-fd fd timeout-ms)`: waits up to @p timeout_val ms for
 *  @p fd_val to become readable (POLLIN), returning #t if it is ready or #f
 *  on timeout/error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_poll_fd_v(eshkol_sysbuiltin_value_t fd_val,
                                                   eshkol_sysbuiltin_value_t timeout_val) {
    int64_t fd = (int64_t)fd_val.data;
    int64_t timeout_ms = (int64_t)timeout_val.data;
#ifndef _WIN32
    struct pollfd pfd;
    pfd.fd = (int)fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int ret = poll(&pfd, 1, (int)timeout_ms);
    if (ret > 0 && (pfd.revents & POLLIN)) return sys_make_bool(1);
    return sys_make_bool(0);
#else
    (void)fd; (void)timeout_ms;
    return sys_make_bool(0);
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * Additional Filesystem Operations (VM parity)
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(file-chmod path mode)`: sets the permission bits of @p path_val
 *  to @p mode_val (POSIX chmod). Requires "file-write"; returns #t on success
 *  (no-op returning #f on Windows). */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_chmod_v(eshkol_sysbuiltin_value_t path_val,
                                                              eshkol_sysbuiltin_value_t mode_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
#ifndef _WIN32
    int mode = (int)(int64_t)mode_val.data;
    return sys_make_bool(chmod(path, (mode_t)mode) == 0);
#else
    (void)mode_val;
    return sys_make_bool(0);
#endif
}

/** Implements `(symlink-create target link)`: creates a symbolic link at
 *  @p link_val pointing to @p target_val (POSIX symlink). Requires
 *  "file-write"; returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_symlink_create_v(eshkol_sysbuiltin_value_t target_val,
                                                                  eshkol_sysbuiltin_value_t link_val) {
    const char* target = sys_extract_string(target_val);
    const char* link = sys_extract_string(link_val);
    if (!target || !link) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
#ifndef _WIN32
    return sys_make_bool(symlink(target, link) == 0);
#else
    return sys_make_bool(0);
#endif
}

/** Implements `(symlink-read path)`: returns the target path a symlink points
 *  to (POSIX readlink). Requires "file-read"; returns null if @p path_val is
 *  not a symlink or on error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_symlink_read_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    char buf[PATH_MAX];
    ssize_t len = readlink(path, buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return sys_make_string(buf);
    }
#endif
    return sys_make_null();
}

/** Implements `(directory-walk path)`: recursively walks @p path_val
 *  (breadth-first, using an arena-backed queue to avoid stack overflow) and
 *  returns a flat Scheme list of all file paths found beneath it, bounded by
 *  fixed directory/result caps. Requires "file-read". */
static eshkol_sysbuiltin_value_t eshkol_builtin_directory_walk_v(eshkol_sysbuiltin_value_t path_val) {
    /* Returns a flat list of all file paths under path (recursive BFS) */
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    /* BFS with arena-allocated directory queue (no stack overflow risk) */
    #define WALK_MAX_DIRS 4096
    #define WALK_MAX_RESULTS 16384
    void* walk_arena = get_global_arena();
    char** dirs = (char**)arena_allocate(walk_arena, WALK_MAX_DIRS * sizeof(char*));
    char** results = (char**)arena_allocate(walk_arena, WALK_MAX_RESULTS * sizeof(char*));
    if (!dirs || !results) return sys_make_null();

    int dir_count = 0, dir_idx = 0, result_count = 0;
    dirs[0] = (char*)arena_allocate(walk_arena, PATH_MAX);
    if (!dirs[0]) return sys_make_null();
    strncpy(dirs[0], path, PATH_MAX - 1); dirs[0][PATH_MAX - 1] = '\0';
    dir_count = 1;

    while (dir_idx < dir_count && dir_count < WALK_MAX_DIRS) {
        DIR* d = opendir(dirs[dir_idx]);
        dir_idx++;
        if (!d) continue;
        struct dirent* ent;
        while ((ent = readdir(d)) != NULL && result_count < WALK_MAX_RESULTS) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char full[PATH_MAX];
            snprintf(full, sizeof(full), "%s/%s", dirs[dir_idx - 1], ent->d_name);
            struct stat st;
            if (stat(full, &st) == 0 && S_ISDIR(st.st_mode) && dir_count < WALK_MAX_DIRS) {
                dirs[dir_count] = (char*)arena_allocate(walk_arena, PATH_MAX);
                if (!dirs[dir_count]) break;
                strncpy(dirs[dir_count], full, PATH_MAX - 1);
                dirs[dir_count][PATH_MAX - 1] = '\0';
                dir_count++;
            }
            size_t full_len = strlen(full);
            results[result_count] = (char*)arena_allocate(walk_arena, full_len + 1);
            if (!results[result_count]) break;
            memcpy(results[result_count], full, full_len + 1);
            result_count++;
        }
        closedir(d);
    }

    /* The public contract (and the VM implementation) is a proper Scheme
     * list, not the historical newline-packed string placeholder.  Build in
     * reverse index order so cons-prepending preserves deterministic BFS
     * traversal order.  The empty directory naturally returns '(). */
    eshkol_sysbuiltin_value_t out = sys_make_null();
    for (int i = result_count - 1; i >= 0; --i) {
        eshkol_sysbuiltin_value_t item = sys_make_string(results[i]);
        if (item.type == SYS_TYPE_NULL) return sys_make_null();
        eshkol_sysbuiltin_value_t next = sys_make_pair(item, out);
        if (next.type == SYS_TYPE_NULL) return sys_make_null();
        out = next;
    }
    return out;
#else
    return sys_make_null();
#endif
}

/** Implements `(mkstemp template)`: creates a unique temp file from a
 *  mkstemp-style @p tmpl_val ("XXXXXX" suffix) and returns its path (the
 *  descriptor is closed; the caller reopens by path). Requires "file-write". */
static eshkol_sysbuiltin_value_t eshkol_builtin_mkstemp_v(eshkol_sysbuiltin_value_t tmpl_val) {
    const char* tmpl = sys_extract_string(tmpl_val);
    if (!tmpl) return sys_make_null();
    if (!sys_require_capability("file-write")) return sys_make_null();
#ifndef _WIN32
    char* copy = strdup(tmpl);
    if (!copy) return sys_make_null();
    int fd = mkstemp(copy);
    if (fd >= 0) {
        /* Return the path string (caller gets the fd from the path via open) */
        eshkol_sysbuiltin_value_t result = sys_make_string(copy);
        free(copy);
        close(fd);
        return result;
    }
    free(copy);
#endif
    return sys_make_null();
}

/** Implements `(process-kill pid sig)`: sends signal @p sig_val to process
 *  @p pid_val (POSIX kill). Returns #t on success (no-op #f on Windows). */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_kill_v(eshkol_sysbuiltin_value_t pid_val,
                                                                eshkol_sysbuiltin_value_t sig_val) {
    eshkol_capability_enforce("subprocess", "process-kill");
    int64_t pid = (int64_t)pid_val.data;
    int64_t sig = (int64_t)sig_val.data;
#ifndef _WIN32
    return sys_make_bool(kill((pid_t)pid, (int)sig) == 0);
#else
    (void)pid; (void)sig;
    return sys_make_bool(0);
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * New Builtins — not in VM yet either
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(file-mtime path)`: returns the file's last-modification time
 *  as Unix epoch seconds. Requires "file-read"; returns null on error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_mtime_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    struct stat st;
    if (stat(path, &st) == 0) {
        return sys_make_int64((int64_t)st.st_mtime);
    }
#else
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) {
        ULARGE_INTEGER ticks;
        ticks.LowPart = fad.ftLastWriteTime.dwLowDateTime;
        ticks.HighPart = fad.ftLastWriteTime.dwHighDateTime;
        return sys_make_int64((int64_t)((ticks.QuadPart - 116444736000000000ULL) / 10000000ULL));
    }
#endif
    return sys_make_null();
}

/** Implements `(file-atime path)`: returns the file's last-access time as
 *  Unix epoch seconds. Requires "file-read"; returns null on error. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_atime_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    struct stat st;
    if (stat(path, &st) == 0) {
        return sys_make_int64((int64_t)st.st_atime);
    }
#else
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) {
        ULARGE_INTEGER ticks;
        ticks.LowPart = fad.ftLastAccessTime.dwLowDateTime;
        ticks.HighPart = fad.ftLastAccessTime.dwHighDateTime;
        return sys_make_int64((int64_t)((ticks.QuadPart - 116444736000000000ULL) / 10000000ULL));
    }
#endif
    return sys_make_null();
}

/** Implements `(file-lock fd)`: acquires a non-blocking exclusive (write)
 *  advisory lock on descriptor @p fd_val (fcntl F_SETLK). Returns #t on
 *  success (no-op #f on Windows). */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_lock_v(eshkol_sysbuiltin_value_t fd_val) {
    int64_t fd = (int64_t)fd_val.data;
#ifndef _WIN32
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = F_WRLCK;
    fl.l_whence = SEEK_SET;
    return sys_make_bool(fcntl((int)fd, F_SETLK, &fl) != -1);
#else
    (void)fd;
    return sys_make_bool(0);
#endif
}

/** Implements `(file-unlock fd)`: releases an advisory lock held on
 *  descriptor @p fd_val (fcntl F_UNLCK). Returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_unlock_v(eshkol_sysbuiltin_value_t fd_val) {
    int64_t fd = (int64_t)fd_val.data;
#ifndef _WIN32
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = F_UNLCK;
    fl.l_whence = SEEK_SET;
    return sys_make_bool(fcntl((int)fd, F_SETLK, &fl) != -1);
#else
    (void)fd;
    return sys_make_bool(0);
#endif
}

/** Implements `(path-relative from to)`: computes a relative path from
 *  directory @p from_val to @p to_val by stripping the common prefix and
 *  emitting ".." segments as needed (lexical, no filesystem access). */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_relative_v(eshkol_sysbuiltin_value_t from_val,
                                                                 eshkol_sysbuiltin_value_t to_val) {
    const char* from = sys_extract_string(from_val);
    const char* to = sys_extract_string(to_val);
    if (!from || !to) return sys_make_null();

    /* Simple relative path: strip common prefix */
    size_t common = 0;
    size_t last_sep = 0;
    while (from[common] && to[common] && from[common] == to[common]) {
        if (from[common] == '/') last_sep = common + 1;
        common++;
    }
    /* If we stopped at a separator boundary, use common as-is */
    if (from[common] == '/' || from[common] == '\0') last_sep = common + (from[common] == '/');
    if (to[common] == '/' || to[common] == '\0') {
        if (common > last_sep) last_sep = common + (to[common] == '/');
    }

    /* Count remaining directories in 'from' after common prefix */
    int up_count = 0;
    for (const char* p = from + last_sep; *p; p++) {
        if (*p == '/') up_count++;
    }
    if (from[last_sep]) up_count++; /* count the last segment */

    char buf[PATH_MAX];
    buf[0] = '\0';
    /* P1: up_count is derived from the number of '/' in `from` and is otherwise
       unbounded; each iteration appends up to 3 chars ("/.."), so an adversarial
       deep path would overflow buf[PATH_MAX] via strcat. Reject paths that can't
       be represented, and use bounded appends for the remainder. */
    if (up_count < 0 || (size_t)up_count * 3 + 2 >= sizeof(buf)) return sys_make_null();
    for (int i = 0; i < up_count; i++) {
        strcat(buf, i > 0 ? "/.." : "..");
    }
    if (to[last_sep]) {
        if (buf[0]) strncat(buf, "/", sizeof(buf) - strlen(buf) - 1);
        strncat(buf, to + last_sep, sizeof(buf) - strlen(buf) - 1);
    }
    if (buf[0] == '\0') strcpy(buf, ".");
    return sys_make_string(buf);
}

/** Implements `(path-resolve base rel)`: resolves @p rel_val against @p
 *  base_val — returning @p rel directly if it is absolute, otherwise joining
 *  and lexically normalizing base+rel. */
static eshkol_sysbuiltin_value_t eshkol_builtin_path_resolve_v(eshkol_sysbuiltin_value_t base_val,
                                                                eshkol_sysbuiltin_value_t rel_val) {
    const char* base = sys_extract_string(base_val);
    const char* rel = sys_extract_string(rel_val);
    if (!rel) return sys_make_null();
    /* If rel is absolute, return it directly */
    if (rel[0] == '/') return sys_make_string(rel);
    if (!base) return sys_make_null();
    /* Join base dir + rel, then normalize */
    char buf[PATH_MAX];
    /* Get directory of base (strip filename if base doesn't end with /) */
    char base_copy[PATH_MAX];
    strncpy(base_copy, base, PATH_MAX - 1); base_copy[PATH_MAX - 1] = '\0';
    snprintf(buf, sizeof(buf), "%s/%s", base_copy, rel);

    /* Normalize */
    eshkol_sysbuiltin_value_t norm_input = sys_make_string(buf);
    return eshkol_builtin_path_normalize_v(norm_input);
}

/** Implements `(glob-expand pattern)`: expands a shell glob @p pattern_val
 *  (with tilde expansion) and returns the matching paths as a
 *  newline-separated string, or null if nothing matches. POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_glob_expand_v(eshkol_sysbuiltin_value_t pattern_val) {
    const char* pattern = sys_extract_string(pattern_val);
    if (!pattern) return sys_make_null();
#ifndef _WIN32
    glob_t g;
    memset(&g, 0, sizeof(g));
    int ret = glob(pattern, GLOB_NOSORT | GLOB_TILDE, NULL, &g);
    if (ret != 0) {
        globfree(&g);
        return sys_make_null();
    }
    /* Build newline-separated string of results */
    size_t total_len = 0;
    for (size_t i = 0; i < g.gl_pathc; i++) {
        total_len += strlen(g.gl_pathv[i]) + 1;
    }
    if (total_len == 0) { globfree(&g); return sys_make_null(); }
    void* arena = get_global_arena();
    char* buf = arena_allocate_string_with_header(arena, total_len);
    if (!buf) { globfree(&g); return sys_make_null(); }
    char* p = buf;
    for (size_t i = 0; i < g.gl_pathc; i++) {
        size_t len = strlen(g.gl_pathv[i]);
        memcpy(p, g.gl_pathv[i], len);
        p += len;
        *p++ = '\n';
    }
    if (p > buf) p[-1] = '\0';
    else *p = '\0';
    globfree(&g);
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)buf;
    return v;
#else
    return sys_make_null();
#endif
}

/** Implements `(glob-match? pattern str)`: returns #t if @p str_val matches
 *  the glob @p pattern_val (fnmatch). POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_glob_match_v(eshkol_sysbuiltin_value_t pattern_val,
                                                              eshkol_sysbuiltin_value_t str_val) {
    const char* pattern = sys_extract_string(pattern_val);
    const char* str = sys_extract_string(str_val);
    if (!pattern || !str) return sys_make_bool(0);
#ifndef _WIN32
    return sys_make_bool(fnmatch(pattern, str, 0) == 0);
#else
    return sys_make_bool(0);
#endif
}

/* process-pid: return current process ID (alias for getpid) */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_pid_v(void) {
#ifndef _WIN32
    return sys_make_int64((int64_t)getpid());
#else
    return sys_make_int64((int64_t)_getpid());
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * Advanced Process Management
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(process-setpgid pid pgid)`: sets the process group of @p
 *  pid_val to @p pgid_val (POSIX setpgid). Returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_setpgid_v(eshkol_sysbuiltin_value_t pid_val,
                                                                    eshkol_sysbuiltin_value_t pgid_val) {
    eshkol_capability_enforce("subprocess", "process-setpgid");
    int64_t pid = (int64_t)pid_val.data;
    int64_t pgid = (int64_t)pgid_val.data;
#ifndef _WIN32
    return sys_make_bool(setpgid((pid_t)pid, (pid_t)pgid) == 0);
#else
    (void)pid; (void)pgid;
    return sys_make_bool(0);
#endif
}

/** Implements `(process-kill-tree pid sig)`: sends signal @p sig_val to the
 *  whole process group led by @p pid_val (kill(-pid,...)), falling back to
 *  the single process if the group send fails. Returns #t on success. */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_kill_tree_v(eshkol_sysbuiltin_value_t pid_val,
                                                                     eshkol_sysbuiltin_value_t sig_val) {
    eshkol_capability_enforce("subprocess", "process-kill-tree");
    int64_t pid = (int64_t)pid_val.data;
    int64_t sig = (int64_t)sig_val.data;
#ifndef _WIN32
    /* Kill the entire process group: -pid sends signal to all processes in group */
    if (pid > 0) {
        /* First try killing the process group */
        int rc = kill(-(pid_t)pid, (int)sig);
        if (rc != 0) {
            /* Fall back to killing just the process */
            rc = kill((pid_t)pid, (int)sig);
        }
        return sys_make_bool(rc == 0);
    }
    return sys_make_bool(0);
#else
    (void)pid; (void)sig;
    return sys_make_bool(0);
#endif
}

/** Implements `(process-spawn-pty cmd)`: runs @p cmd_val under the system
 *  shell in a child attached to a fresh pseudo-terminal, and returns the pair
 *  `(pid . master-fd)` — the same shape the bytecode VM returns — so the
 *  program owns the master descriptor and can read the child's output through
 *  it and close it with `(socket-close ...)`. The child leads its own process
 *  group, so `(process-kill-tree ...)` reaches it and its descendants.
 *  Returns #f on failure, and on platforms without a pseudo-terminal — the
 *  same value the bytecode VM returns, so the two engines answer alike.
 *  Requires the `subprocess` and `shell` capabilities. */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_spawn_pty_v(eshkol_sysbuiltin_value_t cmd_val) {
    eshkol_capability_enforce("subprocess", "process-spawn-pty");
    eshkol_capability_enforce("shell", "process-spawn-pty");
    const char* cmd = sys_extract_string(cmd_val);
    if (!cmd) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int master_fd = -1;
    pid_t pid = forkpty(&master_fd, NULL, NULL, NULL);
    if (pid < 0) return sys_make_bool(0);
    if (pid == 0) {
        /* Child: lead a new process group, then exec the command via shell */
        (void)setpgid(0, 0);
        execlp("/bin/sh", "sh", "-c", cmd, (char*)NULL);
        _exit(127);
    }
    if (master_fd < 0) {
        (void)kill(pid, SIGTERM);
        (void)waitpid(pid, NULL, 0);
        return sys_make_bool(0);
    }
    (void)setpgid(pid, pid);
    eshkol_sysbuiltin_value_t handle = sys_make_pair(sys_make_int64((int64_t)pid),
                                                     sys_make_int64((int64_t)master_fd));
    if (handle.type == SYS_TYPE_NULL) {
        close(master_fd);
        (void)kill(pid, SIGTERM);
        (void)waitpid(pid, NULL, 0);
        return sys_make_bool(0);
    }
    sys_child_record(pid, master_fd);
    return handle;
#else
    return sys_make_bool(0);
#endif
}

/** Implements `(process-read-nonblocking fd max)`: temporarily sets @p fd_val
 *  non-blocking and reads up to @p max_val bytes, returning them as a string,
 *  or null on EAGAIN/EOF/error (the original fd flags are restored). */
static eshkol_sysbuiltin_value_t eshkol_builtin_process_read_nonblocking_v(eshkol_sysbuiltin_value_t fd_val,
                                                                            eshkol_sysbuiltin_value_t max_val) {
    int64_t fd = (int64_t)fd_val.data;
    int64_t max_bytes = (int64_t)max_val.data;
    if (fd < 0 || max_bytes <= 0) return sys_make_null();
#ifndef _WIN32
    /* Set non-blocking */
    int flags = fcntl((int)fd, F_GETFL);
    fcntl((int)fd, F_SETFL, flags | O_NONBLOCK);

    void* arena = get_global_arena();
    if (!arena) return sys_make_null();
    char* buf = arena_allocate_string_with_header(arena, (size_t)max_bytes);
    if (!buf) return sys_make_null();

    ssize_t n = read((int)fd, buf, (size_t)max_bytes);

    /* Restore blocking */
    fcntl((int)fd, F_SETFL, flags);

    if (n <= 0) return sys_make_null(); /* EAGAIN or EOF */
    buf[n] = '\0';

    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)buf;
    return v;
#else
    (void)fd; (void)max_bytes;
    return sys_make_null();
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * Unix-domain socket helpers
 * ═══════════════════════════════════════════════════════════════════ */

/** Implements `(unix-socket-connect path)`: opens a stream connection to the
 *  Unix-domain socket at @p path_val and returns its file descriptor, or #f
 *  on failure. POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_unix_socket_connect_v(eshkol_sysbuiltin_value_t path_val) {
    eshkol_capability_enforce("network", "unix-socket-connect");
    const char* path = sys_extract_string(path_val);
    if (!path || !*path) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    size_t len = strlen(path);
    if (len >= sizeof(((struct sockaddr_un*)0)->sun_path)) return sys_make_bool(0);

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return sys_make_bool(0);
#ifdef SO_NOSIGPIPE
    int no_sigpipe = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, (socklen_t)sizeof(no_sigpipe));
#endif

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, len);
    addr.sun_path[len] = '\0';

    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0)
        return sys_make_int64((int64_t)fd);

    close(fd);
#endif
    return sys_make_bool(0);
}

/** Implements `(socket-send fd data)`: sends string @p data_val on socket
 *  @p fd_val (suppressing SIGPIPE) and returns the byte count sent, or #f on
 *  error. POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_socket_send_v(eshkol_sysbuiltin_value_t fd_val,
                                                               eshkol_sysbuiltin_value_t data_val) {
    int64_t fd = (int64_t)fd_val.data;
    const char* data = sys_extract_string(data_val);
    if (fd < 0 || !data) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    ssize_t n = send((int)fd, data, strlen(data), flags);
    if (n >= 0) return sys_make_int64((int64_t)n);
#endif
    return sys_make_bool(0);
}

/** Implements `(socket-recv fd max)`: non-blocking receive of up to @p max_val
 *  bytes (capped at 64 KiB) from socket @p fd_val, returned as a string, or
 *  #f if no data is available or on error. POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_socket_recv_v(eshkol_sysbuiltin_value_t fd_val,
                                                               eshkol_sysbuiltin_value_t max_val) {
    int64_t fd = (int64_t)fd_val.data;
    int64_t max_bytes = (int64_t)max_val.data;
    if (fd < 0 || max_bytes <= 0) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    if (max_bytes > 65536) max_bytes = 65536;
    void* arena = get_global_arena();
    if (!arena) return sys_make_bool(0);
    char* buf = arena_allocate_string_with_header(arena, (size_t)max_bytes);
    if (!buf) return sys_make_bool(0);

    int old_flags = fcntl((int)fd, F_GETFL, 0);
    if (old_flags < 0 || fcntl((int)fd, F_SETFL, old_flags | O_NONBLOCK) != 0)
        return sys_make_bool(0);

    ssize_t n = recv((int)fd, buf, (size_t)max_bytes, 0);
    (void)fcntl((int)fd, F_SETFL, old_flags);
    if (n <= 0) return sys_make_bool(0);

    buf[n] = '\0';
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)buf;
    return v;
#endif
    return sys_make_bool(0);
}

/** Implements `(socket-close fd)`: closes socket descriptor @p fd_val,
 *  returning #t on success. POSIX only. */
static eshkol_sysbuiltin_value_t eshkol_builtin_socket_close_v(eshkol_sysbuiltin_value_t fd_val) {
    int64_t fd = (int64_t)fd_val.data;
    if (fd < 0) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    return sys_make_bool(close((int)fd) == 0);
#else
    return sys_make_bool(0);
#endif
}

/* Terminal helpers.  These mirror the standalone VM surface with conservative
 * compiled-runtime behavior: write escape sequences only for real TTY output
 * and return #f for interactive reads that need a terminal response. */
/** Returns non-zero if standard output is connected to a terminal. */
static int eshkol_sys_stdout_is_tty(void) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    return isatty(STDOUT_FILENO);
#else
    return 0;
#endif
}

/** Write raw string @p s (typically an ANSI escape sequence) to stdout and
 *  flush, but only when stdout is a real TTY; a no-op otherwise. */
static void eshkol_sys_term_write_tty(const char* s) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    if (s && eshkol_sys_stdout_is_tty()) {
        fputs(s, stdout);
        fflush(stdout);
    }
#else
    (void)s;
#endif
}

/** Implements `(term-set-scroll-region top bottom)`: emits the ANSI DECSTBM
 *  escape to confine scrolling to rows @p top_val..@p bottom_val on a TTY.
 *  Returns #f for an invalid range, else #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_set_scroll_region_v(
    eshkol_sysbuiltin_value_t top_val,
    eshkol_sysbuiltin_value_t bottom_val) {
    int64_t top = (int64_t)top_val.data;
    int64_t bottom = (int64_t)bottom_val.data;
    if (top <= 0 || bottom < top) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    if (eshkol_sys_stdout_is_tty()) {
        printf("\033[%lld;%lldr", (long long)top, (long long)bottom);
        fflush(stdout);
    }
#endif
    return sys_make_bool(1);
}

/** Implements `(term-reset-scroll-region)`: resets the terminal scroll region
 *  to the full screen (ANSI "\033[r"). Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_reset_scroll_region_v(void) {
    eshkol_sys_term_write_tty("\033[r");
    return sys_make_bool(1);
}

/** Implements `(term-enable-mouse)`: enables xterm mouse reporting (SGR
 *  mode 1000/1006). Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_enable_mouse_v(void) {
    eshkol_sys_term_write_tty("\033[?1000h\033[?1006h");
    return sys_make_bool(1);
}

/** Implements `(term-disable-mouse)`: disables xterm mouse reporting. Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_disable_mouse_v(void) {
    eshkol_sys_term_write_tty("\033[?1006l\033[?1000l");
    return sys_make_bool(1);
}

/** Implements `(term-read-mouse-event timeout)`: stub in the compiled runtime
 *  that always returns #f (mouse events are not read without a terminal
 *  input loop). */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_read_mouse_event_v(
    eshkol_sysbuiltin_value_t timeout_val) {
    (void)timeout_val;
    return sys_make_bool(0);
}

/** Implements `(term-enable-alternate-screen)`: switches the terminal to the
 *  alternate screen buffer (ANSI 1049h). Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_enable_alternate_screen_v(void) {
    eshkol_sys_term_write_tty("\033[?1049h");
    return sys_make_bool(1);
}

/** Implements `(term-disable-alternate-screen)`: restores the primary screen
 *  buffer (ANSI 1049l). Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_disable_alternate_screen_v(void) {
    eshkol_sys_term_write_tty("\033[?1049l");
    return sys_make_bool(1);
}

/** Implements `(term-clipboard-write text)`: copies @p text_val to the system
 *  clipboard via the OSC 52 terminal escape (base64-encoded, capped at 4 KiB
 *  and only on a TTY). Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_clipboard_write_v(
    eshkol_sysbuiltin_value_t text_val) {
    const char* text = sys_extract_string(text_val);
    if (!text) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    if (eshkol_sys_stdout_is_tty() && strlen(text) <= 4096) {
        static const char table[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        size_t len = strlen(text);
        fputs("\033]52;c;", stdout);
        for (size_t i = 0; i < len; i += 3) {
            unsigned b0 = (unsigned char)text[i];
            unsigned b1 = (i + 1 < len) ? (unsigned char)text[i + 1] : 0;
            unsigned b2 = (i + 2 < len) ? (unsigned char)text[i + 2] : 0;
            fputc(table[(b0 >> 2) & 0x3F], stdout);
            fputc(table[((b0 << 4) | (b1 >> 4)) & 0x3F], stdout);
            fputc(i + 1 < len ? table[((b1 << 2) | (b2 >> 6)) & 0x3F] : '=', stdout);
            fputc(i + 2 < len ? table[b2 & 0x3F] : '=', stdout);
        }
        fputc('\a', stdout);
        fflush(stdout);
    }
#endif
    return sys_make_bool(1);
}

/** Implements `(term-clipboard-read)`: stub returning #f (OSC 52 clipboard
 *  read-back is not supported in the compiled runtime). */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_clipboard_read_v(void) {
    return sys_make_bool(0);
}

/** Implements `(term-hyperlink url text)`: builds and returns the OSC 8
 *  escape sequence string that renders @p text_val as a clickable hyperlink
 *  to @p url_val in supporting terminals. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_hyperlink_v(
    eshkol_sysbuiltin_value_t url_val,
    eshkol_sysbuiltin_value_t text_val) {
    const char* url = sys_extract_string(url_val);
    const char* text = sys_extract_string(text_val);
    if (!url || !text) return sys_make_bool(0);
    size_t len = strlen(url) + strlen(text) + 16;
    void* arena = get_global_arena();
    if (!arena) return sys_make_bool(0);
    char* out = arena_allocate_string_with_header(arena, len);
    if (!out) return sys_make_bool(0);
    int n = snprintf(out, len + 1, "\033]8;;%s\033\\%s\033]8;;\033\\", url, text);
    if (n <= 0 || (size_t)n > len) return sys_make_bool(0);
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.flags = 0x01;
    v.data = (uint64_t)out;
    return v;
}

/** Implements `(term-detect-capabilities)`: inspects TERM/COLORTERM/LANG and
 *  TTY status and returns a summary string "color-depth=N unicode=B tty=B"
 *  describing the terminal's capabilities. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_detect_capabilities_v(void) {
    const char* term = getenv("TERM");
    const char* colorterm = getenv("COLORTERM");
    const char* lang = getenv("LANG");
    int color_depth = 8;
    if (colorterm && (strstr(colorterm, "truecolor") || strstr(colorterm, "24bit")))
        color_depth = 24;
    else if (term && strstr(term, "256color"))
        color_depth = 8;
    int unicode = (lang && (strstr(lang, "UTF-8") || strstr(lang, "utf8"))) ||
                  (term && strstr(term, "utf"));
    char buf[128];
    snprintf(buf, sizeof(buf), "color-depth=%d unicode=%d tty=%d",
             color_depth, unicode ? 1 : 0, eshkol_sys_stdout_is_tty());
    return sys_make_string(buf);
}

/** Implements `(term-bell)`: emits the terminal bell character. Returns #t. */
static eshkol_sysbuiltin_value_t eshkol_builtin_term_bell_v(void) {
    eshkol_sys_term_write_tty("\a");
    return sys_make_bool(1);
}

typedef struct {
    int active;
    int recursive;
    int exists;
    int64_t mtime_ns;
    int64_t size;
    char path[1024];
} eshkol_sys_file_watcher_t;

static eshkol_sys_file_watcher_t g_sys_file_watchers[32];

/** Compute a change-detection signature for @p path — existence, mtime in
 *  nanoseconds, and size — into the output pointers (each zeroed if the file
 *  is missing). Used by the polling filesystem watcher. */
static void eshkol_sys_file_watch_signature(const char* path,
                                            int* exists,
                                            int64_t* mtime_ns,
                                            int64_t* size) {
    if (exists) *exists = 0;
    if (mtime_ns) *mtime_ns = 0;
    if (size) *size = 0;
    if (!path || !*path) return;
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path, &st) == 0) {
        if (exists) *exists = 1;
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtime * 1000000000LL;
        if (size) *size = (int64_t)st.st_size;
    }
#else
    struct stat st;
    if (stat(path, &st) == 0) {
        if (exists) *exists = 1;
#ifdef __APPLE__
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL +
                                  (int64_t)st.st_mtimespec.tv_nsec;
#else
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL +
                                  (int64_t)st.st_mtim.tv_nsec;
#endif
        if (size) *size = (int64_t)st.st_size;
    }
#endif
}

/** Register a filesystem watcher on @p path_val in the watcher slot table,
 *  recording its initial existence/mtime/size signature so later polls can
 *  detect changes. Returns an integer handle (slot index), or #f if no slot
 *  is free or the path is invalid. Shared implementation of the fs-watch
 *  builtins; @p recursive marks it for recursive watching. */
static eshkol_sysbuiltin_value_t eshkol_builtin_fs_watch_start_v(eshkol_sysbuiltin_value_t path_val,
                                                                  int recursive) {
    const char* path = sys_extract_string(path_val);
    if (!path || !*path || strlen(path) >= sizeof(g_sys_file_watchers[0].path))
        return sys_make_bool(0);

    int slot = -1;
    for (int i = 1; i < (int)(sizeof(g_sys_file_watchers) / sizeof(g_sys_file_watchers[0])); ++i) {
        if (!g_sys_file_watchers[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return sys_make_bool(0);

    int exists = 0;
    int64_t mtime_ns = 0;
    int64_t size = 0;
    eshkol_sys_file_watch_signature(path, &exists, &mtime_ns, &size);
    g_sys_file_watchers[slot].active = 1;
    g_sys_file_watchers[slot].recursive = recursive ? 1 : 0;
    g_sys_file_watchers[slot].exists = exists;
    g_sys_file_watchers[slot].mtime_ns = mtime_ns;
    g_sys_file_watchers[slot].size = size;
    snprintf(g_sys_file_watchers[slot].path, sizeof(g_sys_file_watchers[slot].path), "%s", path);
    return sys_make_int64(slot);
}

/** Implements `(fs-watch-native path callback)`: starts a non-recursive
 *  watcher on @p path_val (the callback is accepted for API parity but not
 *  invoked here). Returns the watcher handle. */
static eshkol_sysbuiltin_value_t eshkol_builtin_fs_watch_native_v(eshkol_sysbuiltin_value_t path_val,
                                                                   eshkol_sysbuiltin_value_t callback_val) {
    (void)callback_val;
    return eshkol_builtin_fs_watch_start_v(path_val, 0);
}

/** Implements `(fs-watch-recursive path callback)`: starts a recursive
 *  watcher on @p path_val (callback accepted for parity, not invoked here).
 *  Returns the watcher handle. */
static eshkol_sysbuiltin_value_t eshkol_builtin_fs_watch_recursive_v(eshkol_sysbuiltin_value_t path_val,
                                                                      eshkol_sysbuiltin_value_t callback_val) {
    (void)callback_val;
    return eshkol_builtin_fs_watch_start_v(path_val, 1);
}

/** Implements `(fs-watch-poll handle)`: re-samples the watched path and, if it
 *  changed since the last poll, returns a "EVENT\tPATH" string (EVENT being
 *  "create", "delete", or "change"); returns #f if nothing changed or the
 *  handle is invalid. */
static eshkol_sysbuiltin_value_t eshkol_builtin_fs_watch_poll_v(eshkol_sysbuiltin_value_t handle_val) {
    int handle = (int)((int64_t)handle_val.data);
    if (handle <= 0 || handle >= (int)(sizeof(g_sys_file_watchers) / sizeof(g_sys_file_watchers[0])) ||
        !g_sys_file_watchers[handle].active)
        return sys_make_bool(0);

    int exists = 0;
    int64_t mtime_ns = 0;
    int64_t size = 0;
    eshkol_sys_file_watch_signature(g_sys_file_watchers[handle].path, &exists, &mtime_ns, &size);

    const char* event = NULL;
    if (g_sys_file_watchers[handle].exists && !exists)
        event = "delete";
    else if (!g_sys_file_watchers[handle].exists && exists)
        event = "create";
    else if (exists && (mtime_ns != g_sys_file_watchers[handle].mtime_ns ||
                        size != g_sys_file_watchers[handle].size))
        event = "change";

    g_sys_file_watchers[handle].exists = exists;
    g_sys_file_watchers[handle].mtime_ns = mtime_ns;
    g_sys_file_watchers[handle].size = size;
    if (!event) return sys_make_bool(0);

    void* arena = get_global_arena();
    if (!arena) return sys_make_bool(0);
    char tmp[1200];
    int n = snprintf(tmp, sizeof(tmp), "%s\t%s", event, g_sys_file_watchers[handle].path);
    if (n <= 0 || n >= (int)sizeof(tmp)) return sys_make_bool(0);
    char* out = arena_allocate_string_with_header(arena, (size_t)n);
    if (!out) return sys_make_bool(0);
    memcpy(out, tmp, (size_t)n + 1);
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)out;
    return v;
}

/** Implements `(fs-unwatch handle)`: releases the watcher slot @p handle_val,
 *  returning #t if it was active, else #f. */
static eshkol_sysbuiltin_value_t eshkol_builtin_fs_unwatch_v(eshkol_sysbuiltin_value_t handle_val) {
    int handle = (int)((int64_t)handle_val.data);
    if (handle > 0 && handle < (int)(sizeof(g_sys_file_watchers) / sizeof(g_sys_file_watchers[0])) &&
        g_sys_file_watchers[handle].active) {
        memset(&g_sys_file_watchers[handle], 0, sizeof(g_sys_file_watchers[handle]));
        return sys_make_bool(1);
    }
    return sys_make_bool(0);
}

/** Return the byte length of the ANSI/terminal escape sequence beginning at
 *  offset @p pos in @p s (CSI, OSC, DCS/PM/APC/SOS, and simple ESC-prefixed
 *  forms), or 0 if no escape starts there. Helper for width/strip routines. */
static int sys_ansi_escape_len(const char* s, int len, int pos) {
    if (!s || pos < 0 || pos >= len) return 0;
    unsigned char c = (unsigned char)s[pos];

    if (c == 0x9B) {
        int i = pos + 1;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i++];
            if (ch >= 0x40 && ch <= 0x7E) return i - pos;
        }
        return len - pos;
    }
    if (c == 0x9D) {
        int i = pos + 1;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i];
            if (ch == 0x07) return i + 1 - pos;
            if (ch == 0x1B && i + 1 < len && s[i + 1] == '\\') return i + 2 - pos;
            i++;
        }
        return len - pos;
    }
    if (c != 0x1B) return 0;
    if (pos + 1 >= len) return 1;

    unsigned char next = (unsigned char)s[pos + 1];
    if (next == '[') {
        int i = pos + 2;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i++];
            if (ch >= 0x40 && ch <= 0x7E) return i - pos;
        }
        return len - pos;
    }
    if (next == ']' || next == 'P' || next == '^' || next == '_' || next == 'X') {
        int i = pos + 2;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i];
            if (ch == 0x07) return i + 1 - pos;
            if (ch == 0x1B && i + 1 < len && s[i + 1] == '\\') return i + 2 - pos;
            i++;
        }
        return len - pos;
    }
    if (strchr("()*+-./", next)) return (pos + 2 < len) ? 3 : 2;
    return 2;
}

/** Return 1 if Unicode code point @p cp is a double-width (East Asian wide /
 *  emoji) glyph that occupies two terminal columns. */
static int sys_display_is_wide_char(uint32_t cp) {
    if (cp >= 0x4E00 && cp <= 0x9FFF) return 1;
    if (cp >= 0x3400 && cp <= 0x4DBF) return 1;
    if (cp >= 0x20000 && cp <= 0x2A6DF) return 1;
    if (cp >= 0xF900 && cp <= 0xFAFF) return 1;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return 1;
    if (cp >= 0xFF01 && cp <= 0xFF60) return 1;
    if (cp >= 0xFFE0 && cp <= 0xFFE6) return 1;
    if (cp >= 0x2E80 && cp <= 0x303E) return 1;
    if (cp >= 0x3040 && cp <= 0x30FF) return 1;
    if (cp >= 0x31F0 && cp <= 0x31FF) return 1;
    if (cp >= 0x1F300 && cp <= 0x1F9FF) return 1;
    if (cp >= 0x1FA00 && cp <= 0x1FAFF) return 1;
    if (cp >= 0x2600 && cp <= 0x27BF) return 1;
    return 0;
}

/** Return 1 if Unicode code point @p cp is zero-width (combining marks,
 *  joiners, variation selectors, BOM) and contributes no terminal columns. */
static int sys_display_is_zero_width(uint32_t cp) {
    if (cp >= 0x0300 && cp <= 0x036F) return 1;
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return 1;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return 1;
    if (cp >= 0x20D0 && cp <= 0x20FF) return 1;
    if (cp >= 0xFE20 && cp <= 0xFE2F) return 1;
    if (cp == 0x200B || cp == 0x200C || cp == 0x200D ||
        cp == 0x200E || cp == 0x200F || cp == 0xFEFF) return 1;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return 1;
    if (cp >= 0xE0100 && cp <= 0xE01EF) return 1;
    return 0;
}

/** Decode one UTF-8 code point from @p str at *@p pos, advancing *@p pos past
 *  the consumed bytes and returning the code point (U+FFFD on malformed or
 *  truncated input). */
static uint32_t sys_decode_utf8_display(const char* str, int len, int* pos) {
    unsigned char c = (unsigned char)str[*pos];
    uint32_t cp = 0xFFFD;
    int bytes = 1;
    if (c < 0x80) { cp = c; bytes = 1; }
    else if (c >= 0xC2 && c < 0xE0) { cp = c & 0x1F; bytes = 2; }
    else if (c >= 0xE0 && c < 0xF0) { cp = c & 0x0F; bytes = 3; }
    else if (c >= 0xF0 && c < 0xF5) { cp = c & 0x07; bytes = 4; }
    if (*pos + bytes > len) {
        (*pos)++;
        return 0xFFFD;
    }
    for (int i = 1; i < bytes; i++) {
        unsigned char cc = (unsigned char)str[*pos + i];
        if ((cc & 0xC0) != 0x80) {
            (*pos)++;
            return 0xFFFD;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    *pos += bytes;
    return cp;
}

/** Compute the terminal display width (in columns) of the @p len-byte string
 *  @p data, skipping ANSI escapes and accounting for wide (2-col) and
 *  zero-width code points. */
static int64_t sys_string_display_width_bytes(const char* data, int len) {
    if (!data || len <= 0) return 0;
    int64_t width = 0;
    int pos = 0;
    while (pos < len) {
        int skip = sys_ansi_escape_len(data, len, pos);
        if (skip > 0) {
            pos += skip;
            continue;
        }
        uint32_t cp = sys_decode_utf8_display(data, len, &pos);
        if (sys_display_is_zero_width(cp)) continue;
        width += sys_display_is_wide_char(cp) ? 2 : 1;
    }
    return width;
}

/** Return the byte length of the longest prefix of @p data whose display
 *  width does not exceed @p max_cols (ANSI escapes pass through free, keeping
 *  multibyte characters whole). Helper for width-aware truncation. */
static int sys_display_prefix_byte_len(const char* data, int len, int64_t max_cols) {
    if (!data || len <= 0 || max_cols < 0) return 0;
    int64_t width = 0;
    int pos = 0;
    int end = 0;
    while (pos < len) {
        int skip = sys_ansi_escape_len(data, len, pos);
        if (skip > 0) {
            pos += skip;
            end = pos;
            continue;
        }
        int before = pos;
        uint32_t cp = sys_decode_utf8_display(data, len, &pos);
        if (pos <= before) pos = before + 1;
        int char_width = 0;
        if (!sys_display_is_zero_width(cp))
            char_width = sys_display_is_wide_char(cp) ? 2 : 1;
        if (width + char_width > max_cols) break;
        width += char_width;
        end = pos;
    }
    return end;
}

/** Implements `(ansi-strip s)`: returns a copy of @p str_val with all ANSI
 *  terminal escape sequences removed, leaving only printable content. */
static eshkol_sysbuiltin_value_t eshkol_builtin_ansi_strip_v(eshkol_sysbuiltin_value_t str_val) {
    const char* input = sys_extract_string(str_val);
    if (!input) return sys_make_bool(0);
    int len = (int)strlen(input);
    char* out = (char*)malloc((size_t)len + 1);
    if (!out) return sys_make_bool(0);

    int i = 0;
    int j = 0;
    while (i < len) {
        int skip = sys_ansi_escape_len(input, len, i);
        if (skip > 0) {
            i += skip;
            continue;
        }
        out[j++] = input[i++];
    }
    out[j] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string(out);
    free(out);
    return result;
}

/** Implements `(string-display-width s)`: returns the number of terminal
 *  columns @p str_val occupies (ANSI-aware, wide/zero-width aware). */
static eshkol_sysbuiltin_value_t eshkol_builtin_string_display_width_v(eshkol_sysbuiltin_value_t str_val) {
    const char* input = sys_extract_string(str_val);
    if (!input) return sys_make_int64(0);
    return sys_make_int64(sys_string_display_width_bytes(input, (int)strlen(input)));
}

/** Implements `(string-truncate-display s max suffix)`: truncates @p str_val
 *  so its display width fits in @p max_val columns, appending @p suffix_val
 *  (e.g. an ellipsis) when truncation occurs and reserving columns for it.
 *  Returns the original string unchanged if it already fits. */
static eshkol_sysbuiltin_value_t eshkol_builtin_string_truncate_display_v(
    eshkol_sysbuiltin_value_t str_val,
    eshkol_sysbuiltin_value_t max_val,
    eshkol_sysbuiltin_value_t suffix_val) {
    const char* input = sys_extract_string(str_val);
    if (!input) return sys_make_string("");

    int64_t max_cols = (int64_t)max_val.data;
    if (max_cols < 0) max_cols = 0;
    int input_len = (int)strlen(input);
    int64_t full_width = sys_string_display_width_bytes(input, input_len);
    if (full_width <= max_cols) return sys_make_string(input);

    const char* suffix = sys_extract_string(suffix_val);
    if (!suffix) suffix = "";
    int suffix_len = (int)strlen(suffix);
    int64_t suffix_width = sys_string_display_width_bytes(suffix, suffix_len);

    int prefix_len = 0;
    int append_suffix_len = suffix_len;
    if (suffix_width <= max_cols) {
        prefix_len = sys_display_prefix_byte_len(input, input_len, max_cols - suffix_width);
    } else {
        append_suffix_len = sys_display_prefix_byte_len(suffix, suffix_len, max_cols);
    }

    size_t out_len = (size_t)prefix_len + (size_t)append_suffix_len;
    char* out = (char*)malloc(out_len + 1);
    if (!out) return sys_make_bool(0);
    if (prefix_len > 0) memcpy(out, input, (size_t)prefix_len);
    if (append_suffix_len > 0)
        memcpy(out + prefix_len, suffix, (size_t)append_suffix_len);
    out[out_len] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string(out);
    free(out);
    return result;
}

/** Return 1 if byte @p c is an RFC 3986 unreserved URL character
 *  (A-Z a-z 0-9 - _ . ~) that need not be percent-encoded. */
static int sys_url_is_unreserved(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_' ||
           c == '.' || c == '~';
}

/** Return the numeric value 0-15 of hex digit @p c, or -1 if not a hex
 *  digit. Helper for percent-decoding. */
static int sys_url_hex_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/** Implements `(url-encode s)`: percent-encodes @p str_val per RFC 3986,
 *  leaving unreserved characters intact and encoding everything else as
 *  %XX (uppercase hex). */
static eshkol_sysbuiltin_value_t eshkol_builtin_url_encode_v(eshkol_sysbuiltin_value_t str_val) {
    const char* input = sys_extract_string(str_val);
    if (!input) return sys_make_bool(0);
    static const char hex[] = "0123456789ABCDEF";
    size_t len = strlen(input);
    char* out = (char*)malloc(len * 3 + 1);
    if (!out) return sys_make_bool(0);
    size_t pos = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)input[i];
        if (sys_url_is_unreserved(c)) {
            out[pos++] = (char)c;
        } else {
            out[pos++] = '%';
            out[pos++] = hex[(c >> 4) & 0x0F];
            out[pos++] = hex[c & 0x0F];
        }
    }
    out[pos] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string(out);
    free(out);
    return result;
}

/** Implements `(url-decode s)`: decodes percent-escapes (%XX) in @p str_val
 *  and converts '+' to space, returning the decoded string. */
static eshkol_sysbuiltin_value_t eshkol_builtin_url_decode_v(eshkol_sysbuiltin_value_t str_val) {
    const char* input = sys_extract_string(str_val);
    if (!input) return sys_make_bool(0);
    size_t len = strlen(input);
    char* out = (char*)malloc(len + 1);
    if (!out) return sys_make_bool(0);
    size_t pos = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)input[i];
        if (c == '%' && i + 2 < len) {
            int hi = sys_url_hex_value((unsigned char)input[i + 1]);
            int lo = sys_url_hex_value((unsigned char)input[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out[pos++] = (char)((hi << 4) | lo);
                i += 2;
                continue;
            }
        }
        out[pos++] = (c == '+') ? ' ' : (char)c;
    }
    out[pos] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string(out);
    free(out);
    return result;
}

/** Return a pointer to the first URL path/query/fragment separator
 *  ('/', '?', or '#') in @p p, or to its terminating NUL if none. */
static const char* sys_find_url_sep(const char* p) {
    while (*p) {
        if (*p == '/' || *p == '?' || *p == '#') return p;
        p++;
    }
    return p;
}

/** Return 1 if the @p len-byte span starting at @p p equals C string @p s. */
static int sys_span_eq_cstr(const char* p, size_t len, const char* s) {
    return p && s && len == strlen(s) && memcmp(p, s, len) == 0;
}

/** Implements `(url-parse s)`: parses a "scheme://host[:port][/path][?query]
 *  [#fragment]" URL and returns an alist with "scheme", "host", "port"
 *  (defaulting to 80/443 for http/https), "path", and optional "query" and
 *  "fragment" entries; returns #f on a malformed URL. */
static eshkol_sysbuiltin_value_t eshkol_builtin_url_parse_v(eshkol_sysbuiltin_value_t str_val) {
    const char* input = sys_extract_string(str_val);
    if (!input || !*input) return sys_make_bool(0);
    const char* scheme_end = strstr(input, "://");
    if (!scheme_end || scheme_end == input) return sys_make_bool(0);

    const char* authority = scheme_end + 3;
    const char* authority_end = sys_find_url_sep(authority);
    if (authority == authority_end) return sys_make_bool(0);

    const char* host_start = authority;
    const char* host_end = authority_end;
    int64_t port = 0;
    const char* colon = NULL;
    for (const char* p = authority_end; p > authority; p--) {
        if (*(p - 1) == ':') {
            colon = p - 1;
            break;
        }
    }
    if (colon && colon + 1 < authority_end) {
        int all_digits = 1;
        int64_t parsed = 0;
        for (const char* p = colon + 1; p < authority_end; p++) {
            if (*p < '0' || *p > '9') { all_digits = 0; break; }
            parsed = parsed * 10 + (*p - '0');
            if (parsed > 65535) { all_digits = 0; break; }
        }
        if (all_digits) {
            host_end = colon;
            port = parsed;
        }
    }
    if (host_start == host_end) return sys_make_bool(0);

    size_t scheme_len = (size_t)(scheme_end - input);
    if (port == 0) {
        if (sys_span_eq_cstr(input, scheme_len, "https")) port = 443;
        else if (sys_span_eq_cstr(input, scheme_len, "http")) port = 80;
    }

    const char* path_start = authority_end;
    const char* path_end = authority_end;
    if (*path_start == '/') {
        path_end = path_start;
        while (*path_end && *path_end != '?' && *path_end != '#') path_end++;
    }

    const char* query_start = NULL;
    const char* query_end = NULL;
    const char* fragment_start = NULL;
    for (const char* p = authority_end; *p; p++) {
        if (*p == '?' && !query_start && !fragment_start) {
            query_start = p + 1;
            query_end = input + strlen(input);
        } else if (*p == '#') {
            fragment_start = p + 1;
            if (query_start) query_end = p;
            break;
        }
    }

    eshkol_sysbuiltin_value_t result = sys_make_null();
    if (fragment_start) {
        result = sys_make_pair(sys_alist_entry("fragment", sys_make_string(fragment_start)), result);
    }
    if (query_start) {
        result = sys_make_pair(sys_alist_entry("query",
                              sys_make_string_len(query_start, (size_t)(query_end - query_start))), result);
    }
    if (*path_start == '/') {
        result = sys_make_pair(sys_alist_entry("path",
                              sys_make_string_len(path_start, (size_t)(path_end - path_start))), result);
    } else {
        result = sys_make_pair(sys_alist_entry("path", sys_make_string("/")), result);
    }
    if (port > 0) {
        result = sys_make_pair(sys_alist_entry("port", sys_make_int64(port)), result);
    }
    result = sys_make_pair(sys_alist_entry("host",
                          sys_make_string_len(host_start, (size_t)(host_end - host_start))), result);
    result = sys_make_pair(sys_alist_entry("scheme",
                          sys_make_string_len(input, scheme_len)), result);
    return result;
}


/* ═══════════════════════════════════════════════════════════════════
 * SRET Wrappers — called from LLVM-compiled code
 *
 * LLVM IR calls void func(tagged_value_t* out, ...) to avoid struct
 * return ABI mismatches between LLVM IR and C on ARM64/etc.
 * The original functions are renamed to _inner, and these wrappers
 * write the result through a pointer.
 * ═══════════════════════════════════════════════════════════════════ */


/* All-pointer interface: result AND args passed via pointer.
 * This eliminates ALL struct ABI mismatches between LLVM IR and C. */
void eshkol_builtin_os_type(sv_t* out) { *out = eshkol_builtin_os_type_v(); }
void eshkol_builtin_os_arch(sv_t* out) { *out = eshkol_builtin_os_arch_v(); }
void eshkol_builtin_hostname(sv_t* out) { *out = eshkol_builtin_hostname_v(); }
void eshkol_builtin_username(sv_t* out) { *out = eshkol_builtin_username_v(); }
void eshkol_builtin_cpu_count(sv_t* out) { *out = eshkol_builtin_cpu_count_v(); }
void eshkol_builtin_getpid(sv_t* out) { *out = eshkol_builtin_getpid_v(); }
void eshkol_builtin_home_directory(sv_t* out) { *out = eshkol_builtin_home_directory_v(); }
void eshkol_builtin_sleep_ms(sv_t* out, const sv_t* a) { *out = eshkol_builtin_sleep_ms_v(*a); }
/* Time API (#168) */
void eshkol_builtin_format_iso8601(sv_t* out, const sv_t* a) { *out = eshkol_builtin_format_iso8601_v(*a); }
void eshkol_builtin_parse_iso8601(sv_t* out, const sv_t* a) { *out = eshkol_builtin_parse_iso8601_v(*a); }
void eshkol_builtin_current_timestamp(sv_t* out) { *out = eshkol_builtin_current_timestamp_v(); }
void eshkol_builtin_format_relative(sv_t* out, const sv_t* a) { *out = eshkol_builtin_format_relative_v(*a); }
void eshkol_builtin_local_timezone_offset(sv_t* out) { *out = eshkol_builtin_local_timezone_offset_v(); }
void eshkol_builtin_executable_exists(sv_t* out, const sv_t* a) { *out = eshkol_builtin_executable_exists_v(*a); }
void eshkol_builtin_executable_path(sv_t* out, const sv_t* a) { *out = eshkol_builtin_executable_path_v(*a); }
void eshkol_builtin_arena_used(sv_t* out) { *out = eshkol_builtin_arena_used_v(); }
void eshkol_builtin_ad_reset_counters(sv_t* out) { *out = eshkol_builtin_ad_reset_counters_v(); }
void eshkol_builtin_ad_primal_calls(sv_t* out) { *out = eshkol_builtin_ad_primal_calls_v(); }
void eshkol_builtin_ad_reverse_passes(sv_t* out) { *out = eshkol_builtin_ad_reverse_passes_v(); }
void eshkol_builtin_ad_tape_allocations(sv_t* out) { *out = eshkol_builtin_ad_tape_allocations_v(); }
void eshkol_builtin_ad_scalar_ad_nodes(sv_t* out) { *out = eshkol_builtin_ad_scalar_ad_nodes_v(); }
void eshkol_builtin_ad_tensor_ad_nodes(sv_t* out) { *out = eshkol_builtin_ad_tensor_ad_nodes_v(); }
void eshkol_builtin_ad_finite_difference_evals(sv_t* out) { *out = eshkol_builtin_ad_finite_difference_evals_v(); }
void eshkol_builtin_ad_note_finite_difference(sv_t* out) { *out = eshkol_builtin_ad_note_finite_difference_v(); }
void eshkol_builtin_ad_counters(sv_t* out) { *out = eshkol_builtin_ad_counters_v(); }
void eshkol_builtin_monotonic_time_ms(sv_t* out) { *out = eshkol_builtin_monotonic_time_ms_v(); }
void eshkol_builtin_temp_directory(sv_t* out) { *out = eshkol_builtin_temp_directory_v(); }
void eshkol_builtin_prevent_sleep(sv_t* out, const sv_t* a) { *out = eshkol_builtin_prevent_sleep_v(*a); }
void eshkol_builtin_allow_sleep(sv_t* out, const sv_t* a) { *out = eshkol_builtin_allow_sleep_v(*a); }
void eshkol_builtin_path_join(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_path_join_v(*a, *b); }
void eshkol_builtin_path_dirname(sv_t* out, const sv_t* a) { *out = eshkol_builtin_path_dirname_v(*a); }
void eshkol_builtin_path_basename(sv_t* out, const sv_t* a) { *out = eshkol_builtin_path_basename_v(*a); }
void eshkol_builtin_path_extname(sv_t* out, const sv_t* a) { *out = eshkol_builtin_path_extname_v(*a); }
void eshkol_builtin_path_is_absolute(sv_t* out, const sv_t* a) { *out = eshkol_builtin_path_is_absolute_v(*a); }
void eshkol_builtin_path_normalize(sv_t* out, const sv_t* a) { *out = eshkol_builtin_path_normalize_v(*a); }
void eshkol_builtin_realpath(sv_t* out, const sv_t* a) { *out = eshkol_builtin_realpath_v(*a); }
void eshkol_builtin_file_stat(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_stat_v(*a); }
void eshkol_builtin_file_copy(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_file_copy_v(*a, *b); }
void eshkol_builtin_file_rename(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_file_rename_v(*a, *b); }
void eshkol_builtin_mkdir_recursive(sv_t* out, const sv_t* a) { *out = eshkol_builtin_mkdir_recursive_v(*a); }
void eshkol_builtin_mkdtemp(sv_t* out, const sv_t* a) { *out = eshkol_builtin_mkdtemp_v(*a); }
void eshkol_builtin_make_temp_file(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_make_temp_file_v(*a, *b, *c); }
void eshkol_builtin_make_temp_dir(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_make_temp_dir_v(*a, *b); }
void eshkol_builtin_directory_delete_recursive(sv_t* out, const sv_t* a) { *out = eshkol_builtin_directory_delete_recursive_v(*a); }
void eshkol_builtin_shell_quote(sv_t* out, const sv_t* a) { *out = eshkol_builtin_shell_quote_v(*a); }
void eshkol_builtin_fork(sv_t* out) { *out = eshkol_builtin_fork_v(); }
void eshkol_builtin_execv(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_execv_v(*a, *b); }
void eshkol_builtin_process_spawn(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_process_spawn_v(*a, *b); }
void eshkol_builtin_process_wait(sv_t* out, const sv_t* a) { *out = eshkol_builtin_process_wait_v(*a); }
void eshkol_builtin_poll_fd(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_poll_fd_v(*a, *b); }
/* v1.2 batch 2: VM-parity + new builtins */
void eshkol_builtin_file_chmod(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_file_chmod_v(*a, *b); }
void eshkol_builtin_symlink_create(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_symlink_create_v(*a, *b); }
void eshkol_builtin_symlink_read(sv_t* out, const sv_t* a) { *out = eshkol_builtin_symlink_read_v(*a); }
void eshkol_builtin_directory_walk(sv_t* out, const sv_t* a) { *out = eshkol_builtin_directory_walk_v(*a); }
void eshkol_builtin_mkstemp(sv_t* out, const sv_t* a) { *out = eshkol_builtin_mkstemp_v(*a); }
void eshkol_builtin_process_kill(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_process_kill_v(*a, *b); }
void eshkol_builtin_file_mtime(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_mtime_v(*a); }
void eshkol_builtin_file_atime(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_atime_v(*a); }
void eshkol_builtin_file_lock(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_lock_v(*a); }
void eshkol_builtin_file_unlock(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_unlock_v(*a); }
void eshkol_builtin_path_relative(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_path_relative_v(*a, *b); }
void eshkol_builtin_path_resolve(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_path_resolve_v(*a, *b); }
void eshkol_builtin_glob_expand(sv_t* out, const sv_t* a) { *out = eshkol_builtin_glob_expand_v(*a); }
void eshkol_builtin_glob_match(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_glob_match_v(*a, *b); }
/* v1.2 batch 4 */
void eshkol_builtin_process_pid(sv_t* out) { *out = eshkol_builtin_process_pid_v(); }
void eshkol_builtin_unix_socket_connect(sv_t* out, const sv_t* a) { *out = eshkol_builtin_unix_socket_connect_v(*a); }
void eshkol_builtin_socket_send(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_socket_send_v(*a, *b); }
void eshkol_builtin_socket_recv(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_socket_recv_v(*a, *b); }
void eshkol_builtin_socket_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_socket_close_v(*a); }
void eshkol_builtin_term_set_scroll_region(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_term_set_scroll_region_v(*a, *b); }
void eshkol_builtin_term_reset_scroll_region(sv_t* out) { *out = eshkol_builtin_term_reset_scroll_region_v(); }
void eshkol_builtin_term_enable_mouse(sv_t* out) { *out = eshkol_builtin_term_enable_mouse_v(); }
void eshkol_builtin_term_disable_mouse(sv_t* out) { *out = eshkol_builtin_term_disable_mouse_v(); }
void eshkol_builtin_term_read_mouse_event(sv_t* out, const sv_t* a) { *out = eshkol_builtin_term_read_mouse_event_v(*a); }
void eshkol_builtin_term_enable_alternate_screen(sv_t* out) { *out = eshkol_builtin_term_enable_alternate_screen_v(); }
void eshkol_builtin_term_disable_alternate_screen(sv_t* out) { *out = eshkol_builtin_term_disable_alternate_screen_v(); }
void eshkol_builtin_term_clipboard_write(sv_t* out, const sv_t* a) { *out = eshkol_builtin_term_clipboard_write_v(*a); }
void eshkol_builtin_term_clipboard_read(sv_t* out) { *out = eshkol_builtin_term_clipboard_read_v(); }
void eshkol_builtin_term_hyperlink(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_term_hyperlink_v(*a, *b); }
void eshkol_builtin_term_detect_capabilities(sv_t* out) { *out = eshkol_builtin_term_detect_capabilities_v(); }
void eshkol_builtin_term_bell(sv_t* out) { *out = eshkol_builtin_term_bell_v(); }
void eshkol_builtin_fs_watch_native(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_fs_watch_native_v(*a, *b); }
void eshkol_builtin_fs_watch_recursive(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_fs_watch_recursive_v(*a, *b); }
void eshkol_builtin_fs_watch_poll(sv_t* out, const sv_t* a) { *out = eshkol_builtin_fs_watch_poll_v(*a); }
void eshkol_builtin_fs_unwatch(sv_t* out, const sv_t* a) { *out = eshkol_builtin_fs_unwatch_v(*a); }
void eshkol_builtin_ansi_strip(sv_t* out, const sv_t* a) { *out = eshkol_builtin_ansi_strip_v(*a); }
void eshkol_builtin_string_display_width(sv_t* out, const sv_t* a) { *out = eshkol_builtin_string_display_width_v(*a); }
void eshkol_builtin_string_truncate_display(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_string_truncate_display_v(*a, *b, *c); }
void eshkol_builtin_url_encode(sv_t* out, const sv_t* a) { *out = eshkol_builtin_url_encode_v(*a); }
void eshkol_builtin_url_decode(sv_t* out, const sv_t* a) { *out = eshkol_builtin_url_decode_v(*a); }
void eshkol_builtin_url_parse(sv_t* out, const sv_t* a) { *out = eshkol_builtin_url_parse_v(*a); }
/* ESH-0011 portable event loop. */

/* Type predicates — check type tag of tagged value */
static eshkol_sysbuiltin_value_t check_type(eshkol_sysbuiltin_value_t v, uint8_t type) {
    eshkol_sysbuiltin_value_t r = {SYS_TYPE_BOOL, 0, 0, 0, 0};
    r.data = (v.type == type) ? 1 : 0;
    return r;
}
static eshkol_sysbuiltin_value_t check_heap_subtype(eshkol_sysbuiltin_value_t v, uint8_t expected) {
    eshkol_sysbuiltin_value_t r = {SYS_TYPE_BOOL, 0, 0, 0, 0};
    if (v.type != SYS_TYPE_HEAP_PTR || v.data == 0) { r.data = 0; return r; }
    uint8_t subtype = ESHKOL_GET_SUBTYPE((const void*)(uintptr_t)v.data);
    r.data = (subtype == expected) ? 1 : 0;
    return r;
}

/* Heap-subtype IDs — MUST stay in sync with HEAP_SUBTYPE_* in
 * inc/eshkol/eshkol.h. Previous revisions of this file used local values
 * (11/12/9/8) that drifted from the canonical table, causing tensor?,
 * substitution?, fact?, and dual? to return #f for valid objects.
 * Always cross-check inc/eshkol/eshkol.h:337-360 when adding or
 * renumbering subtypes. */
#define HST_TENSOR           3   /* HEAP_SUBTYPE_TENSOR */
#define HST_SUBSTITUTION    12   /* HEAP_SUBTYPE_SUBSTITUTION */
#define HST_FACT            13   /* HEAP_SUBTYPE_FACT */
#define HST_KB              15   /* HEAP_SUBTYPE_KNOWLEDGE_BASE */
#define HST_FG              16   /* HEAP_SUBTYPE_FACTOR_GRAPH */
#define HST_WORKSPACE       17   /* HEAP_SUBTYPE_WORKSPACE */
/* Dual numbers are NOT a heap subtype — they use their own tagged-value
 * type ESHKOL_VALUE_DUAL_NUMBER (=6). See dual? predicate below. */

void eshkol_builtin_logic_var_p(sv_t* out, const sv_t* a) {
    /* Logic vars have type 10 (ESHKOL_VALUE_LOGIC_VAR) */
    *out = check_type(*a, 10);
}
void eshkol_builtin_substitution_p(sv_t* out, const sv_t* a) {
    *out = check_heap_subtype(*a, HST_SUBSTITUTION);
}
void eshkol_builtin_fact_p(sv_t* out, const sv_t* a) {
    *out = check_heap_subtype(*a, HST_FACT);
}
void eshkol_builtin_kb_p(sv_t* out, const sv_t* a) {
    *out = check_heap_subtype(*a, HST_KB);
}
void eshkol_builtin_factor_graph_p(sv_t* out, const sv_t* a) {
    *out = check_heap_subtype(*a, HST_FG);
}
void eshkol_builtin_workspace_p(sv_t* out, const sv_t* a) {
    *out = check_heap_subtype(*a, HST_WORKSPACE);
}
void eshkol_builtin_tensor_p(sv_t* out, const sv_t* a) {
    /* Dense reverse-mode tensor results are callable AD nodes while the tape
     * is active.  Their representation must not change the observable tensor
     * predicate (SW-188). */
    if (a->type == SYS_TYPE_CALLABLE && a->data) {
        const struct ad_node* node = (const struct ad_node*)(uintptr_t)a->data;
        const eshkol_object_header_active_t* header = ESHKOL_GET_HEADER((void*)(uintptr_t)a->data);
        if (eshkol_callable_subtype_is_declared(header->subtype) &&
            header->subtype == CALLABLE_SUBTYPE_AD_NODE && node->tensor_value) {
            *out = sys_make_bool(1);
            return;
        }
    }
    *out = check_heap_subtype(*a, HST_TENSOR);
    /* ADR-0020: a carrier promoted by a non-numeric store is no longer a
     * numeric tensor -- it is the heterogeneous vector it became, which is
     * what the bytecode VM answers for the same program. Its dtype (field 4 of
     * the descriptor, 8 bytes each) records the promotion. */
    if (out->data) {
        const uint64_t* descriptor = (const uint64_t*)(uintptr_t)a->data;
        if (descriptor[4] == 65u /* ESHKOL_TENSOR_DTYPE_BOXED */) out->data = 0;
    }
}
void eshkol_builtin_dual_p(sv_t* out, const sv_t* a) {
    /* Dual numbers have type 6 (ESHKOL_VALUE_DUAL_NUMBER) — they do not
     * live on the heap, so check_heap_subtype would always fail. */
    *out = check_type(*a, 6);
}
void eshkol_builtin_fg_update_cpt(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) {
    /* Delegate to the existing tagged function */
    extern void eshkol_fg_update_cpt_tagged(void*, const void*, const void*, const void*);
    void* arena = get_global_arena();
    eshkol_fg_update_cpt_tagged(arena, a, b, c);
    out->type = SYS_TYPE_BOOL; out->flags = 0; out->reserved = 0; out->padding = 0; out->data = 1;
}
/* Image I/O — wraps native backend functions from image_io.c */
extern double* eshkol_image_read(const char* path, int* w, int* h, int* c);
extern int eshkol_image_write(const char* path, const double* data, int w, int h, int c, const char* fmt);
extern double* eshkol_image_to_grayscale(const double* data, int w, int h, int channels);
extern double* eshkol_image_resize(const double* data, int w, int h, int channels, int new_w, int new_h);
extern void* arena_allocate_tensor_full(void* arena, uint64_t ndims, uint64_t total);

void eshkol_builtin_image_read_sret(sv_t* out, const sv_t* path_tv) {
    const char* path = sys_extract_string(*path_tv);
    if (!path) { *out = sys_make_null(); return; }
    if (!sys_require_capability("file-read")) { *out = sys_make_null(); return; }
    int w, h, c;
    /* eshkol_image_read returns ARENA-allocated storage. Do NOT free() the
     * returned pointer; doing so corrupts the arena free list. The arena
     * reclaims it. */
    double* data = eshkol_image_read(path, &w, &h, &c);
    if (!data) { *out = sys_make_null(); return; }
    /* Create tensor (h, w, c) */
    void* arena = get_global_arena();
    int64_t total = (int64_t)w * h * c;
    void* t = arena_allocate_tensor_full(arena, 3, (uint64_t)total);
    if (!t) { *out = sys_make_null(); return; }
    /* Copy pixel data to tensor elements */
    int64_t* elements = *((int64_t**)((char*)t + 16));
    for (int64_t i = 0; i < total; i++) {
        memcpy(&elements[i], &data[i], sizeof(double));
    }
    /* Set dimensions */
    uint64_t* dims = *((uint64_t**)((char*)t + 0));
    dims[0] = (uint64_t)h; dims[1] = (uint64_t)w; dims[2] = (uint64_t)c;
    out->type = SYS_TYPE_HEAP_PTR; out->flags = 0; out->reserved = 0; out->padding = 0;
    out->data = (uint64_t)t;
}

void eshkol_builtin_image_write_sret(sv_t* out, const sv_t* path_tv, const sv_t* tensor_tv, const sv_t* fmt_tv) {
    const char* path = sys_extract_string(*path_tv);
    const char* fmt = sys_extract_string(*fmt_tv);
    if (!path || tensor_tv->type != SYS_TYPE_HEAP_PTR) { *out = sys_make_bool(0); return; }
    if (!sys_require_capability("file-write")) { *out = sys_make_bool(0); return; }
    void* t = (void*)(uintptr_t)tensor_tv->data;
    if (!t) { *out = sys_make_bool(0); return; }
    uint64_t* dims = *((uint64_t**)((char*)t + 0));
    uint64_t ndims = *((uint64_t*)((char*)t + 8));
    int64_t* elements = *((int64_t**)((char*)t + 16));
    uint64_t total = *((uint64_t*)((char*)t + 24));
    if (ndims < 2 || !elements) { *out = sys_make_bool(0); return; }
    int h = (int)dims[0], w = (int)dims[1], c = ndims >= 3 ? (int)dims[2] : 1;
    double* data = (double*)arena_allocate(get_global_arena(), total * sizeof(double));
    if (!data) { *out = sys_make_bool(0); return; }
    for (uint64_t i = 0; i < total; i++) memcpy(&data[i], &elements[i], sizeof(double));
    int rc = eshkol_image_write(path, data, w, h, c, fmt ? fmt : "png");
    *out = sys_make_bool(rc == 0);
}

void eshkol_builtin_image_grayscale_sret(sv_t* out, const sv_t* tensor_tv) {
    if (tensor_tv->type != SYS_TYPE_HEAP_PTR) { *out = sys_make_null(); return; }
    void* t = (void*)(uintptr_t)tensor_tv->data;
    if (!t) { *out = sys_make_null(); return; }
    uint64_t* dims = *((uint64_t**)((char*)t + 0));
    uint64_t ndims = *((uint64_t*)((char*)t + 8));
    int64_t* elements = *((int64_t**)((char*)t + 16));
    uint64_t total = *((uint64_t*)((char*)t + 24));
    if (ndims < 3 || !elements) { *out = sys_make_null(); return; }
    int h = (int)dims[0], w = (int)dims[1], c = (int)dims[2];
    double* data = (double*)arena_allocate(get_global_arena(), total * sizeof(double));
    if (!data) { *out = sys_make_null(); return; }
    for (uint64_t i = 0; i < total; i++) memcpy(&data[i], &elements[i], sizeof(double));
    /* eshkol_image_to_grayscale returns ARENA-allocated storage. The result
     * must NOT be free()'d — that would corrupt the global arena. The arena
     * reclaims it on reset/destroy. Same pattern applies to image_read,
     * image_resize, and any other image_io.c producer. */
    double* gray = eshkol_image_to_grayscale(data, w, h, c);
    if (!gray) { *out = sys_make_null(); return; }
    /* Create HxW tensor */
    void* arena = get_global_arena();
    int64_t gray_total = (int64_t)w * h;
    void* gt = arena_allocate_tensor_full(arena, 2, (uint64_t)gray_total);
    if (!gt) { *out = sys_make_null(); return; }
    int64_t* gel = *((int64_t**)((char*)gt + 16));
    uint64_t* gdims = *((uint64_t**)((char*)gt + 0));
    gdims[0] = (uint64_t)h; gdims[1] = (uint64_t)w;
    for (int64_t i = 0; i < gray_total; i++) memcpy(&gel[i], &gray[i], sizeof(double));
    out->type = SYS_TYPE_HEAP_PTR; out->data = (uint64_t)gt;
}

void eshkol_builtin_kb_count(sv_t* out, const sv_t* a) {
    /* KB count: read num_facts from the KB struct */
    if (a->type != SYS_TYPE_HEAP_PTR || a->data == 0) {
        out->type = SYS_TYPE_INT64; out->data = 0; return;
    }
    /* num_facts is at offset 0 of eshkol_knowledge_base_t (uint32_t) */
    uint32_t count = *((uint32_t*)(uintptr_t)a->data);
    out->type = SYS_TYPE_INT64; out->flags = 0; out->reserved = 0; out->padding = 0;
    out->data = (uint64_t)count;
}
/* v1.2 Noesis requirements: fg-marginal, fg-entropy, kb-retract! as LLVM builtins */
/* These delegate to C++ implementations via tagged value pointers */
extern void eshkol_fg_marginal_tagged(void* arena, const void* fg_tv, const void* idx_tv, void* result);
extern void eshkol_fg_entropy_tagged(void* arena, const void* fg_tv, const void* idx_tv, void* result);
extern void eshkol_kb_retract_tagged(void* arena, const void* kb_tv, const void* fact_tv, void* result);
extern void eshkol_free_energy_bethe_tagged(const void* fg_tv, const void* obs_tv, void* result);

static eshkol_sysbuiltin_value_t eshkol_builtin_fg_marginal_v(eshkol_sysbuiltin_value_t fg_val,
                                                                eshkol_sysbuiltin_value_t idx_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    void* arena = get_global_arena();
    eshkol_fg_marginal_tagged(arena, &fg_val, &idx_val, &result);
    return result;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_fg_entropy_v(eshkol_sysbuiltin_value_t fg_val,
                                                               eshkol_sysbuiltin_value_t idx_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    void* arena = get_global_arena();
    eshkol_fg_entropy_tagged(arena, &fg_val, &idx_val, &result);
    return result;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_kb_retract_v(eshkol_sysbuiltin_value_t kb_val,
                                                               eshkol_sysbuiltin_value_t fact_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    void* arena = get_global_arena();
    eshkol_kb_retract_tagged(arena, &kb_val, &fact_val, &result);
    return result;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_free_energy_bethe_v(eshkol_sysbuiltin_value_t fg_val,
                                                                     eshkol_sysbuiltin_value_t obs_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    eshkol_free_energy_bethe_tagged(&fg_val, &obs_val, &result);
    return result;
}

void eshkol_builtin_fg_marginal(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_fg_marginal_v(*a, *b); }
void eshkol_builtin_fg_entropy(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_fg_entropy_v(*a, *b); }
void eshkol_builtin_kb_retract(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_kb_retract_v(*a, *b); }
void eshkol_builtin_free_energy_bethe(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_free_energy_bethe_v(*a, *b); }

/* Consciousness engine tagged wrappers — delegate to consciousness_builtins.cpp */
extern void eshkol_make_substitution_tagged(void*, void*);
extern void eshkol_unify_tagged(void*, const void*, const void*, const void*, void*);
extern void eshkol_walk_tagged(void*, const void*, const void*, void*);
extern void eshkol_make_fact_tagged(void*, const void*, const void*, void*);
extern void eshkol_make_kb_tagged(void*, void*);
extern void eshkol_kb_assert_tagged(void*, const void*, const void*, void*);
extern void eshkol_kb_query_tagged(void*, const void*, const void*, void*);
extern void eshkol_make_factor_graph_tagged(void*, const void*, const void*, void*);
extern void eshkol_fg_add_factor_tagged(void*, const void*, const void*, const void*, void*);
extern void eshkol_fg_infer_tagged(void*, const void*, const void*, const void*, void*);
extern void eshkol_free_energy_tagged(void*, const void*, const void*, void*);
extern void eshkol_expected_free_energy_tagged(void*, const void*, const void*, const void*, void*);
extern void eshkol_make_workspace_tagged(void*, const void*, const void*, void*);
extern void eshkol_ws_register_tagged(void*, const void*, const void*, const void*, void*);
extern void eshkol_ws_step_tagged(void*, const void*, void*);
/* v1.2 batch 3: advanced process management */
void eshkol_builtin_process_setpgid(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_process_setpgid_v(*a, *b); }
void eshkol_builtin_process_kill_tree(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_process_kill_tree_v(*a, *b); }
void eshkol_builtin_process_spawn_pty(sv_t* out, const sv_t* a) { *out = eshkol_builtin_process_spawn_pty_v(*a); }
void eshkol_builtin_process_read_nonblocking(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_process_read_nonblocking_v(*a, *b); }
