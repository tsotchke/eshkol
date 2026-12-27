#ifndef ESHKOL_SYSTEM_BUILTINS_INTERNAL_H
#define ESHKOL_SYSTEM_BUILTINS_INTERNAL_H

/*
 * system_builtins.c — C runtime functions for system/path/process builtins
 *
 * These are called from LLVM-compiled code via CALL_BUILTIN.
 * Each function takes tagged value arguments and returns a tagged value.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <time.h>   /* struct tm, gmtime_s/gmtime_r — used on every platform */
/* ESH-0187: arena introspection for the no-heap AD benchmark. Forward-declared
 * (not via arena_memory.h, which uses the C++/C23 `thread_local` spelling not
 * available in this C11 TU). get_global_arena is declared below near its other
 * uses; arena_get_used_memory is linked from lib/core/arena_memory.c. */
extern size_t arena_get_used_memory(const void* a);
#include <errno.h>
#include "model_io_atomic.h"
#include "eshkol/eshkol.h"
#include "eshkol/core/http_syntax.h"
#include "eshkol/core/websocket_handshake.h"

#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <dirent.h>
#include <libgen.h>
#include <limits.h>
#include <signal.h>
#include <poll.h>
#include <pwd.h>
#include <fcntl.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#ifndef ESHKOL_VM_WASM
#include <netdb.h>
#endif
#include <glob.h>
#include <fnmatch.h>
#ifndef ESHKOL_VM_WASM
#include <regex.h>
#endif
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif
#else
#include <windows.h>
#include <wchar.h>
#include <direct.h>
#include <process.h>
#include <sys/stat.h>
#include <io.h>
#include <fcntl.h> /* _O_BINARY / _O_NOINHERIT for the Windows _pipe() path. */
/* Windows POSIX compatibility:
 *   - <limits.h> on MSVC defines _MAX_PATH (260) but not PATH_MAX.
 *   - <libgen.h> (dirname/basename) does not exist on Windows.
 * We use a generous PATH_MAX (4096 matches Linux) for our own buffers,
 * and provide portable dirname/basename below. */
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#endif

/* Shortest round-trip double->text — shared with display / number->string so
 * the native `format` builtin (~a / ~f of a flonum) does not truncate to 6
 * significant figures (issue #310). */
#include "eshkol/core/dtoa_shortest.h"

/* Portable dirname/basename — POSIX-equivalent semantics on every platform.
 * POSIX dirname/basename are allowed to modify their argument and return a
 * pointer into it (or into a static buffer); ours always work in-place,
 * matching the POSIX modify-in-place behaviour our callers already expect.
 * Treats both '/' and '\\' as separators so they DTRT on Windows paths. */
/** Portable in-place dirname: truncates @p path to its directory component,
 *  treating both '/' and '\\' as separators. Returns "." if there is no
 *  directory part. Modifies the input buffer, matching POSIX dirname(3). */
static inline char* eshkol_portable_dirname(char* path) {
    if (!path || !*path) return (char*)".";
    size_t n = strlen(path);
    while (n > 1 && (path[n-1] == '/' || path[n-1] == '\\')) path[--n] = '\0';
    char* sep = NULL;
    for (size_t i = 0; i < n; i++) {
        if (path[i] == '/' || path[i] == '\\') sep = path + i;
    }
    if (!sep) { return (char*)"."; }
    if (sep == path) { path[1] = '\0'; return path; }
    *sep = '\0';
    return path;
}

/** Portable in-place basename: returns a pointer to the final path component
 *  of @p path (after the last '/' or '\\'), matching POSIX basename(3). */
static inline char* eshkol_portable_basename(char* path) {
    if (!path || !*path) return (char*)".";
    size_t n = strlen(path);
    while (n > 1 && (path[n-1] == '/' || path[n-1] == '\\')) path[--n] = '\0';
    char* sep = NULL;
    for (size_t i = 0; i < n; i++) {
        if (path[i] == '/' || path[i] == '\\') sep = path + i;
    }
    return sep ? sep + 1 : path;
}

/* Forward declarations from arena_memory.h */
extern void* get_global_arena(void);
extern void* arena_allocate(void* arena, size_t size);
extern char* arena_allocate_string_with_header(void* arena, size_t length);
extern void* arena_allocate_cons_with_header(void* arena);
/* Reads an Eshkol string's header size, preserving embedded NUL bytes. */
extern int64_t eshkol_string_byte_length(const char* s);
extern int eshkol_capability_runtime_allows(const char* capability);
extern void eshkol_capability_runtime_deny(const char* capability);
extern int eshkol_capability_require(const char* capability);
/* The enforcing gate for sinks whose every possible return value is also a
 * legitimate one — process creation, shell execution, socket creation. Raises
 * a catchable capability-denied error naming the capability and the operation;
 * returns normally when the capability is granted or no policy is installed. */
extern void eshkol_capability_enforce(const char* capability, const char* operation);
/* ESH-0228: raise a proper R7RS type error (formats "Type error in <proc>:
 * expected <type>" and terminates via ESHKOL_EXCEPTION_TYPE_ERROR). Declared
 * here rather than via runtime.h, which pulls in the C++/C23 tagged-value
 * typedefs this C11 TU does not use. Does not return. */
extern void eshkol_type_error(const char* proc_name, const char* expected_type);

/* Tagged value layout MUST match LLVM IR: {i8, i8, i16, i32, i64} = 16 bytes.
 * The i32 is explicit padding — this matches the LLVM struct exactly so that
 * struct return calling conventions are identical between C and LLVM-compiled code. */
typedef struct {
    uint8_t type;       /* Field 0: type tag */
    uint8_t flags;      /* Field 1: flags */
    uint16_t reserved;  /* Field 2: reserved */
    uint32_t padding;   /* Field 3: explicit padding (matches LLVM i32) */
    uint64_t data;      /* Field 4: data (matches LLVM i64) */
} eshkol_sysbuiltin_value_t;

#define SYS_TYPE_NULL    0
#define SYS_TYPE_INT64   1
#define SYS_TYPE_DOUBLE  2
#define SYS_TYPE_BOOL    3
#define SYS_TYPE_CHAR    4
#define SYS_TYPE_HEAP_PTR 8
#define SYS_TYPE_CALLABLE 9

/** Construct a tagged null (empty-list / unspecified) value. */
static inline eshkol_sysbuiltin_value_t sys_make_null(void) {
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    return v;
}

/** Construct a tagged boolean value from a C truth value. */
static inline eshkol_sysbuiltin_value_t sys_make_bool(int val) {
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_BOOL;
    v.data = val ? 1 : 0;
    return v;
}

/** Construct a tagged fixnum (int64) value. */
static inline eshkol_sysbuiltin_value_t sys_make_int64(int64_t val) {
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_INT64;
    memcpy(&v.data, &val, sizeof(int64_t));
    return v;
}

/** Construct a tagged flonum (double) value. */
static inline eshkol_sysbuiltin_value_t sys_make_double(double val) {
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_DOUBLE;
    memcpy(&v.data, &val, sizeof(double));
    return v;
}

/** Construct a tagged heap string of exactly @p len bytes copied from @p s,
 *  allocated in the global arena with a proper object header (NUL-terminated
 *  for interop with C string functions). Returns null on allocation failure
 *  or a NULL @p s. */
static inline eshkol_sysbuiltin_value_t sys_make_string_len(const char* s, size_t len) {
    if (!s) return sys_make_null();
    void* arena = get_global_arena();
    if (!arena) return sys_make_null();
    /* Use arena_allocate_string_with_header so the string has a proper
     * object header — required by eshkol_display_value and the runtime. */
    char* copy = arena_allocate_string_with_header(arena, len);
    if (!copy) return sys_make_null();
    memcpy(copy, s, len);
    copy[len] = '\0';
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.flags = 0x01; /* string subtype */
    v.data = (uint64_t)copy;
    return v;
}

/** Construct a tagged heap string from a NUL-terminated C string (or a
 *  tagged null if @p s is NULL). */
static inline eshkol_sysbuiltin_value_t sys_make_string(const char* s) {
    return s ? sys_make_string_len(s, strlen(s)) : sys_make_null();
}

/** Allocate an R7RS cons cell in the global arena with the given car/cdr and
 *  return it as a tagged heap pointer (used to build Scheme-visible lists
 *  and alists from C). */
static inline eshkol_sysbuiltin_value_t sys_make_pair(eshkol_sysbuiltin_value_t car,
                                                eshkol_sysbuiltin_value_t cdr) {
    void* arena = get_global_arena();
    if (!arena) return sys_make_null();
    void* cell = arena_allocate_cons_with_header(arena);
    if (!cell) return sys_make_null();
    memcpy(cell, &car, sizeof(car));
    memcpy((char*)cell + sizeof(car), &cdr, sizeof(cdr));
    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.flags = 0x00; /* cons subtype */
    v.data = (uint64_t)cell;
    return v;
}

/** Build a single (key . value) alist entry pair with a string key, used when
 *  assembling alist-shaped results (e.g. file-stat, url-parse) for Scheme. */
static inline eshkol_sysbuiltin_value_t sys_alist_entry(const char* key,
                                                  eshkol_sysbuiltin_value_t value) {
    return sys_make_pair(sys_make_string(key), value);
}

/** Extract the raw C string pointer from a tagged value if it is a heap
 *  string (accepting both the LLVM-codegen and FFI string tagging
 *  conventions), or NULL if @p v is not a string. */
static inline const char* sys_extract_string(eshkol_sysbuiltin_value_t v) {
    /* Strings from LLVM codegen have type=HEAP_PTR, flags=0 (subtype is in
     * the object header at ptr-8, not in the tagged value flags byte).
     * Strings from FFI/system_builtins have type=HEAP_PTR, flags=0x01.
     * Accept both patterns. */
    if (v.type == SYS_TYPE_HEAP_PTR && v.data != 0) {
        return (const char*)(uintptr_t)v.data;
    }
    return NULL;
}

/** Check the runtime capability sandbox for @p capability; if it is not
 *  allowed, records/denies it (for diagnostics) and returns 0, else 1. Used
 *  as a guard at the top of security-sensitive builtins (process spawn,
 *  filesystem mutation, network access, etc). */
static inline int sys_require_capability(const char* capability) {
    return eshkol_capability_require(capability);
}

/* The runtime's catchable-error entry (lib/core/runtime_errors_hosted.cpp,
 * linked in the same archive as this file). Raises an R7RS condition the
 * program's own handler can take; it does not return. The first parameter is
 * eshkol_exception_type_t, spelled `int` here for the reason given at the
 * event-loop section's own forward declaration of the same symbol: runtime.h
 * pulls in tagged-value typedefs this C11 TU does not use.
 * ESHKOL_EXCEPTION_ERROR is 0. */
extern void eshkol_runtime_fatal(int type, const char* fmt, ...);
#define SYS_PROTOCOL_EXC_ERROR 0

/** Refuse a network operation because one of its fields does not fit the
 *  protocol grammar, naming the operation and the field. The refusal happens
 *  before any byte of the request reaches a socket, and it is an ordinary
 *  Eshkol error, so a program can catch it and choose what to do. */
static inline void sys_protocol_refusal(const char* operation, const char* field) {
    eshkol_runtime_fatal(SYS_PROTOCOL_EXC_ERROR,
                         "%s: %s does not fit the protocol grammar",
                         operation, field);
}

/** Extract an int64 from a tagged value, truncating a double via cast if
 *  @p v is tagged as a flonum, otherwise reinterpreting its data payload
 *  as an int64. */
static inline int64_t sys_extract_int64(eshkol_sysbuiltin_value_t v) {
    if (v.type == SYS_TYPE_DOUBLE) {
        double d = 0.0;
        memcpy(&d, &v.data, sizeof(double));
        return (int64_t)d;
    }
    int64_t i = 0;
    memcpy(&i, &v.data, sizeof(int64_t));
    return i;
}


typedef eshkol_sysbuiltin_value_t sv_t;

#endif /* ESHKOL_SYSTEM_BUILTINS_INTERNAL_H */
