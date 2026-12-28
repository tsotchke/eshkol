/*
 * mir_abi.h — ADR-0067 Universal Calling Convention, Tagged Value ABI,
 * Logical Activation Records, and Capability-Aware Host Operations (C11).
 *
 * Shared across the Executable MIR compiler, C11 AOT generated code,
 * hosted bytecode VM, and optional out-of-process backends. Zero LLVM.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_ABI_H
#define ESHKOL_MIR_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_MIR_ABI_VERSION 1u
#define ESHKOL_MIR_INLINE_RESULTS 4u

typedef enum eshkol_mir_status {
    ESHKOL_MIR_OK = 0,
    ESHKOL_MIR_ERR_ARITY = 1,
    ESHKOL_MIR_ERR_TYPE = 2,
    ESHKOL_MIR_ERR_DIVZERO = 3,
    ESHKOL_MIR_ERR_HANDLER_ESCAPE = 4,
    ESHKOL_MIR_ERR_CAPABILITY = 5,
    ESHKOL_MIR_ERR_OOM = 6,
    ESHKOL_MIR_ERR_RUNTIME = 7
} eshkol_mir_status_t;

/*
 * ADR-0067 Section 4.2: Never collapse CL:NIL, Scheme #f, '(), unit, and
 * Clojure nil into a single tag. Each dialect projects truthiness explicitly.
 */
typedef enum eshkol_mir_val_tag {
    ESHKOL_MIR_TAG_UNIT = 0,
    ESHKOL_MIR_TAG_BOOL = 1,
    ESHKOL_MIR_TAG_INT64 = 2,
    ESHKOL_MIR_TAG_FLOAT64 = 3,
    ESHKOL_MIR_TAG_STRING = 4,
    ESHKOL_MIR_TAG_SYMBOL = 5,
    ESHKOL_MIR_TAG_PTR = 6,
    ESHKOL_MIR_TAG_CLOSURE = 7,
    ESHKOL_MIR_TAG_EMPTY_LIST = 8,
    ESHKOL_MIR_TAG_CL_NIL = 9,
    ESHKOL_MIR_TAG_CLJ_NIL = 10,
    ESHKOL_MIR_TAG_VECTOR = 11
} eshkol_mir_val_tag_t;

typedef struct eshkol_mir_val {
    uint8_t tag;
    uint8_t flags;
    uint16_t reserved;
    uint32_t domain; /* 0 = region, 1 = shared, 2 = managed */
    union {
        int64_t i64;
        double f64;
        bool b;
        const char* str;
        void* ptr;
    } as;
} eshkol_mir_val_t;

static inline eshkol_mir_val_t eshkol_mir_make_unit(void) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_UNIT;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.i64 = 0;
    return v;
}

static inline eshkol_mir_val_t eshkol_mir_make_bool(bool b) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_BOOL;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.i64 = 0;
    v.as.b = b;
    return v;
}

static inline eshkol_mir_val_t eshkol_mir_make_i64(int64_t x) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_INT64;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.i64 = x;
    return v;
}

static inline eshkol_mir_val_t eshkol_mir_make_f64(double x) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_FLOAT64;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.f64 = x;
    return v;
}

static inline eshkol_mir_val_t eshkol_mir_make_str(const char* s) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_STRING;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.str = s;
    return v;
}

typedef struct eshkol_mir_vec {
    size_t len;
    eshkol_mir_val_t* data;
} eshkol_mir_vec_t;

static inline eshkol_mir_val_t eshkol_mir_make_vec(eshkol_mir_vec_t* vec) {
    eshkol_mir_val_t v;
    v.tag = ESHKOL_MIR_TAG_VECTOR;
    v.flags = 0;
    v.reserved = 0;
    v.domain = 0;
    v.as.ptr = (void*)vec;
    return v;
}

static inline eshkol_mir_val_t eshkol_mir_vec_alloc(size_t n, eshkol_mir_val_t fill) {
    eshkol_mir_vec_t* vec = (eshkol_mir_vec_t*)malloc(sizeof(eshkol_mir_vec_t));
    vec->len = n;
    vec->data = (eshkol_mir_val_t*)malloc((n ? n : 1u) * sizeof(eshkol_mir_val_t));
    for (size_t i = 0; i < n; ++i) vec->data[i] = fill;
    return eshkol_mir_make_vec(vec);
}

static inline int64_t eshkol_mir_vec_len(eshkol_mir_val_t v) {
    if (v.tag != ESHKOL_MIR_TAG_VECTOR || !v.as.ptr) return 0;
    return (int64_t)((const eshkol_mir_vec_t*)v.as.ptr)->len;
}

static inline int64_t eshkol_mir_vec_ref_i64(eshkol_mir_val_t v, int64_t idx) {
    if (v.tag != ESHKOL_MIR_TAG_VECTOR || !v.as.ptr) return 0;
    const eshkol_mir_vec_t* vec = (const eshkol_mir_vec_t*)v.as.ptr;
    if (idx < 0 || (size_t)idx >= vec->len) return 0;
    return vec->data[(size_t)idx].as.i64;
}

static inline double eshkol_mir_vec_ref_f64(eshkol_mir_val_t v, int64_t idx) {
    if (v.tag != ESHKOL_MIR_TAG_VECTOR || !v.as.ptr) return 0.0;
    const eshkol_mir_vec_t* vec = (const eshkol_mir_vec_t*)v.as.ptr;
    if (idx < 0 || (size_t)idx >= vec->len) return 0.0;
    eshkol_mir_val_t elem = vec->data[(size_t)idx];
    return elem.tag == ESHKOL_MIR_TAG_FLOAT64 ? elem.as.f64 : (double)elem.as.i64;
}

static inline void eshkol_mir_vec_set(eshkol_mir_val_t v, int64_t idx, eshkol_mir_val_t val) {
    if (v.tag != ESHKOL_MIR_TAG_VECTOR || !v.as.ptr) return;
    eshkol_mir_vec_t* vec = (eshkol_mir_vec_t*)v.as.ptr;
    if (idx >= 0 && (size_t)idx < vec->len) vec->data[(size_t)idx] = val;
}

/* Explicit dialect truthiness projections (ADR-0067 Section 4.2) */
static inline bool eshkol_mir_is_truthy_scheme(eshkol_mir_val_t v) {
    return !(v.tag == ESHKOL_MIR_TAG_BOOL && !v.as.b);
}

static inline bool eshkol_mir_is_truthy_cl(eshkol_mir_val_t v) {
    return v.tag != ESHKOL_MIR_TAG_CL_NIL;
}

static inline bool eshkol_mir_is_truthy_clj(eshkol_mir_val_t v) {
    if (v.tag == ESHKOL_MIR_TAG_CLJ_NIL) return false;
    if (v.tag == ESHKOL_MIR_TAG_BOOL && !v.as.b) return false;
    return true;
}

static inline int64_t eshkol_mir_scheme_modulo(int64_t a, int64_t b) {
    if (b == 0) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

static inline int64_t eshkol_mir_as_i64(eshkol_mir_val_t v) {
    if (v.tag == ESHKOL_MIR_TAG_INT64) return v.as.i64;
    if (v.tag == ESHKOL_MIR_TAG_FLOAT64) return (int64_t)v.as.f64;
    return 0;
}

static inline double eshkol_mir_as_f64(eshkol_mir_val_t v) {
    if (v.tag == ESHKOL_MIR_TAG_FLOAT64) return v.as.f64;
    if (v.tag == ESHKOL_MIR_TAG_INT64) return (double)v.as.i64;
    return 0.0;
}

static inline int eshkol_mir_num_cmp(eshkol_mir_val_t a, eshkol_mir_val_t b) {
    if (a.tag == ESHKOL_MIR_TAG_INT64 && b.tag == ESHKOL_MIR_TAG_INT64) {
        return (a.as.i64 < b.as.i64) ? -1 : ((a.as.i64 > b.as.i64) ? 1 : 0);
    }
    double da = eshkol_mir_as_f64(a);
    double db = eshkol_mir_as_f64(b);
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline eshkol_mir_val_t eshkol_mir_read_line(void) {
    size_t cap = 128u;
    size_t len = 0u;
    char* buf = (char*)malloc(cap);
    if (!buf) return eshkol_mir_make_bool(false);
    int ch = 0;
    while ((ch = fgetc(stdin)) != EOF) {
        if (ch == '\n') break;
        if (len + 1u >= cap) {
            cap *= 2u;
            char* nb = (char*)realloc(buf, cap);
            if (!nb) { free(buf); return eshkol_mir_make_bool(false); }
            buf = nb;
        }
        buf[len++] = (char)ch;
    }
    if (ch == EOF && len == 0u) {
        free(buf);
        return eshkol_mir_make_bool(false);
    }
    if (len > 0u && buf[len - 1u] == '\r') --len;
    buf[len] = '\0';
    return eshkol_mir_make_str(buf);
}

static inline eshkol_mir_val_t eshkol_mir_string_to_number(eshkol_mir_val_t v) {
    if (v.tag != ESHKOL_MIR_TAG_STRING || !v.as.str) return eshkol_mir_make_bool(false);
    const char* s = v.as.str;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    if (*s == '\0') return eshkol_mir_make_bool(false);
    char* end_i = NULL;
    long long iv = strtoll(s, &end_i, 10);
    if (end_i && end_i != s) {
        const char* p = end_i;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == '\0') return eshkol_mir_make_i64((int64_t)iv);
    }
    char* end_d = NULL;
    double dv = strtod(s, &end_d);
    if (end_d && end_d != s) {
        const char* p = end_d;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == '\0' && dv == dv) return eshkol_mir_make_f64(dv);
    }
    return eshkol_mir_make_bool(false);
}

typedef struct eshkol_mir_results {
    size_t count;
    eshkol_mir_val_t inline_vals[ESHKOL_MIR_INLINE_RESULTS];
    eshkol_mir_val_t* overflow_vals;
    size_t overflow_cap;
} eshkol_mir_results_t;

typedef struct eshkol_mir_ctx eshkol_mir_ctx_t;

/* Packed dynamic call convention (ADR-0067 Section 3.6) */
typedef eshkol_mir_status_t (*eshkol_mir_invoke_fn)(
    eshkol_mir_ctx_t* ctx,
    const eshkol_mir_val_t* argv,
    size_t argc,
    eshkol_mir_results_t* out);

/*
 * Logical activation record (ADR-0067 Section 4.3).
 * Stored directly by VM frames and reconstructed at safepoints in native/C11 code.
 */
typedef struct eshkol_mir_frame {
    uint32_t function_id;
    uint32_t code_generation;
    uint32_t resume_pc;
    uint32_t handler_depth;
    uint32_t region_depth;
    uint32_t source_line;
    uint32_t source_col;
    uint8_t no_gc;
    const char* function_name;
    struct eshkol_mir_frame* parent;
} eshkol_mir_frame_t;

/* Capability-aware host operations table */
typedef struct eshkol_mir_host_ops {
    void (*print_val)(eshkol_mir_ctx_t* ctx, eshkol_mir_val_t v);
    bool (*check_capability)(eshkol_mir_ctx_t* ctx, const char* cap_name);
    bool (*poll_interrupt)(eshkol_mir_ctx_t* ctx);
} eshkol_mir_host_ops_t;

/* Trampoline target for O(1)-stack mutual tail calls in portable C11 */
typedef struct eshkol_mir_tail_target {
    bool active;
    eshkol_mir_invoke_fn fn;
    size_t argc;
    eshkol_mir_val_t args[8];
} eshkol_mir_tail_target_t;

struct eshkol_mir_ctx {
    uint32_t abi_version;
    uint32_t binding_epoch;
    eshkol_mir_frame_t* top_frame;
    const eshkol_mir_host_ops_t* host_ops;
    eshkol_mir_tail_target_t tail;
    void* user_data;
};

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_MIR_ABI_H */
