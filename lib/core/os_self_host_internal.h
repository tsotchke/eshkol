/*
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 *
 * Internal shared declarations for the freestanding Eshkol OS self-hosting
 * compiler (ESKB v2 bytecode frontend + native W^X ELF64 backend).
 */
#ifndef ESHKOL_CORE_OS_SELF_HOST_INTERNAL_H
#define ESHKOL_CORE_OS_SELF_HOST_INTERNAL_H

#include <eshkol/core/os_self_host.h>

#include <stddef.h>
#include <stdint.h>

/* ── ESKB v2 format constants (matching os_vm_shell.c / eskb_format.h) ── */
#define SH_ESKB_MAGIC            0x45534B42u
#define SH_ESKB_VERSION          2u
#define SH_ESKB_SECTION_CONST    0u
#define SH_ESKB_SECTION_CODE     1u
#define SH_ESKB_CONST_NIL        0u
#define SH_ESKB_CONST_INT64      1u
#define SH_ESKB_CONST_F64        2u
#define SH_ESKB_CONST_BOOL       3u
#define SH_ESKB_CONST_STRING     6u

/* ── Capability host-call IDs (matching os_vm_shell.h) ── */
#define SH_VM_HOST_NATIVE_BASE   100000
#define SH_VM_CALL_CAP_DERIVE    (SH_VM_HOST_NATIVE_BASE + 0)
#define SH_VM_CALL_CAP_REVOKE    (SH_VM_HOST_NATIVE_BASE + 1)
#define SH_VM_CALL_CAP_DROP      (SH_VM_HOST_NATIVE_BASE + 2)
#define SH_VM_CALL_IPC_SUBMIT    (SH_VM_HOST_NATIVE_BASE + 3)
#define SH_VM_CALL_IPC_COMPLETE  (SH_VM_HOST_NATIVE_BASE + 4)
#define SH_VM_CALL_IPC_WAIT      (SH_VM_HOST_NATIVE_BASE + 5)
#define SH_VM_CALL_PAGE_MAP      (SH_VM_HOST_NATIVE_BASE + 6)
#define SH_VM_CALL_PAGE_UNMAP    (SH_VM_HOST_NATIVE_BASE + 7)
#define SH_VM_CALL_TASK_YIELD    (SH_VM_HOST_NATIVE_BASE + 8)
#define SH_VM_CALL_TASK_EXIT     (SH_VM_HOST_NATIVE_BASE + 9)
#define SH_VM_CALL_CONSOLE_WRITE (SH_VM_HOST_NATIVE_BASE + 10)

/* ── ESKB v2 VM opcodes (matching os_vm_shell.c) ── */
enum {
    SH_OP_NOP           = 0,
    SH_OP_CONST         = 1,
    SH_OP_NIL           = 2,
    SH_OP_TRUE          = 3,
    SH_OP_FALSE         = 4,
    SH_OP_POP           = 5,
    SH_OP_DUP           = 6,
    SH_OP_ADD           = 7,
    SH_OP_SUB           = 8,
    SH_OP_MUL           = 9,
    SH_OP_DIV           = 10,
    SH_OP_MOD           = 11,
    SH_OP_NEG           = 12,
    SH_OP_ABS           = 13,
    SH_OP_EQ            = 14,
    SH_OP_LT            = 15,
    SH_OP_GT            = 16,
    SH_OP_LE            = 17,
    SH_OP_GE            = 18,
    SH_OP_NOT           = 19,
    SH_OP_GET_LOCAL     = 20,
    SH_OP_SET_LOCAL     = 21,
    SH_OP_CLOSURE       = 24,
    SH_OP_CALL          = 25,
    SH_OP_TAIL_CALL     = 26,
    SH_OP_RETURN        = 27,
    SH_OP_JUMP          = 28,
    SH_OP_JUMP_IF_FALSE = 29,
    SH_OP_LOOP          = 30,
    SH_OP_CONS          = 31,
    SH_OP_CAR           = 32,
    SH_OP_CDR           = 33,
    SH_OP_NULL_P        = 34,
    SH_OP_PRINT         = 35,
    SH_OP_HALT          = 36,
    SH_OP_NATIVE_CALL   = 37,
    SH_OP_PAIR_P        = 45,
    SH_OP_POPN          = 53,
    SH_OP_VOID          = 63
};

/* ── ELF64 constants ── */
#define SH_ELF_ET_EXEC           2u
#define SH_ELF_EM_X86_64         62u
#define SH_ELF_EM_AARCH64        183u
#define SH_ELF_EM_RISCV          243u
#define SH_ELF_PT_LOAD           1u
#define SH_ELF_PF_X              1u
#define SH_ELF_PF_W              2u
#define SH_ELF_PF_R              4u
#define SH_ELF_SHT_NULL          0u
#define SH_ELF_SHT_PROGBITS      1u
#define SH_ELF_SHT_STRTAB        3u
#define SH_ELF_SHF_WRITE         1ULL
#define SH_ELF_SHF_ALLOC         2ULL
#define SH_ELF_SHF_EXECINSTR     4ULL

/* ── Deterministic bounded table limits (fit strictly inside 64 KiB workspace) ── */
#define SH_ARENA_ALIGN           8u
#define SH_MAX_NODES             384u
#define SH_MAX_STRPOOL           3072u
#define SH_MAX_TOP_EXPRS         64u
#define SH_MAX_FUNCS             48u
#define SH_MAX_PARAMS            16u
#define SH_MAX_LOCALS            48u
#define SH_MAX_CONSTS            256u
#define SH_MAX_ESKB_INSTRS       2048u
#define SH_MAX_CONST_SEC_BYTES   4096u
#define SH_MAX_CODE_SEC_BYTES    12288u
#define SH_MAX_NATIVE_TEXT_BYTES 16384u
#define SH_MAX_NATIVE_PATCHES    256u

/* ── Freestanding byte/string helpers (volatile loops avoid libc lowering) ── */

static inline void sh_zero(void* dst, size_t n) {
    volatile uint8_t* p = (volatile uint8_t*)dst;
    for (size_t i = 0u; i < n; i++) {
        p[i] = 0u;
    }
}

static inline void sh_copy(void* dst, const void* src, size_t n) {
    volatile uint8_t* d = (volatile uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0u; i < n; i++) {
        d[i] = s[i];
    }
}

static inline int sh_memeq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen != blen) return 0;
    for (uint32_t i = 0u; i < alen; i++) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

static inline int sh_streq_lit(const char* a, uint32_t alen, const char* lit) {
    uint32_t i = 0u;
    while (lit[i] != '\0') {
        if (i >= alen || a[i] != lit[i]) return 0;
        i++;
    }
    return i == alen;
}

static inline uint64_t sh_f64_to_bits(double d) {
    union {
        double d;
        uint64_t u;
    } conv;
    conv.d = d;
    return conv.u;
}

static inline uint32_t sh_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

static inline void sh_put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void sh_put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void sh_put_u64_le(uint8_t* p, uint64_t v) {
    sh_put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    sh_put_u32_le(p + 4u, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static inline size_t sh_align_up(size_t val, size_t align) {
    return (val + (align - 1u)) & ~(align - 1u);
}

/* ── Bounded caller-workspace bump arena ── */

typedef struct sh_arena {
    uint8_t* base;
    size_t capacity;
    size_t used;
    size_t peak;
} sh_arena_t;

static inline int sh_arena_init(sh_arena_t* a, void* workspace, size_t workspace_bytes) {
    if (!a || !workspace || workspace_bytes < ESHKOL_OS_SH_MIN_WORKSPACE_BYTES) {
        return -1;
    }
    uintptr_t raw = (uintptr_t)workspace;
    uintptr_t aligned = (raw + (uintptr_t)(SH_ARENA_ALIGN - 1u)) &
                        ~(uintptr_t)(SH_ARENA_ALIGN - 1u);
    size_t pad = (size_t)(aligned - raw);
    if (pad >= workspace_bytes) return -1;
    a->base = (uint8_t*)aligned;
    a->capacity = workspace_bytes - pad;
    a->used = 0u;
    a->peak = 0u;
    return 0;
}

static inline void* sh_arena_alloc(sh_arena_t* a, size_t size) {
    if (!a || !a->base) return NULL;
    if (size == 0u) size = SH_ARENA_ALIGN;
    if (size > ((size_t)-1) - (SH_ARENA_ALIGN - 1u)) return NULL;
    size_t aligned = sh_align_up(size, SH_ARENA_ALIGN);
    if (aligned > a->capacity - a->used) return NULL;
    void* ptr = a->base + a->used;
    a->used += aligned;
    if (a->used > a->peak) a->peak = a->used;
    sh_zero(ptr, aligned);
    return ptr;
}

static inline void sh_arena_rewind(sh_arena_t* a) {
    if (!a || !a->base) return;
    if (a->used > 0u) {
        sh_zero(a->base, a->used);
    }
    a->used = 0u;
}

/* ── AST & Program Representation ── */

typedef enum sh_node_kind {
    SH_NODE_INT    = 1,
    SH_NODE_FLOAT  = 2,
    SH_NODE_BOOL   = 3,
    SH_NODE_NIL    = 4,
    SH_NODE_STRING = 5,
    SH_NODE_SYMBOL = 6,
    SH_NODE_LIST   = 7
} sh_node_kind_t;

typedef struct sh_node {
    uint32_t kind;
    uint32_t line;
    uint32_t col;
    int32_t next_sibling;
    union {
        int64_t iv;
        double fv;
        int32_t bv;
        struct {
            uint32_t off;
            uint32_t len;
        } str;
        struct {
            int32_t first_child;
            uint32_t count;
        } list;
    } as;
} sh_node_t;

typedef struct sh_func_def {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t param_off[SH_MAX_PARAMS];
    uint32_t param_len[SH_MAX_PARAMS];
    uint32_t n_params;
    int32_t body_first;
    uint32_t body_count;
    uint32_t is_main;
    uint32_t is_value_def;
    uint32_t code_offset;
    uint32_t code_len;
    uint32_t n_locals;
    int32_t closure_const_idx;
} sh_func_def_t;

typedef struct sh_prog {
    sh_arena_t arena;
    sh_node_t* nodes;
    uint32_t n_nodes;
    char* strpool;
    uint32_t strpool_used;
    sh_func_def_t* funcs;
    uint32_t n_funcs;
    int32_t* top_exprs;
    uint32_t n_top_exprs;
    uint32_t err_line;
    uint32_t err_col;
} sh_prog_t;


typedef struct sh_local_var {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t slot;
} sh_local_var_t;

/* Internal cross-TU parser & symbol helpers (freestanding, hidden linkage) */
void sh_set_err(sh_prog_t* p, uint32_t line, uint32_t col);
int sh_find_func(const sh_prog_t* p, const char* name, uint32_t len);
int sh_node_is_sym(const sh_prog_t* p, int32_t idx, const char* lit);
int sh_lookup_syscall(const sh_prog_t* p,
                      int32_t node_idx,
                      uint32_t* out_sysno,
                      int32_t* out_vm_fid,
                      uint32_t* out_arity);
eshkol_os_self_host_status_t sh_parse_program(sh_prog_t* p,
                                              const char* source,
                                              size_t source_len,
                                              void* workspace,
                                              size_t workspace_bytes);

#endif /* ESHKOL_CORE_OS_SELF_HOST_INTERNAL_H */
