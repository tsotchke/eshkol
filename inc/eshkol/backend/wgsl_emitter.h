/**
 * @file wgsl_emitter.h
 * @brief Portable, zero-LLVM C99 symbolic AD & WGSL / ULG Law-IR emitter.
 *
 * Bridges Eshkol's symbolic expression graphs (matching vm_symbolic_ad.c) to
 * ULG's declarative `peercompute.ulg.law-ir.v1` JSON schema and WGSL compute
 * shaders with zero LLVM dependency. Compiles cleanly under native gcc/clang
 * and Emscripten WASM (`#ifdef __EMSCRIPTEN__`).
 */

#ifndef ESHKOL_BACKEND_WGSL_EMITTER_H
#define ESHKOL_BACKEND_WGSL_EMITTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define ESHKOL_WGSL_API EMSCRIPTEN_KEEPALIVE
#else
#define ESHKOL_WGSL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EWGSL_OK = 0,
    EWGSL_ERR_NULL = 1,
    EWGSL_ERR_FORBIDDEN_GPU_OP = 2,
    EWGSL_ERR_NON_FINITE_CONST = 3,
    EWGSL_ERR_UNSUPPORTED_DIFF = 4,
    EWGSL_ERR_ALLOC = 5,
    EWGSL_ERR_INVALID_ARG = 6
} EshkolWgslStatus;

typedef enum {
    ESYM_CONST = 0,
    ESYM_VAR,
    ESYM_PARAM,
    ESYM_ADD,
    ESYM_SUB,
    ESYM_MUL,
    ESYM_DIV,
    ESYM_POW,
    ESYM_NEG,
    ESYM_SQRT,
    ESYM_SIN,
    ESYM_COS,
    ESYM_EXP,
    ESYM_LOG,
    ESYM_ABS,
    ESYM_MIN,
    ESYM_MAX,
    ESYM_LT,
    ESYM_LE,
    ESYM_GT,
    ESYM_GE,
    ESYM_IF,
    /* Forbidden non-GPU ops: always rejected fail-closed by emitter */
    ESYM_CLOSURE,
    ESYM_HEAP_ALLOC,
    ESYM_RECURSE
} EshkolSymOp;

typedef struct EshkolSymNode {
    EshkolSymOp op;
    double const_val;
    const char* name;
    struct EshkolSymNode* cond;
    struct EshkolSymNode* left;
    struct EshkolSymNode* right;
} EshkolSymNode;

#define ESHKOL_SYM_SLAB_CAP 256

typedef struct EshkolSymSlab {
    EshkolSymNode nodes[ESHKOL_SYM_SLAB_CAP];
    size_t len;
    struct EshkolSymSlab* next;
} EshkolSymSlab;

typedef struct EshkolSymArena {
    EshkolSymSlab* head;
    size_t total_nodes;
} EshkolSymArena;

typedef struct EshkolWgslBuf {
    char* data;
    size_t len;
    size_t cap;
    int oom;
} EshkolWgslBuf;

typedef struct EshkolLawEnvelope {
    const char* watched_var;
    double min_val;
    double max_val;
    int strict_policy; /* 1 = strict, 0 = async */
} EshkolLawEnvelope;

/* Arena lifecycle */
ESHKOL_WGSL_API void eshkol_sym_arena_init(EshkolSymArena* arena);
ESHKOL_WGSL_API void eshkol_sym_arena_free(EshkolSymArena* arena);

/* Expression constructors */
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_const(EshkolSymArena* arena, double v);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_var(EshkolSymArena* arena, const char* name);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_param(EshkolSymArena* arena, const char* name);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_unop(EshkolSymArena* arena, EshkolSymOp op, EshkolSymNode* arg);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_binop(EshkolSymArena* arena, EshkolSymOp op, EshkolSymNode* l, EshkolSymNode* r);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_if(EshkolSymArena* arena, EshkolSymNode* cond, EshkolSymNode* then_br, EshkolSymNode* else_br);

/* Symbolic AD + algebraic simplification (1-to-1 with vm_symbolic_ad.c) */
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_diff(
    EshkolSymArena* arena,
    const EshkolSymNode* expr,
    const char* wrt_var,
    EshkolWgslStatus* out_status
);
ESHKOL_WGSL_API EshkolSymNode* eshkol_sym_simplify(EshkolSymArena* arena, EshkolSymNode* expr);

/* Growable text buffer lifecycle */
ESHKOL_WGSL_API void eshkol_wgsl_buf_init(EshkolWgslBuf* buf);
ESHKOL_WGSL_API void eshkol_wgsl_buf_free(EshkolWgslBuf* buf);

/* Direct WGSL scalar expression emission (fail-closed on forbidden GPU ops) */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_wgsl_emit_expr(
    const EshkolSymNode* expr,
    const char* param_struct_name,
    EshkolWgslBuf* out
);

/* ULG Law-IR AST JSON emission (`peercompute.ulg.law-ir.v1` compatible) */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_wgsl_emit_expr_json(
    const EshkolSymNode* expr,
    EshkolWgslBuf* out
);

/* Emit a complete ULG `peercompute.ulg.law-ir.v1` JSON document for a Tait EOS
 * cavitation law with symbolic AD bulk stiffness `K(J) = -J * dP/dJ`. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_wgsl_emit_tait_eos_law_ir_json(
    double j_min,
    double j_max,
    EshkolWgslBuf* out
);

/* Emit a standalone WGSL compute kernel for an arbitrary symbolic scalar law
 * + its symbolic derivative with inline fail-closed envelope watch & 8-word receipt. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_wgsl_emit_scalar_ad_kernel(
    const char* entry_point,
    const char* input_var,
    const char* const* param_names,
    size_t param_count,
    const EshkolSymNode* expr,
    const EshkolSymNode* deriv_expr,
    const EshkolLawEnvelope* envelope,
    EshkolWgslBuf* out
);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_BACKEND_WGSL_EMITTER_H */
