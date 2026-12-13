/**
 * @file vm_wgsl_emitter.c
 * @brief Portable zero-LLVM C99 symbolic AD & WGSL / ULG Law-IR emitter.
 *
 * Emits both ULG's canonical `peercompute.ulg.law-ir.v1` JSON AST (consumed by
 * `ulg-gpu-abi/src/lawIrWgslCompiler.js`) and standalone WebGPU WGSL compute
 * shaders with inline fail-closed envelope watch & 8-word atomic receipts.
 *
 * Mirrors the symbolic AD & simplification rules in `vm_symbolic_ad.c` with
 * extended power-rule support (arbitrary exponent expressions, including
 * uniform parameter exponents such as Tait EOS gamma) and strict rejection of
 * non-GPU-safe constructs (closures, heap allocations, recursion).
 */

#include "eshkol/backend/wgsl_emitter.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Arena & Growable Output Buffer
 * ========================================================================== */

void eshkol_sym_arena_init(EshkolSymArena* arena) {
    if (!arena) return;
    arena->head = NULL;
    arena->total_nodes = 0;
}

void eshkol_sym_arena_free(EshkolSymArena* arena) {
    if (!arena) return;
    EshkolSymSlab* slab = arena->head;
    while (slab) {
        EshkolSymSlab* next = slab->next;
        free(slab);
        slab = next;
    }
    arena->head = NULL;
    arena->total_nodes = 0;
}

static EshkolSymNode* sym_alloc_node(EshkolSymArena* arena) {
    if (!arena) return NULL;
    if (!arena->head || arena->head->len >= ESHKOL_SYM_SLAB_CAP) {
        EshkolSymSlab* slab = (EshkolSymSlab*)malloc(sizeof(EshkolSymSlab));
        if (!slab) return NULL;
        slab->len = 0;
        slab->next = arena->head;
        arena->head = slab;
    }
    EshkolSymNode* n = &arena->head->nodes[arena->head->len++];
    arena->total_nodes++;
    memset(n, 0, sizeof(*n));
    return n;
}

EshkolSymNode* eshkol_sym_const(EshkolSymArena* arena, double v) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = ESYM_CONST;
    n->const_val = v;
    return n;
}

EshkolSymNode* eshkol_sym_var(EshkolSymArena* arena, const char* name) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = ESYM_VAR;
    n->name = name;
    return n;
}

EshkolSymNode* eshkol_sym_param(EshkolSymArena* arena, const char* name) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = ESYM_PARAM;
    n->name = name;
    return n;
}

EshkolSymNode* eshkol_sym_unop(EshkolSymArena* arena, EshkolSymOp op, EshkolSymNode* arg) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = op;
    n->left = arg;
    return n;
}

EshkolSymNode* eshkol_sym_binop(EshkolSymArena* arena, EshkolSymOp op, EshkolSymNode* l, EshkolSymNode* r) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = op;
    n->left = l;
    n->right = r;
    return n;
}

EshkolSymNode* eshkol_sym_if(EshkolSymArena* arena, EshkolSymNode* cond, EshkolSymNode* then_br, EshkolSymNode* else_br) {
    EshkolSymNode* n = sym_alloc_node(arena);
    if (!n) return NULL;
    n->op = ESYM_IF;
    n->cond = cond;
    n->left = then_br;
    n->right = else_br;
    return n;
}

void eshkol_wgsl_buf_init(EshkolWgslBuf* buf) {
    if (!buf) return;
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
    buf->oom = 0;
}

void eshkol_wgsl_buf_free(EshkolWgslBuf* buf) {
    if (!buf) return;
    free(buf->data);
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
    buf->oom = 0;
}

#define ESHKOL_SYM_MAX_DEPTH 256

static int buf_reserve(EshkolWgslBuf* buf, size_t extra) {
    if (!buf || buf->oom) return 0;
    if (buf->len >= SIZE_MAX || extra > SIZE_MAX - buf->len - 1u) {
        buf->oom = 1;
        return 0;
    }
    size_t needed = buf->len + extra + 1u;
    if (needed <= buf->cap) return 1;
    size_t next_cap = buf->cap ? buf->cap : 512u;
    while (next_cap < needed) {
        if (next_cap > SIZE_MAX / 2u) {
            buf->oom = 1;
            return 0;
        }
        next_cap *= 2u;
    }
    char* next = (char*)realloc(buf->data, next_cap);
    if (!next) {
        buf->oom = 1;
        return 0;
    }
    buf->data = next;
    buf->cap = next_cap;
    return 1;
}

static void buf_append_str(EshkolWgslBuf* buf, const char* s) {
    if (!s) return;
    size_t n = strlen(s);
    if (!buf_reserve(buf, n)) return;
    memcpy(buf->data + buf->len, s, n);
    buf->len += n;
    buf->data[buf->len] = '\0';
}

static void buf_append_fmt(EshkolWgslBuf* buf, const char* fmt, ...) {
    if (!buf || buf->oom) return;
    va_list ap;
    va_start(ap, fmt);
    va_list ap_copy;
    va_copy(ap_copy, ap);
    int needed = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (needed < 0) {
        buf->oom = 1;
        va_end(ap_copy);
        return;
    }
    if (!buf_reserve(buf, (size_t)needed)) {
        va_end(ap_copy);
        return;
    }
    int written = vsnprintf(buf->data + buf->len, (size_t)needed + 1u, fmt, ap_copy);
    va_end(ap_copy);
    if (written < 0) {
        buf->oom = 1;
        return;
    }
    buf->len += (size_t)needed;
}

static void buf_append_f32_lit(EshkolWgslBuf* buf, double v) {
    if (v == 0.0) {
        buf_append_str(buf, "0.0");
        return;
    }
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%.9g", v);
    buf_append_str(buf, tmp);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) {
        buf_append_str(buf, ".0");
    }
}

/* ============================================================================
 * GPU-Safety Gate + Symbolic Automatic Differentiation + Simplifier
 * ========================================================================== */

static int sym_is_forbidden(EshkolSymOp op) {
    return op == ESYM_CLOSURE || op == ESYM_HEAP_ALLOC || op == ESYM_RECURSE;
}

static EshkolWgslStatus sym_validate_gpu_safe_depth(const EshkolSymNode* expr, int depth) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > ESHKOL_SYM_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    if (sym_is_forbidden(expr->op)) return EWGSL_ERR_FORBIDDEN_GPU_OP;
    if (expr->op == ESYM_CONST) {
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        return EWGSL_OK;
    }
    if (expr->op == ESYM_VAR || expr->op == ESYM_PARAM) {
        return (expr->name && expr->name[0] != '\0') ? EWGSL_OK : EWGSL_ERR_INVALID_ARG;
    }
    if (expr->cond) {
        EshkolWgslStatus st = sym_validate_gpu_safe_depth(expr->cond, depth + 1);
        if (st != EWGSL_OK) return st;
    }
    if (expr->left) {
        EshkolWgslStatus st = sym_validate_gpu_safe_depth(expr->left, depth + 1);
        if (st != EWGSL_OK) return st;
    }
    if (expr->right) {
        EshkolWgslStatus st = sym_validate_gpu_safe_depth(expr->right, depth + 1);
        if (st != EWGSL_OK) return st;
    }
    return EWGSL_OK;
}

static EshkolWgslStatus sym_validate_gpu_safe(const EshkolSymNode* expr) {
    return sym_validate_gpu_safe_depth(expr, 0);
}

static int sym_depends_on_var_depth(const EshkolSymNode* expr, const char* wrt_var, int depth) {
    if (!expr || !wrt_var || depth > ESHKOL_SYM_MAX_DEPTH) return 0;
    if (expr->op == ESYM_VAR) return expr->name && strcmp(expr->name, wrt_var) == 0;
    if (expr->op == ESYM_CONST || expr->op == ESYM_PARAM) return 0;
    return sym_depends_on_var_depth(expr->cond, wrt_var, depth + 1) ||
           sym_depends_on_var_depth(expr->left, wrt_var, depth + 1) ||
           sym_depends_on_var_depth(expr->right, wrt_var, depth + 1);
}

static int sym_depends_on_var(const EshkolSymNode* expr, const char* wrt_var) {
    return sym_depends_on_var_depth(expr, wrt_var, 0);
}

static EshkolSymNode* sym_clone_depth(EshkolSymArena* arena, const EshkolSymNode* n, int depth) {
    if (!n || depth > ESHKOL_SYM_MAX_DEPTH) return NULL;
    EshkolSymNode* copy = sym_alloc_node(arena);
    if (!copy) return NULL;
    copy->op = n->op;
    copy->const_val = n->const_val;
    copy->name = n->name;
    if (n->cond) {
        copy->cond = sym_clone_depth(arena, n->cond, depth + 1);
        if (!copy->cond) return NULL;
    }
    if (n->left) {
        copy->left = sym_clone_depth(arena, n->left, depth + 1);
        if (!copy->left) return NULL;
    }
    if (n->right) {
        copy->right = sym_clone_depth(arena, n->right, depth + 1);
        if (!copy->right) return NULL;
    }
    return copy;
}

static EshkolSymNode* sym_clone(EshkolSymArena* arena, const EshkolSymNode* n) {
    return sym_clone_depth(arena, n, 0);
}

static EshkolSymNode* sym_simplify_depth(
    EshkolSymArena* arena,
    EshkolSymNode* expr,
    int depth,
    EshkolWgslStatus* st
) {
    if (!expr) return NULL;
    if (depth > ESHKOL_SYM_MAX_DEPTH) {
        if (st) *st = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    if (expr->cond) {
        EshkolSymNode* sc = sym_simplify_depth(arena, expr->cond, depth + 1, st);
        if (!sc) return NULL;
        expr->cond = sc;
    }
    if (expr->left) {
        EshkolSymNode* sl = sym_simplify_depth(arena, expr->left, depth + 1, st);
        if (!sl) return NULL;
        expr->left = sl;
    }
    if (expr->right) {
        EshkolSymNode* sr = sym_simplify_depth(arena, expr->right, depth + 1, st);
        if (!sr) return NULL;
        expr->right = sr;
    }

    EshkolSymNode* l = expr->left;
    EshkolSymNode* r = expr->right;

    switch (expr->op) {
    case ESYM_ADD:
        if (l && l->op == ESYM_CONST && l->const_val == 0.0) return r;
        if (r && r->op == ESYM_CONST && r->const_val == 0.0) return l;
        if (l && r && l->op == ESYM_CONST && r->op == ESYM_CONST) {
            EshkolSymNode* c = eshkol_sym_const(arena, l->const_val + r->const_val);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        break;
    case ESYM_SUB:
        if (r && r->op == ESYM_CONST && r->const_val == 0.0) return l;
        if (l && l->op == ESYM_CONST && l->const_val == 0.0) {
            EshkolSymNode* neg = eshkol_sym_unop(arena, ESYM_NEG, r);
            if (!neg) {
                if (st) *st = EWGSL_ERR_ALLOC;
                return NULL;
            }
            return sym_simplify_depth(arena, neg, depth + 1, st);
        }
        if (l && r && l->op == ESYM_CONST && r->op == ESYM_CONST) {
            EshkolSymNode* c = eshkol_sym_const(arena, l->const_val - r->const_val);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        break;
    case ESYM_MUL:
        if ((l && l->op == ESYM_CONST && l->const_val == 0.0) ||
            (r && r->op == ESYM_CONST && r->const_val == 0.0)) {
            EshkolSymNode* c = eshkol_sym_const(arena, 0.0);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        if (l && l->op == ESYM_CONST && l->const_val == 1.0) return r;
        if (r && r->op == ESYM_CONST && r->const_val == 1.0) return l;
        if (l && r && l->op == ESYM_CONST && r->op == ESYM_CONST) {
            EshkolSymNode* c = eshkol_sym_const(arena, l->const_val * r->const_val);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        break;
    case ESYM_DIV:
        if (l && l->op == ESYM_CONST && l->const_val == 0.0) {
            EshkolSymNode* c = eshkol_sym_const(arena, 0.0);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        if (r && r->op == ESYM_CONST && r->const_val == 1.0) return l;
        if (l && r && l->op == ESYM_CONST && r->op == ESYM_CONST && r->const_val != 0.0) {
            EshkolSymNode* c = eshkol_sym_const(arena, l->const_val / r->const_val);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        break;
    case ESYM_NEG:
        if (l && l->op == ESYM_CONST) {
            EshkolSymNode* c = eshkol_sym_const(arena, -l->const_val);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        if (l && l->op == ESYM_NEG) return l->left;
        break;
    case ESYM_POW:
        if (r && r->op == ESYM_CONST && r->const_val == 0.0) {
            EshkolSymNode* c = eshkol_sym_const(arena, 1.0);
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        if (r && r->op == ESYM_CONST && r->const_val == 1.0) return l;
        if (l && r && l->op == ESYM_CONST && r->op == ESYM_CONST) {
            EshkolSymNode* c = eshkol_sym_const(arena, pow(l->const_val, r->const_val));
            if (!c && st) *st = EWGSL_ERR_ALLOC;
            return c;
        }
        break;
    default:
        break;
    }
    return expr;
}

EshkolSymNode* eshkol_sym_simplify(EshkolSymArena* arena, EshkolSymNode* expr) {
    return sym_simplify_depth(arena, expr, 0, NULL);
}

static EshkolSymNode* sym_diff_inner(
    EshkolSymArena* arena,
    const EshkolSymNode* expr,
    const char* wrt_var,
    int depth,
    EshkolWgslStatus* st
) {
    if (*st != EWGSL_OK || !expr) return NULL;
    if (depth > ESHKOL_SYM_MAX_DEPTH) {
        *st = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    if (sym_is_forbidden(expr->op)) {
        *st = EWGSL_ERR_FORBIDDEN_GPU_OP;
        return NULL;
    }

    switch (expr->op) {
    case ESYM_CONST:
    case ESYM_PARAM:
        return eshkol_sym_const(arena, 0.0);
    case ESYM_VAR:
        return eshkol_sym_const(arena, (expr->name && strcmp(expr->name, wrt_var) == 0) ? 1.0 : 0.0);
    case ESYM_NEG: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        if (!df) return NULL;
        return eshkol_sym_unop(arena, ESYM_NEG, df);
    }
    case ESYM_ADD: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* dg = sym_diff_inner(arena, expr->right, wrt_var, depth + 1, st);
        if (!df || !dg) return NULL;
        return eshkol_sym_binop(arena, ESYM_ADD, df, dg);
    }
    case ESYM_SUB: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* dg = sym_diff_inner(arena, expr->right, wrt_var, depth + 1, st);
        if (!df || !dg) return NULL;
        return eshkol_sym_binop(arena, ESYM_SUB, df, dg);
    }
    case ESYM_MUL: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* dg = sym_diff_inner(arena, expr->right, wrt_var, depth + 1, st);
        EshkolSymNode* rc = sym_clone(arena, expr->right);
        EshkolSymNode* lc = sym_clone(arena, expr->left);
        if (!df || !dg || !rc || !lc) return NULL;
        EshkolSymNode* t1 = eshkol_sym_binop(arena, ESYM_MUL, df, rc);
        EshkolSymNode* t2 = eshkol_sym_binop(arena, ESYM_MUL, lc, dg);
        if (!t1 || !t2) return NULL;
        return eshkol_sym_binop(arena, ESYM_ADD, t1, t2);
    }
    case ESYM_DIV: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* dg = sym_diff_inner(arena, expr->right, wrt_var, depth + 1, st);
        EshkolSymNode* g1 = sym_clone(arena, expr->right);
        EshkolSymNode* g2 = sym_clone(arena, expr->right);
        EshkolSymNode* g3 = sym_clone(arena, expr->right);
        EshkolSymNode* lc = sym_clone(arena, expr->left);
        if (!df || !dg || !g1 || !g2 || !g3 || !lc) return NULL;
        EshkolSymNode* n1 = eshkol_sym_binop(arena, ESYM_MUL, df, g1);
        EshkolSymNode* n2 = eshkol_sym_binop(arena, ESYM_MUL, lc, dg);
        EshkolSymNode* num = (n1 && n2) ? eshkol_sym_binop(arena, ESYM_SUB, n1, n2) : NULL;
        EshkolSymNode* den = eshkol_sym_binop(arena, ESYM_MUL, g2, g3);
        if (!num || !den) return NULL;
        return eshkol_sym_binop(arena, ESYM_DIV, num, den);
    }
    case ESYM_POW: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        if (!df) return NULL;
        if (!sym_depends_on_var(expr->right, wrt_var)) {
            /* Power rule for constant or uniform-parameter exponent g:
               d/dx(f^g) = g * f^(g - 1) * f' */
            EshkolSymNode* rc1 = sym_clone(arena, expr->right);
            EshkolSymNode* rc2 = sym_clone(arena, expr->right);
            EshkolSymNode* lc = sym_clone(arena, expr->left);
            EshkolSymNode* one = eshkol_sym_const(arena, 1.0);
            if (!rc1 || !rc2 || !lc || !one) return NULL;
            EshkolSymNode* g_minus_1 = eshkol_sym_binop(arena, ESYM_SUB, rc1, one);
            EshkolSymNode* p = g_minus_1 ? eshkol_sym_binop(arena, ESYM_POW, lc, g_minus_1) : NULL;
            EshkolSymNode* m = p ? eshkol_sym_binop(arena, ESYM_MUL, rc2, p) : NULL;
            if (!m) return NULL;
            return eshkol_sym_binop(arena, ESYM_MUL, m, df);
        }
        /* Generalized f^g: f^g * (g' * log(f) + g * f' / f) */
        EshkolSymNode* dg = sym_diff_inner(arena, expr->right, wrt_var, depth + 1, st);
        EshkolSymNode* ec = sym_clone(arena, expr);
        EshkolSymNode* lc1 = sym_clone(arena, expr->left);
        EshkolSymNode* lc2 = sym_clone(arena, expr->left);
        EshkolSymNode* rc = sym_clone(arena, expr->right);
        if (!dg || !ec || !lc1 || !lc2 || !rc) return NULL;
        EshkolSymNode* log_f = eshkol_sym_unop(arena, ESYM_LOG, lc1);
        EshkolSymNode* t1 = log_f ? eshkol_sym_binop(arena, ESYM_MUL, dg, log_f) : NULL;
        EshkolSymNode* t2m = eshkol_sym_binop(arena, ESYM_MUL, rc, df);
        EshkolSymNode* t2 = t2m ? eshkol_sym_binop(arena, ESYM_DIV, t2m, lc2) : NULL;
        EshkolSymNode* sum = (t1 && t2) ? eshkol_sym_binop(arena, ESYM_ADD, t1, t2) : NULL;
        if (!sum) return NULL;
        return eshkol_sym_binop(arena, ESYM_MUL, ec, sum);
    }
    case ESYM_SQRT: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* ec = sym_clone(arena, expr);
        EshkolSymNode* two = eshkol_sym_const(arena, 2.0);
        if (!df || !ec || !two) return NULL;
        EshkolSymNode* den = eshkol_sym_binop(arena, ESYM_MUL, two, ec);
        if (!den) return NULL;
        return eshkol_sym_binop(arena, ESYM_DIV, df, den);
    }
    case ESYM_SIN: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* lc = sym_clone(arena, expr->left);
        if (!df || !lc) return NULL;
        EshkolSymNode* c = eshkol_sym_unop(arena, ESYM_COS, lc);
        if (!c) return NULL;
        return eshkol_sym_binop(arena, ESYM_MUL, c, df);
    }
    case ESYM_COS: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* lc = sym_clone(arena, expr->left);
        if (!df || !lc) return NULL;
        EshkolSymNode* s = eshkol_sym_unop(arena, ESYM_SIN, lc);
        EshkolSymNode* ns = s ? eshkol_sym_unop(arena, ESYM_NEG, s) : NULL;
        if (!ns) return NULL;
        return eshkol_sym_binop(arena, ESYM_MUL, ns, df);
    }
    case ESYM_EXP: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* ec = sym_clone(arena, expr);
        if (!df || !ec) return NULL;
        return eshkol_sym_binop(arena, ESYM_MUL, ec, df);
    }
    case ESYM_LOG: {
        EshkolSymNode* df = sym_diff_inner(arena, expr->left, wrt_var, depth + 1, st);
        EshkolSymNode* lc = sym_clone(arena, expr->left);
        if (!df || !lc) return NULL;
        return eshkol_sym_binop(arena, ESYM_DIV, df, lc);
    }
    default:
        *st = EWGSL_ERR_UNSUPPORTED_DIFF;
        return NULL;
    }
}

EshkolSymNode* eshkol_sym_diff(
    EshkolSymArena* arena,
    const EshkolSymNode* expr,
    const char* wrt_var,
    EshkolWgslStatus* out_status
) {
    EshkolWgslStatus local_st = sym_validate_gpu_safe(expr);
    if (!arena || !wrt_var) local_st = EWGSL_ERR_INVALID_ARG;
    if (local_st != EWGSL_OK) {
        if (out_status) *out_status = local_st;
        return NULL;
    }
    EshkolSymNode* raw = sym_diff_inner(arena, expr, wrt_var, 0, &local_st);
    if (local_st != EWGSL_OK || !raw) {
        if (out_status) *out_status = local_st != EWGSL_OK ? local_st : EWGSL_ERR_ALLOC;
        return NULL;
    }
    EshkolSymNode* simp = sym_simplify_depth(arena, raw, 0, &local_st);
    if (local_st != EWGSL_OK || !simp) {
        if (out_status) *out_status = local_st != EWGSL_OK ? local_st : EWGSL_ERR_ALLOC;
        return NULL;
    }
    if (out_status) *out_status = EWGSL_OK;
    return simp;
}

/* ============================================================================
 * WGSL Scalar Expression Emission
 * ========================================================================== */

static EshkolWgslStatus emit_wgsl_expr_inner(
    const EshkolSymNode* expr,
    const char* param_struct,
    EshkolWgslBuf* out,
    int depth
) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > ESHKOL_SYM_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    if (sym_is_forbidden(expr->op)) return EWGSL_ERR_FORBIDDEN_GPU_OP;

    switch (expr->op) {
    case ESYM_CONST:
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        buf_append_f32_lit(out, expr->const_val);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_VAR:
        buf_append_str(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_PARAM:
        buf_append_fmt(out, "%s.%s", param_struct ? param_struct : "law_params", expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG:
        buf_append_str(out, "(-(");
        {
            EshkolWgslStatus s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
            if (s != EWGSL_OK) return s;
        }
        buf_append_str(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        const char* sym = expr->op == ESYM_ADD ? " + "
                        : expr->op == ESYM_SUB ? " - "
                        : expr->op == ESYM_MUL ? " * " : " / ";
        buf_append_str(out, "(");
        EshkolWgslStatus s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, sym);
        s = emit_wgsl_expr_inner(expr->right, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* fn = expr->op == ESYM_POW ? "pow("
                       : expr->op == ESYM_MIN ? "min(" : "max(";
        buf_append_str(out, fn);
        EshkolWgslStatus s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ", ");
        s = emit_wgsl_expr_inner(expr->right, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_SQRT:
    case ESYM_SIN:
    case ESYM_COS:
    case ESYM_EXP:
    case ESYM_LOG:
    case ESYM_ABS: {
        const char* fn = expr->op == ESYM_SQRT ? "sqrt("
                       : expr->op == ESYM_SIN  ? "sin("
                       : expr->op == ESYM_COS  ? "cos("
                       : expr->op == ESYM_EXP  ? "exp("
                       : expr->op == ESYM_LOG  ? "log(" : "abs(";
        buf_append_str(out, fn);
        EshkolWgslStatus s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_LT:
    case ESYM_LE:
    case ESYM_GT:
    case ESYM_GE: {
        const char* sym = expr->op == ESYM_LT ? " < "
                        : expr->op == ESYM_LE ? " <= "
                        : expr->op == ESYM_GT ? " > " : " >= ";
        buf_append_str(out, "(");
        EshkolWgslStatus s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, sym);
        s = emit_wgsl_expr_inner(expr->right, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_IF: {
        buf_append_str(out, "select(");
        EshkolWgslStatus s = emit_wgsl_expr_inner(expr->right, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ", ");
        s = emit_wgsl_expr_inner(expr->left, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ", ");
        s = emit_wgsl_expr_inner(expr->cond, param_struct, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

EshkolWgslStatus eshkol_wgsl_emit_expr(
    const EshkolSymNode* expr,
    const char* param_struct_name,
    EshkolWgslBuf* out
) {
    if (!out) return EWGSL_ERR_NULL;
    EshkolWgslStatus st = sym_validate_gpu_safe(expr);
    if (st != EWGSL_OK) return st;
    return emit_wgsl_expr_inner(expr, param_struct_name, out, 0);
}

/* ============================================================================
 * ULG `peercompute.ulg.law-ir.v1` JSON AST Emission
 * ========================================================================== */

static EshkolWgslStatus emit_json_expr_inner(const EshkolSymNode* expr, EshkolWgslBuf* out, int depth) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > ESHKOL_SYM_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    if (sym_is_forbidden(expr->op)) return EWGSL_ERR_FORBIDDEN_GPU_OP;

    switch (expr->op) {
    case ESYM_CONST:
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        buf_append_fmt(out, "{\"op\":\"const\",\"value\":%.17g}", expr->const_val);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_VAR:
        buf_append_fmt(out, "{\"op\":\"var\",\"name\":\"%s\"}", expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_PARAM:
        buf_append_fmt(out, "{\"op\":\"param\",\"name\":\"%s\"}", expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG:
    case ESYM_SQRT:
    case ESYM_SIN:
    case ESYM_COS:
    case ESYM_EXP:
    case ESYM_LOG:
    case ESYM_ABS: {
        const char* op_name = expr->op == ESYM_NEG  ? "neg"
                            : expr->op == ESYM_SQRT ? "sqrt"
                            : expr->op == ESYM_SIN  ? "sin"
                            : expr->op == ESYM_COS  ? "cos"
                            : expr->op == ESYM_EXP  ? "exp"
                            : expr->op == ESYM_LOG  ? "log" : "abs";
        buf_append_fmt(out, "{\"op\":\"%s\",\"arg\":", op_name);
        EshkolWgslStatus s = emit_json_expr_inner(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, "}");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV:
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* op_name = expr->op == ESYM_ADD ? "add"
                            : expr->op == ESYM_SUB ? "sub"
                            : expr->op == ESYM_MUL ? "mul"
                            : expr->op == ESYM_DIV ? "div"
                            : expr->op == ESYM_POW ? "pow"
                            : expr->op == ESYM_MIN ? "min" : "max";
        buf_append_fmt(out, "{\"op\":\"%s\",\"left\":", op_name);
        EshkolWgslStatus s = emit_json_expr_inner(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ",\"right\":");
        s = emit_json_expr_inner(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, "}");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_LT:
    case ESYM_LE:
    case ESYM_GT:
    case ESYM_GE: {
        const char* op_name = expr->op == ESYM_LT ? "lt"
                            : expr->op == ESYM_LE ? "le"
                            : expr->op == ESYM_GT ? "gt" : "ge";
        buf_append_fmt(out, "{\"op\":\"%s\",\"left\":", op_name);
        EshkolWgslStatus s = emit_json_expr_inner(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ",\"right\":");
        s = emit_json_expr_inner(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, "}");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_IF: {
        buf_append_str(out, "{\"op\":\"select\",\"cond\":");
        EshkolWgslStatus s = emit_json_expr_inner(expr->cond, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ",\"whenTrue\":");
        s = emit_json_expr_inner(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, ",\"whenFalse\":");
        s = emit_json_expr_inner(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        buf_append_str(out, "}");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

EshkolWgslStatus eshkol_wgsl_emit_expr_json(const EshkolSymNode* expr, EshkolWgslBuf* out) {
    if (!out) return EWGSL_ERR_NULL;
    EshkolWgslStatus st = sym_validate_gpu_safe(expr);
    if (st != EWGSL_OK) return st;
    return emit_json_expr_inner(expr, out, 0);
}

EshkolWgslStatus eshkol_wgsl_emit_tait_eos_law_ir_json(
    double j_min,
    double j_max,
    EshkolWgslBuf* out
) {
    if (!out || !isfinite(j_min) || !isfinite(j_max) || !(j_max > j_min)) {
        return EWGSL_ERR_INVALID_ARG;
    }
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);

    /* Build symbolic Tait EOS: p_raw = stiffnessPa * ((1 / j_val)^gamma - 1) */
    EshkolSymNode* j_var = eshkol_sym_var(&arena, "j_val");
    EshkolSymNode* inv_j = eshkol_sym_binop(&arena, ESYM_DIV, eshkol_sym_const(&arena, 1.0), j_var);
    EshkolSymNode* pow_term = eshkol_sym_binop(&arena, ESYM_POW, inv_j, eshkol_sym_param(&arena, "gamma"));
    EshkolSymNode* p_raw = eshkol_sym_binop(
        &arena, ESYM_MUL,
        eshkol_sym_param(&arena, "stiffnessPa"),
        eshkol_sym_binop(&arena, ESYM_SUB, pow_term, eshkol_sym_const(&arena, 1.0))
    );

    EshkolWgslStatus st = EWGSL_OK;
    EshkolSymNode* dp_dj = eshkol_sym_diff(&arena, p_raw, "j_val", &st);
    if (st != EWGSL_OK || !dp_dj) {
        eshkol_sym_arena_free(&arena);
        return st != EWGSL_OK ? st : EWGSL_ERR_ALLOC;
    }

    buf_append_fmt(
        out,
        "{"
        "\"schema\":\"peercompute.ulg.law-ir.v1\","
        "\"id\":\"eshkol-c-tait-eos-cavitation-ad\","
        "\"entryPoint\":\"eval_eshkol_c_tait_eos\","
        "\"params\":[\"stiffnessPa\",\"gamma\"],"
        "\"uniformBinding\":0,"
        "\"resourceBindingTable\":{\"mls-mpm-mechanics\":1},"
        "\"receiptBinding\":2,"
        "\"descriptor\":{"
          "\"id\":\"eshkol-c-tait-eos-cavitation-ad\","
          "\"adapterMode\":\"cell-local\","
          "\"spatialAuthority\":\"canonical-ss-epoch\","
          "\"reads\":[\"mls-mpm-mechanics\"],"
          "\"writes\":[\"mls-mpm-mechanics\"],"
          "\"accumulates\":[],"
          "\"pairedVolumeState\":{\"v0Lane\":\"mls-mpm-mechanics.restVolumeM3\",\"jLane\":\"mls-mpm-mechanics.volumeRatioJ\"},"
          "\"conservedQuantities\":[\"linear-momentum\"],"
          "\"validityDomain\":{\"jMin\":%.17g,\"jMax\":%.17g,\"cavitationFloorGaugePa\":0},"
          "\"fallbackPolicy\":\"strict\""
        "},"
        "\"body\":["
          "{\"op\":\"letRepresentedVolume\",\"name\":\"vol\",\"mode\":\"fromMechanics\"},"
          "{\"op\":\"let\",\"name\":\"j_val\",\"expr\":{\"op\":\"representedVolumeField\",\"varName\":\"vol\",\"prop\":\"j\"}},"
          "{\"op\":\"envelopeCheck\",\"expr\":{\"op\":\"var\",\"name\":\"j_val\"},\"min\":%.17g,\"max\":%.17g,\"policy\":\"strict\"},"
          "{\"op\":\"let\",\"name\":\"p_raw\",\"expr\":",
        j_min, j_max, j_min, j_max
    );
    st = emit_json_expr_inner(p_raw, out, 0);
    if (st == EWGSL_OK) {
        buf_append_str(out, "},{\"op\":\"let\",\"name\":\"dp_dj\",\"expr\":");
        st = emit_json_expr_inner(dp_dj, out, 0);
    }
    if (st == EWGSL_OK) {
        buf_append_str(
            out,
            "},"
            "{\"op\":\"let\",\"name\":\"p_gauge\",\"expr\":{\"op\":\"max\",\"left\":{\"op\":\"const\",\"value\":0},\"right\":{\"op\":\"var\",\"name\":\"p_raw\"}}},"
            "{\"op\":\"let\",\"name\":\"k_eff\",\"expr\":{"
              "\"op\":\"select\","
              "\"cond\":{\"op\":\"le\",\"left\":{\"op\":\"var\",\"name\":\"j_val\"},\"right\":{\"op\":\"const\",\"value\":1}},"
              "\"whenTrue\":{\"op\":\"mul\",\"left\":{\"op\":\"neg\",\"arg\":{\"op\":\"var\",\"name\":\"j_val\"}},\"right\":{\"op\":\"var\",\"name\":\"dp_dj\"}},"
              "\"whenFalse\":{\"op\":\"const\",\"value\":0}"
            "}},"
            "{\"op\":\"laneWrite\",\"resource\":\"mls-mpm-mechanics\",\"field\":\"resolvedAbsolutePressurePa\",\"expr\":{\"op\":\"var\",\"name\":\"p_gauge\"}},"
            "{\"op\":\"laneWrite\",\"resource\":\"mls-mpm-mechanics\",\"field\":\"effectiveBulkModulusPa\",\"expr\":{\"op\":\"var\",\"name\":\"k_eff\"}}"
            "]}"
        );
    }
    eshkol_sym_arena_free(&arena);
    if (out->oom) return EWGSL_ERR_ALLOC;
    return st;
}

EshkolWgslStatus eshkol_wgsl_emit_scalar_ad_kernel(
    const char* entry_point,
    const char* input_var,
    const char* const* param_names,
    size_t param_count,
    const EshkolSymNode* expr,
    const EshkolSymNode* deriv_expr,
    const EshkolLawEnvelope* envelope,
    EshkolWgslBuf* out
) {
    if (!entry_point || entry_point[0] == '\0' || !input_var || input_var[0] == '\0' || !expr || !out) {
        return EWGSL_ERR_INVALID_ARG;
    }
    if (param_count > 0 && !param_names) {
        return EWGSL_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < param_count; ++i) {
        if (!param_names[i] || param_names[i][0] == '\0') {
            return EWGSL_ERR_INVALID_ARG;
        }
    }
    if (envelope) {
        if (!isfinite(envelope->min_val) || !isfinite(envelope->max_val)) {
            return EWGSL_ERR_NON_FINITE_CONST;
        }
    }
    EshkolWgslStatus st = sym_validate_gpu_safe(expr);
    if (st != EWGSL_OK) return st;
    if (deriv_expr) {
        st = sym_validate_gpu_safe(deriv_expr);
        if (st != EWGSL_OK) return st;
    }

    buf_append_str(out, "// Emitted by Eshkol Zero-LLVM C WGSL Emitter (vm_wgsl_emitter.c)\n");
    buf_append_str(out, "struct LawParams {\n");
    buf_append_str(out, "  count: u32,\n  generation: u32,\n  pad0: u32,\n  pad1: u32,\n");
    for (size_t i = 0; i < param_count; ++i) {
        buf_append_fmt(out, "  %s: f32,\n", param_names[i]);
    }
    buf_append_str(out, "};\n");
    buf_append_str(out, "@group(0) @binding(0) var<uniform> law_params: LawParams;\n");
    buf_append_str(out, "@group(0) @binding(1) var<storage, read> law_inputs: array<f32>;\n");
    buf_append_str(out, "@group(0) @binding(2) var<storage, read_write> law_outputs: array<vec4<f32>>;\n");
    buf_append_str(out, "@group(0) @binding(3) var<storage, read_write> law_receipt: array<atomic<u32>>;\n\n");
    buf_append_fmt(out, "@compute @workgroup_size(64, 1, 1)\nfn %s(@builtin(global_invocation_id) gid: vec3<u32>) {\n", entry_point);
    buf_append_str(out, "  let idx = gid.x;\n");
    buf_append_str(out, "  if (idx >= law_params.count) { return; }\n");
    buf_append_str(out, "  if (idx == 0u) { atomicStore(&law_receipt[7], law_params.generation); }\n");
    buf_append_fmt(out, "  let %s: f32 = law_inputs[idx];\n", input_var);

    if (envelope) {
        buf_append_fmt(out, "  if (!(%s == %s) || abs(%s) > 3.4028234e38) {\n", input_var, input_var, input_var);
        buf_append_str(out, "    atomicAdd(&law_receipt[4], 1u);\n");
        buf_append_str(out, "    law_outputs[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n    return;\n  }\n");
        buf_append_fmt(out, "  if (%s < ", input_var);
        buf_append_f32_lit(out, envelope->min_val);
        buf_append_str(out, ") {\n    atomicAdd(&law_receipt[1], 1u);\n");
        if (envelope->strict_policy) {
            buf_append_str(out, "    law_outputs[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n    return;\n");
        } else {
            buf_append_str(out, "    atomicAdd(&law_receipt[5], 1u);\n");
        }
        buf_append_fmt(out, "  } else if (%s > ", input_var);
        buf_append_f32_lit(out, envelope->max_val);
        buf_append_str(out, ") {\n    atomicAdd(&law_receipt[2], 1u);\n");
        if (envelope->strict_policy) {
            buf_append_str(out, "    law_outputs[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n    return;\n");
        } else {
            buf_append_str(out, "    atomicAdd(&law_receipt[5], 1u);\n");
        }
        buf_append_str(out, "  } else {\n    atomicAdd(&law_receipt[0], 1u);\n  }\n");
    }

    buf_append_str(out, "  let value: f32 = ");
    st = emit_wgsl_expr_inner(expr, "law_params", out, 0);
    if (st != EWGSL_OK) return st;
    buf_append_str(out, ";\n  let deriv: f32 = ");
    if (deriv_expr) {
        st = emit_wgsl_expr_inner(deriv_expr, "law_params", out, 0);
        if (st != EWGSL_OK) return st;
    } else {
        buf_append_str(out, "0.0");
    }
    buf_append_str(out, ";\n  law_outputs[idx] = vec4<f32>(value, deriv, 0.0, 1.0);\n}\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}
