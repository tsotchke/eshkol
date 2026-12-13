/**
 * @file eshkol_mpm_emitter.c
 * @brief Multi-target Eshkol Law-Kernel MLS-MPM emitter (WGSL + Metal MSL + C99)
 *        built directly on Colin's zero-LLVM C99 `vm_wgsl_emitter.c` (`fc771717d`).
 *
 * v2 High-Performance Architecture (incorporating all Pro Audit fixes #1..#15):
 *   - Single flat SoA particle arena `p_soa` (9*cap vec4s) -> <= 7/8 storage bindings
 *   - Active-cell compaction + indirect dispatch (`dispatchWorkgroupsIndirect`)
 *   - 2.5 KiB Workgroup-SRAM Cell-Reduced P2G (`mpm_cell_reduce_p2g`, wg=32):
 *       reads each particle ONCE (27x less global DRAM traffic vs gather),
 *       zero atomics, zero CAS spin loops, 100% bitwise deterministic!
 *   - Bank-conflict-free 2-level Blelloch prefix scan (<= 262,144 nodes, no OOB select)
 *   - Exact 3x3 Jacobi SVD (scale-invariant threshold, rank-1 completion, Gram-Schmidt)
 *   - CFL-consistent J2 plasticity (`g_num`), full pinned-particle handling,
 *     IEEE-754 RNE `f64_to_f32` subnormal rounding, and fail-closed `.esk` parser.
 */

#include "eshkol/backend/gpu_law_emitter.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Overflow-Safe Growable Output Buffer
 * ========================================================================== */

static int mbuf_reserve(EshkolWgslBuf* buf, size_t extra) {
    if (!buf || buf->oom) return 0;
    if (extra > SIZE_MAX - buf->len - 1u) {
        buf->oom = 1;
        return 0;
    }
    size_t needed = buf->len + extra + 1u;
    if (needed <= buf->cap) return 1;
    size_t next_cap = buf->cap ? buf->cap : 4096u;
    while (next_cap < needed) {
        if (next_cap > SIZE_MAX / 2u) {
            next_cap = needed;
            break;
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

static void mbuf_cat(EshkolWgslBuf* buf, const char* s) {
    if (!s) return;
    size_t n = strlen(s);
    if (!mbuf_reserve(buf, n)) return;
    memcpy(buf->data + buf->len, s, n);
    buf->len += n;
    buf->data[buf->len] = '\0';
}

static void mbuf_fmt(EshkolWgslBuf* buf, const char* fmt, ...) {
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
    if (!mbuf_reserve(buf, (size_t)needed)) {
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

/* ============================================================================
 * Strict Fail-Closed Pure-Eshkol S-Expression Parser -> EshkolSymArena
 * (Fixes Audit #10a, #10b, #10f, #10g: signature param binding, let vs let*,
 *  string escape safety, trailing form rejection, DAG copy & depth guard)
 * ========================================================================== */

#define ESK_MAX_DEPTH 64
#define ESK_MAX_PARAMS 16
#define ESK_MAX_BINDINGS 64

typedef struct {
    const char* src;
    size_t pos;
    size_t len;
    int err;
} EskLexer;

typedef struct {
    char name[64];
    EshkolSymNode* node;
} EskBinding;

#define ESK_STR_SLAB_BYTES 1024u

/* Arena-owned identifier string slab linked into EshkolSymArena->head so
 * interned identifiers are freed cleanly by eshkol_sym_arena_free() with
 * zero process-global mutable state and zero pool exhaustion across repeated
 * or concurrent parses. */
typedef struct {
    EshkolSymSlab slab; /* slab.len = ESHKOL_SYM_SLAB_CAP so sym_alloc_node skips it */
    size_t used;
    size_t cap;
    char data[ESK_STR_SLAB_BYTES];
} EskArenaStrSlab;

typedef struct {
    EshkolSymArena* arena;
    char sig_params[ESK_MAX_PARAMS][64];
    size_t sig_param_count;
    const char* const* var_names;
    size_t var_count;
    EskBinding env[ESK_MAX_BINDINGS];
    size_t env_count;
    EskArenaStrSlab* str_slab;
    const char* interns[ESK_MAX_PARAMS];
    size_t intern_count;
    int depth;
    EshkolWgslStatus err;
} EskParseCtx;

static const char* arena_intern_ident(EskParseCtx* ctx, const char* tok) {
    if (!ctx || !ctx->arena || !tok) return NULL;
    for (size_t i = 0; i < ctx->intern_count; ++i) {
        if (strcmp(ctx->interns[i], tok) == 0) return ctx->interns[i];
    }
    size_t need = strlen(tok) + 1u;
    if (need > ESK_STR_SLAB_BYTES) return NULL;
    if (!ctx->str_slab || ctx->str_slab->used + need > ctx->str_slab->cap) {
        EskArenaStrSlab* s = (EskArenaStrSlab*)malloc(sizeof(EskArenaStrSlab));
        if (!s) return NULL;
        memset(&s->slab, 0, sizeof(s->slab));
        s->slab.len = ESHKOL_SYM_SLAB_CAP;
        s->used = 0u;
        s->cap = ESK_STR_SLAB_BYTES;
        if (ctx->arena->head) {
            s->slab.next = ctx->arena->head->next;
            ctx->arena->head->next = &s->slab;
        } else {
            s->slab.next = NULL;
            ctx->arena->head = &s->slab;
        }
        ctx->str_slab = s;
    }
    char* dst = ctx->str_slab->data + ctx->str_slab->used;
    memcpy(dst, tok, need);
    ctx->str_slab->used += need;
    if (ctx->intern_count < ESK_MAX_PARAMS) {
        ctx->interns[ctx->intern_count++] = dst;
    }
    return dst;
}

static void lex_skip_ws(EskLexer* lx) {
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == ';') {
            while (lx->pos < lx->len && lx->src[lx->pos] != '\n') lx->pos++;
        } else if (isspace((unsigned char)c)) {
            lx->pos++;
        } else {
            break;
        }
    }
}

static int lex_peek(EskLexer* lx) {
    lex_skip_ws(lx);
    if (lx->pos >= lx->len) return 0;
    return (unsigned char)lx->src[lx->pos];
}

/* Returns 1=ident/paren/number, 2=string literal, 0=EOF/error */
static int lex_next_tok(EskLexer* lx, char* out, size_t out_cap) {
    if (!out || out_cap < 2u) {
        lx->err = 1;
        return 0;
    }
    lex_skip_ws(lx);
    if (lx->pos >= lx->len) return 0;
    char c = lx->src[lx->pos];
    if (c == '(' || c == ')') {
        out[0] = c;
        out[1] = '\0';
        lx->pos++;
        return 1;
    }
    if (c == '"') {
        size_t n = 0;
        lx->pos++;
        int closed = 0;
        while (lx->pos < lx->len) {
            char ch = lx->src[lx->pos++];
            if (ch == '\\') {
                if (lx->pos >= lx->len) { lx->err = 1; return 0; }
                ch = lx->src[lx->pos++];
            } else if (ch == '"') {
                closed = 1;
                break;
            }
            if (n + 1u < out_cap) out[n++] = ch;
        }
        if (!closed) { lx->err = 1; return 0; }
        out[n] = '\0';
        return 2;
    }
    size_t n = 0;
    while (lx->pos < lx->len) {
        char ch = lx->src[lx->pos];
        if (isspace((unsigned char)ch) || ch == '(' || ch == ')' || ch == ';' || ch == '"') break;
        if (n + 1u >= out_cap) {
            lx->err = 1; /* Fail closed on truncated identifier */
            return 0;
        }
        out[n++] = ch;
        lx->pos++;
    }
    out[n] = '\0';
    return n > 0 ? 1 : 0;
}

static void lex_skip_form(EskLexer* lx) {
    char tok[128];
    int kind = lex_next_tok(lx, tok, sizeof(tok));
    if (kind != 1 || strcmp(tok, "(") != 0) return;
    int depth = 1;
    while (depth > 0 && (kind = lex_next_tok(lx, tok, sizeof(tok))) != 0) {
        if (kind == 1 && strcmp(tok, "(") == 0) depth++;
        else if (kind == 1 && strcmp(tok, ")") == 0) depth--;
    }
}

static int parse_number(const char* s, double* out) {
    if (!s || !s[0]) return 0;
    char* end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0') return 0;
    *out = v;
    return 1;
}

static EshkolSymNode* sym_deep_clone(EshkolSymArena* arena, const EshkolSymNode* n, int depth) {
    if (!n || depth > ESK_MAX_DEPTH) return NULL;
    EshkolSymNode* copy = NULL;
    switch (n->op) {
    case ESYM_CONST: return eshkol_sym_const(arena, n->const_val);
    case ESYM_VAR:   return eshkol_sym_var(arena, n->name);
    case ESYM_PARAM: return eshkol_sym_param(arena, n->name);
    default: break;
    }
    if (n->op == ESYM_IF) {
        EshkolSymNode* c = sym_deep_clone(arena, n->cond, depth + 1);
        EshkolSymNode* l = sym_deep_clone(arena, n->left, depth + 1);
        EshkolSymNode* r = sym_deep_clone(arena, n->right, depth + 1);
        if (!c || !l || !r) return NULL;
        return eshkol_sym_if(arena, c, l, r);
    }
    if (n->right) {
        EshkolSymNode* l = sym_deep_clone(arena, n->left, depth + 1);
        EshkolSymNode* r = sym_deep_clone(arena, n->right, depth + 1);
        if (!l || !r) return NULL;
        copy = eshkol_sym_binop(arena, n->op, l, r);
    } else {
        EshkolSymNode* l = sym_deep_clone(arena, n->left, depth + 1);
        if (!l) return NULL;
        copy = eshkol_sym_unop(arena, n->op, l);
    }
    return copy;
}

static EshkolSymNode* parse_expr(EskParseCtx* ctx, EskLexer* lx);

static EshkolSymNode* parse_list_expr(EskParseCtx* ctx, EskLexer* lx) {
    if (++ctx->depth > ESK_MAX_DEPTH) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    char op[128];
    int kind = lex_next_tok(lx, op, sizeof(op));
    if (kind != 1) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        ctx->depth--;
        return NULL;
    }
    if (strcmp(op, "lambda") == 0 || strcmp(op, "closure") == 0) {
        ctx->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
        ctx->depth--;
        return NULL;
    }
    if (strcmp(op, "make-vector") == 0 || strcmp(op, "cons") == 0 || strcmp(op, "list") == 0 || strcmp(op, "set!") == 0) {
        ctx->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
        ctx->depth--;
        return NULL;
    }
    if (strcmp(op, "let*") == 0 || strcmp(op, "let") == 0) {
        int is_let_star = (strcmp(op, "let*") == 0);
        char tok[128];
        if (lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, "(") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
        }
        size_t saved_env = ctx->env_count;
        EskBinding staged[ESK_MAX_BINDINGS];
        size_t staged_count = 0;
        while (lex_peek(lx) == '(') {
            lex_next_tok(lx, tok, sizeof(tok)); /* '(' */
            char bname[64];
            if (lex_next_tok(lx, bname, sizeof(bname)) != 1) {
                ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
            }
            EshkolSymNode* val = parse_expr(ctx, lx);
            if (!val || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
            if (lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
                ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
            }
            if (is_let_star) {
                if (ctx->env_count >= ESK_MAX_BINDINGS) { ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL; }
                snprintf(ctx->env[ctx->env_count].name, sizeof(ctx->env[0].name), "%s", bname);
                ctx->env[ctx->env_count].node = val;
                ctx->env_count++;
            } else {
                if (staged_count >= ESK_MAX_BINDINGS) { ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL; }
                snprintf(staged[staged_count].name, sizeof(staged[0].name), "%s", bname);
                staged[staged_count].node = val;
                staged_count++;
            }
        }
        if (lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
        }
        if (!is_let_star) {
            for (size_t i = 0; i < staged_count; ++i) {
                if (ctx->env_count >= ESK_MAX_BINDINGS) { ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL; }
                ctx->env[ctx->env_count++] = staged[i];
            }
        }
        EshkolSymNode* body = parse_expr(ctx, lx);
        ctx->env_count = saved_env;
        if (!body || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
        /* Reject multi-expression/trailing forms inside let body fail-closed */
        if (lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
        }
        ctx->depth--;
        return body;
    }

    EshkolSymNode* args[16];
    size_t argc = 0;
    while (lex_peek(lx) != ')' && lex_peek(lx) != 0) {
        if (argc >= 16) { ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL; }
        EshkolSymNode* a = parse_expr(ctx, lx);
        if (!a || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
        args[argc++] = a;
    }
    char close_tok[8];
    if (lex_next_tok(lx, close_tok, sizeof(close_tok)) != 1 || strcmp(close_tok, ")") != 0) {
        ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL;
    }
    ctx->depth--;

    if (strcmp(op, "+") == 0 && argc >= 2) {
        EshkolSymNode* acc = args[0];
        for (size_t i = 1; i < argc; ++i) acc = eshkol_sym_binop(ctx->arena, ESYM_ADD, acc, args[i]);
        return acc;
    }
    if (strcmp(op, "*") == 0 && argc >= 2) {
        EshkolSymNode* acc = args[0];
        for (size_t i = 1; i < argc; ++i) acc = eshkol_sym_binop(ctx->arena, ESYM_MUL, acc, args[i]);
        return acc;
    }
    if (strcmp(op, "-") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_NEG, args[0]);
    if (strcmp(op, "-") == 0 && argc >= 2) {
        EshkolSymNode* acc = args[0];
        for (size_t i = 1; i < argc; ++i) acc = eshkol_sym_binop(ctx->arena, ESYM_SUB, acc, args[i]);
        return acc;
    }
    if (strcmp(op, "/") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_DIV, args[0], args[1]);
    if ((strcmp(op, "expt") == 0 || strcmp(op, "pow") == 0) && argc == 2)
        return eshkol_sym_binop(ctx->arena, ESYM_POW, args[0], args[1]);
    if (strcmp(op, "min") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_MIN, args[0], args[1]);
    if (strcmp(op, "max") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_MAX, args[0], args[1]);
    if (strcmp(op, "sqrt") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_SQRT, args[0]);
    if (strcmp(op, "sin") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_SIN, args[0]);
    if (strcmp(op, "cos") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_COS, args[0]);
    if (strcmp(op, "exp") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_EXP, args[0]);
    if (strcmp(op, "log") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_LOG, args[0]);
    if (strcmp(op, "abs") == 0 && argc == 1) return eshkol_sym_unop(ctx->arena, ESYM_ABS, args[0]);
    if (strcmp(op, "<") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_LT, args[0], args[1]);
    if (strcmp(op, "<=") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_LE, args[0], args[1]);
    if (strcmp(op, ">") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_GT, args[0], args[1]);
    if (strcmp(op, ">=") == 0 && argc == 2) return eshkol_sym_binop(ctx->arena, ESYM_GE, args[0], args[1]);
    if (strcmp(op, "if") == 0 && argc == 3) return eshkol_sym_if(ctx->arena, args[0], args[1], args[2]);

    ctx->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
    return NULL;
}

static EshkolSymNode* parse_expr(EskParseCtx* ctx, EskLexer* lx) {
    char tok[128];
    int kind = lex_next_tok(lx, tok, sizeof(tok));
    if (kind != 1 || lx->err) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    if (strcmp(tok, "(") == 0) return parse_list_expr(ctx, lx);
    double num = 0.0;
    if (parse_number(tok, &num)) {
        if (!isfinite(num)) { ctx->err = EWGSL_ERR_NON_FINITE_CONST; return NULL; }
        return eshkol_sym_const(ctx->arena, num);
    }
    /* Lexical let/let* lookup -> deep clone so DAG nodes never alias under simplify */
    for (size_t i = ctx->env_count; i > 0; --i) {
        if (strcmp(ctx->env[i - 1].name, tok) == 0) {
            EshkolSymNode* cloned = sym_deep_clone(ctx->arena, ctx->env[i - 1].node, 0);
            if (!cloned) ctx->err = EWGSL_ERR_ALLOC;
            return cloned;
        }
    }
    /* Verify symbol is actually declared in the function's formal signature! */
    int declared = 0;
    for (size_t i = 0; i < ctx->sig_param_count; ++i) {
        if (strcmp(ctx->sig_params[i], tok) == 0) { declared = 1; break; }
    }
    if (!declared) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    const char* interned = arena_intern_ident(ctx, tok);
    if (!interned) { ctx->err = EWGSL_ERR_ALLOC; return NULL; }
    for (size_t i = 0; i < ctx->var_count; ++i) {
        if (strcmp(ctx->var_names[i], tok) == 0) {
            return eshkol_sym_var(ctx->arena, interned);
        }
    }
    return eshkol_sym_param(ctx->arena, interned);
}

EshkolWgslStatus eshkol_sym_parse_esk_define(
    EshkolSymArena* arena,
    const char* esk_source,
    const char* define_name,
    const char* const* var_names,
    size_t var_count,
    EshkolSymNode** out_expr
) {
    if (!arena || !esk_source || !define_name || !out_expr) return EWGSL_ERR_INVALID_ARG;
    if (var_count > 0 && !var_names) return EWGSL_ERR_INVALID_ARG;
    for (size_t i = 0; i < var_count; ++i) {
        if (!var_names[i] || var_names[i][0] == '\0') return EWGSL_ERR_INVALID_ARG;
    }
    *out_expr = NULL;

    EskLexer lx = { esk_source, 0, strlen(esk_source), 0 };
    char tok[128];
    while (lex_peek(&lx) != 0 && !lx.err) {
        if (lex_peek(&lx) != '(') {
            lex_next_tok(&lx, tok, sizeof(tok));
            continue;
        }
        size_t form_start = lx.pos;
        lex_next_tok(&lx, tok, sizeof(tok)); /* '(' */
        if (lex_next_tok(&lx, tok, sizeof(tok)) != 1) break;
        if (strcmp(tok, "define") != 0 || lex_peek(&lx) != '(') {
            lx.pos = form_start;
            lex_skip_form(&lx);
            continue;
        }
        lex_next_tok(&lx, tok, sizeof(tok)); /* '(' of signature */
        char fn_name[128];
        if (lex_next_tok(&lx, fn_name, sizeof(fn_name)) != 1) return EWGSL_ERR_INVALID_ARG;
        if (strcmp(fn_name, define_name) != 0) {
            lx.pos = form_start;
            lex_skip_form(&lx);
            continue;
        }

        EskParseCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.arena = arena;
        ctx.var_names = var_names;
        ctx.var_count = var_count;
        ctx.err = EWGSL_OK;

        /* Capture formal parameter names (both `(p : type)` and untyped `p`) */
        while (lex_peek(&lx) != ')' && lex_peek(&lx) != 0) {
            if (lex_peek(&lx) == '(') {
                lex_next_tok(&lx, tok, sizeof(tok)); /* '(' */
                char pname[64];
                if (lex_next_tok(&lx, pname, sizeof(pname)) != 1) return EWGSL_ERR_INVALID_ARG;
                if (ctx.sig_param_count >= ESK_MAX_PARAMS) return EWGSL_ERR_INVALID_ARG;
                snprintf(ctx.sig_params[ctx.sig_param_count++], 64, "%s", pname);
                int d = 1;
                while (d > 0 && lex_next_tok(&lx, tok, sizeof(tok))) {
                    if (strcmp(tok, "(") == 0) d++;
                    else if (strcmp(tok, ")") == 0) d--;
                }
            } else {
                char pname[64];
                if (lex_next_tok(&lx, pname, sizeof(pname)) != 1) return EWGSL_ERR_INVALID_ARG;
                if (ctx.sig_param_count >= ESK_MAX_PARAMS) return EWGSL_ERR_INVALID_ARG;
                snprintf(ctx.sig_params[ctx.sig_param_count++], 64, "%s", pname);
            }
        }
        if (lex_next_tok(&lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) return EWGSL_ERR_INVALID_ARG;

        /* Verify formal parameter signature matches var_names positionally & exactly (Audit #10a, #11) */
        if (ctx.sig_param_count != var_count) return EWGSL_ERR_INVALID_ARG;
        for (size_t i = 0; i < var_count; ++i) {
            if (strcmp(ctx.sig_params[i], var_names[i]) != 0) return EWGSL_ERR_INVALID_ARG;
        }

        /* Optional return type `: real` */
        size_t before_ret = lx.pos;
        if (lex_next_tok(&lx, tok, sizeof(tok)) == 1 && strcmp(tok, ":") == 0) {
            if (lex_next_tok(&lx, tok, sizeof(tok)) != 1) return EWGSL_ERR_INVALID_ARG;
        } else {
            lx.pos = before_ret;
        }

        EshkolSymNode* expr = parse_expr(&ctx, &lx);
        if (ctx.err != EWGSL_OK || !expr) return ctx.err != EWGSL_OK ? ctx.err : EWGSL_ERR_INVALID_ARG;

        /* Fail-closed: consume exact closing ')' of `(define ...)` (reject trailing forms!) */
        if (lex_next_tok(&lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            return EWGSL_ERR_FORBIDDEN_GPU_OP;
        }

        EshkolSymNode* simp = eshkol_sym_simplify(arena, expr);
        if (!simp) return EWGSL_ERR_ALLOC;
        *out_expr = simp;
        return EWGSL_OK;
    }
    return EWGSL_ERR_INVALID_ARG;
}

/* Lexer-based top-level `(define (name ...))` detector (skips comments & strings; Audit #11).
 * Returns 1 if present, 0 if absent, -1 on lexer error. */
static int esk_has_define(const char* esk_source, const char* define_name) {
    if (!esk_source || !define_name) return 0;
    EskLexer lx = { esk_source, 0, strlen(esk_source), 0 };
    char tok[128];
    while (lex_peek(&lx) != 0 && !lx.err) {
        if (lex_peek(&lx) != '(') {
            lex_next_tok(&lx, tok, sizeof(tok));
            continue;
        }
        size_t form_start = lx.pos;
        lex_next_tok(&lx, tok, sizeof(tok)); /* '(' */
        if (lex_next_tok(&lx, tok, sizeof(tok)) != 1) break;
        if (strcmp(tok, "define") == 0 && lex_peek(&lx) == '(') {
            lex_next_tok(&lx, tok, sizeof(tok)); /* '(' */
            char fn_name[128];
            if (lex_next_tok(&lx, fn_name, sizeof(fn_name)) == 1 && strcmp(fn_name, define_name) == 0) {
                return 1;
            }
        }
        lx.pos = form_start;
        lex_skip_form(&lx);
    }
    return lx.err ? -1 : 0;
}

EshkolWgslStatus eshkol_mpm_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolMpmPrecision precision,
    EshkolMpmKernelSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->precision = precision;
    out_spec->workgroup_size_1d = 64;
    out_spec->max_cell_sort_len = 256;
    out_spec->enable_cell_sort = 1;

    EshkolSymNode* iso_p = NULL;
    EshkolSymNode* tait_p = NULL;
    EshkolSymNode* stefan_mf = NULL;
    EshkolSymNode* fourier_a = NULL;
    EshkolSymNode* rep_m = NULL;
    EshkolWgslStatus st = EWGSL_OK;

    if (esk_source) {
        const char* iso_vars[2] = { "J", "k_vol" };
        st = eshkol_sym_parse_esk_define(arena, esk_source, "neohookean-iso-pressure", iso_vars, 2, &iso_p);
        if (st != EWGSL_OK) return st;

        /* Optional laws: lexer-scanned so comments/strings never trigger false positives and whitespace variations always match */
        int has_tait = esk_has_define(esk_source, "tait-eos-pressure");
        if (has_tait < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_tait > 0) {
            const char* tait_vars[3] = { "j_val", "stiffnessPa", "gamma" };
            st = eshkol_sym_parse_esk_define(arena, esk_source, "tait-eos-pressure", tait_vars, 3, &tait_p);
            if (st != EWGSL_OK) return st;
        }
        int has_stefan = esk_has_define(esk_source, "stefan-melt-fraction");
        if (has_stefan < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_stefan > 0) {
            const char* sm_vars[3] = { "h_spec", "h_sol", "dh_fus" };
            st = eshkol_sym_parse_esk_define(arena, esk_source, "stefan-melt-fraction", sm_vars, 3, &stefan_mf);
            if (st != EWGSL_OK) return st;
        }
        int has_fourier = esk_has_define(esk_source, "fourier-cond-alpha");
        if (has_fourier < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_fourier > 0) {
            const char* fa_vars[5] = { "k_th", "rho0", "cp_mat", "dt", "dx_min" };
            st = eshkol_sym_parse_esk_define(arena, esk_source, "fourier-cond-alpha", fa_vars, 5, &fourier_a);
            if (st != EWGSL_OK) return st;
        }
        int has_rep = esk_has_define(esk_source, "representative-mass-scale");
        if (has_rep < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_rep > 0) {
            const char* rm_vars[2] = { "mass_phys", "rep_count" };
            st = eshkol_sym_parse_esk_define(arena, esk_source, "representative-mass-scale", rm_vars, 2, &rep_m);
            if (st != EWGSL_OK) return st;
        }
    } else {
        EshkolSymNode* j = eshkol_sym_var(arena, "J");
        EshkolSymNode* kv = eshkol_sym_var(arena, "k_vol");
        iso_p = eshkol_sym_binop(
            arena, ESYM_MUL, kv,
            eshkol_sym_binop(arena, ESYM_MUL, eshkol_sym_binop(arena, ESYM_SUB, j, eshkol_sym_const(arena, 1.0)), j)
        );
    }

    if (!tait_p) {
        EshkolSymNode* jv = eshkol_sym_var(arena, "j_val");
        tait_p = eshkol_sym_binop(
            arena, ESYM_MUL,
            eshkol_sym_var(arena, "stiffnessPa"),
            eshkol_sym_binop(
                arena, ESYM_SUB,
                eshkol_sym_binop(
                    arena, ESYM_POW,
                    eshkol_sym_binop(arena, ESYM_DIV, eshkol_sym_const(arena, 1.0), jv),
                    eshkol_sym_var(arena, "gamma")
                ),
                eshkol_sym_const(arena, 1.0)
            )
        );
    }
    if (!stefan_mf) {
        stefan_mf = eshkol_sym_binop(
            arena, ESYM_MIN, eshkol_sym_const(arena, 1.0),
            eshkol_sym_binop(
                arena, ESYM_MAX, eshkol_sym_const(arena, 0.0),
                eshkol_sym_binop(
                    arena, ESYM_DIV,
                    eshkol_sym_binop(arena, ESYM_SUB, eshkol_sym_var(arena, "h_spec"), eshkol_sym_var(arena, "h_sol")),
                    eshkol_sym_var(arena, "dh_fus")
                )
            )
        );
    }
    if (!fourier_a) {
        EshkolSymNode* diff = eshkol_sym_binop(
            arena, ESYM_DIV, eshkol_sym_var(arena, "k_th"),
            eshkol_sym_binop(arena, ESYM_MUL, eshkol_sym_var(arena, "rho0"), eshkol_sym_var(arena, "cp_mat"))
        );
        EshkolSymNode* dx2 = eshkol_sym_binop(arena, ESYM_MUL, eshkol_sym_var(arena, "dx_min"), eshkol_sym_var(arena, "dx_min"));
        fourier_a = eshkol_sym_binop(
            arena, ESYM_MIN, eshkol_sym_const(arena, 0.20),
            eshkol_sym_binop(
                arena, ESYM_MAX, eshkol_sym_const(arena, 0.0),
                eshkol_sym_binop(
                    arena, ESYM_MUL, eshkol_sym_const(arena, 2.0),
                    eshkol_sym_binop(arena, ESYM_DIV, eshkol_sym_binop(arena, ESYM_MUL, diff, eshkol_sym_var(arena, "dt")), dx2)
                )
            )
        );
    }
    if (!rep_m) {
        rep_m = eshkol_sym_binop(
            arena, ESYM_MUL, eshkol_sym_var(arena, "mass_phys"),
            eshkol_sym_binop(arena, ESYM_MAX, eshkol_sym_const(arena, 1.0), eshkol_sym_var(arena, "rep_count"))
        );
    }

    EshkolSymNode* iso_dp = eshkol_sym_diff(arena, iso_p, "J", &st);
    if (st != EWGSL_OK || !iso_dp) return st != EWGSL_OK ? st : EWGSL_ERR_ALLOC;
    EshkolSymNode* tait_dp = eshkol_sym_diff(arena, tait_p, "j_val", &st);
    if (st != EWGSL_OK || !tait_dp) return st != EWGSL_OK ? st : EWGSL_ERR_ALLOC;

    out_spec->iso_pressure_expr = iso_p;
    out_spec->iso_stiffness_expr = iso_dp;
    out_spec->tait_pressure_expr = tait_p;
    out_spec->tait_stiffness_expr = tait_dp;
    out_spec->stefan_melt_expr = stefan_mf;
    out_spec->fourier_alpha_expr = fourier_a;
    out_spec->rep_mass_expr = rep_m;
    return EWGSL_OK;
}

/* ============================================================================
 * Expression Emitters (Metal MSL, C99 with guaranteed floating literals, sf64)
 * ========================================================================== */

static void append_float_lit(EshkolWgslBuf* out, double v, int is_f32) {
    char tmp[64];
    if (is_f32) snprintf(tmp, sizeof(tmp), "%.9g", v);
    else snprintf(tmp, sizeof(tmp), "%.17g", v);
    mbuf_cat(out, tmp);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) {
        mbuf_cat(out, ".0");
    }
    if (is_f32) mbuf_cat(out, "f");
}

#define MPM_EMIT_MAX_DEPTH 256

static EshkolWgslStatus emit_c_style_expr_depth(
    const EshkolSymNode* expr,
    const char* param_prefix,
    int is_f32,
    EshkolWgslBuf* out,
    int depth
) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > MPM_EMIT_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    switch (expr->op) {
    case ESYM_CONST:
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        append_float_lit(out, expr->const_val, is_f32);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_VAR:
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        mbuf_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_PARAM:
        if (!param_prefix) return EWGSL_ERR_FORBIDDEN_GPU_OP;
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        if (param_prefix[0]) mbuf_fmt(out, "%s%s", param_prefix, expr->name);
        else mbuf_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG:
        mbuf_cat(out, "(-(");
        { EshkolWgslStatus s = emit_c_style_expr_depth(expr->left, param_prefix, is_f32, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        const char* sym = expr->op == ESYM_ADD ? " + " : expr->op == ESYM_SUB ? " - " : expr->op == ESYM_MUL ? " * " : " / ";
        mbuf_cat(out, "(");
        EshkolWgslStatus s = emit_c_style_expr_depth(expr->left, param_prefix, is_f32, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, sym);
        s = emit_c_style_expr_depth(expr->right, param_prefix, is_f32, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* fn = expr->op == ESYM_POW ? "pow("
                       : expr->op == ESYM_MIN ? (is_f32 ? "min(" : "fmin(")
                       : (is_f32 ? "max(" : "fmax(");
        mbuf_cat(out, fn);
        EshkolWgslStatus s = emit_c_style_expr_depth(expr->left, param_prefix, is_f32, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ", ");
        s = emit_c_style_expr_depth(expr->right, param_prefix, is_f32, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_SQRT:
    case ESYM_SIN:
    case ESYM_COS:
    case ESYM_EXP:
    case ESYM_LOG:
    case ESYM_ABS: {
        const char* fn = expr->op == ESYM_SQRT ? "sqrt(" : expr->op == ESYM_SIN ? "sin(" :
                         expr->op == ESYM_COS ? "cos(" : expr->op == ESYM_EXP ? "exp(" :
                         expr->op == ESYM_LOG ? "log(" : "fabs(";
        mbuf_cat(out, fn);
        EshkolWgslStatus s = emit_c_style_expr_depth(expr->left, param_prefix, is_f32, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

static EshkolWgslStatus emit_c_style_expr(
    const EshkolSymNode* expr,
    const char* param_prefix,
    int is_f32,
    EshkolWgslBuf* out
) {
    return emit_c_style_expr_depth(expr, param_prefix, is_f32, out, 0);
}

static void append_glsl_float_lit(EshkolWgslBuf* out, double v, int is_f64) {
    char tmp[64];
    if (is_f64) snprintf(tmp, sizeof(tmp), "%.17g", v);
    else snprintf(tmp, sizeof(tmp), "%.9g", v);
    mbuf_cat(out, tmp);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) {
        mbuf_cat(out, ".0");
    }
    if (is_f64) mbuf_cat(out, "lf");
}

static EshkolWgslStatus emit_glsl_expr_depth(
    const EshkolSymNode* expr,
    int is_f64,
    EshkolWgslBuf* out,
    int depth
) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > MPM_EMIT_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    switch (expr->op) {
    case ESYM_CONST:
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        append_glsl_float_lit(out, expr->const_val, is_f64);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_VAR:
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        mbuf_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_PARAM:
        /* Fail closed: GLSL kernels pass all scalar law inputs as explicit parameters */
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    case ESYM_NEG:
        mbuf_cat(out, "(-(");
        { EshkolWgslStatus s = emit_glsl_expr_depth(expr->left, is_f64, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        const char* sym = expr->op == ESYM_ADD ? " + " : expr->op == ESYM_SUB ? " - " : expr->op == ESYM_MUL ? " * " : " / ";
        mbuf_cat(out, "(");
        EshkolWgslStatus s = emit_glsl_expr_depth(expr->left, is_f64, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, sym);
        s = emit_glsl_expr_depth(expr->right, is_f64, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* fn = expr->op == ESYM_POW ? (is_f64 ? "ulg_pow_f64(" : "pow(")
                       : expr->op == ESYM_MIN ? "min("
                       : "max(";
        mbuf_cat(out, fn);
        EshkolWgslStatus s = emit_glsl_expr_depth(expr->left, is_f64, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ", ");
        s = emit_glsl_expr_depth(expr->right, is_f64, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_SQRT:
    case ESYM_SIN:
    case ESYM_COS:
    case ESYM_EXP:
    case ESYM_LOG:
    case ESYM_ABS: {
        const char* fn = expr->op == ESYM_SQRT ? "sqrt("
                       : expr->op == ESYM_ABS  ? "abs("
                       : expr->op == ESYM_SIN  ? (is_f64 ? "ulg_sin_f64(" : "sin(")
                       : expr->op == ESYM_COS  ? (is_f64 ? "ulg_cos_f64(" : "cos(")
                       : expr->op == ESYM_EXP  ? (is_f64 ? "ulg_exp_f64(" : "exp(")
                       : (is_f64 ? "ulg_log_f64(" : "log(");
        mbuf_cat(out, fn);
        EshkolWgslStatus s = emit_glsl_expr_depth(expr->left, is_f64, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

static EshkolWgslStatus emit_glsl_expr(
    const EshkolSymNode* expr,
    int is_f64,
    EshkolWgslBuf* out
) {
    return emit_glsl_expr_depth(expr, is_f64, out, 0);
}

static void emit_sf64_const_wgsl(EshkolWgslBuf* out, double v) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    mbuf_fmt(out, "vec2<u32>(0x%08xu, 0x%08xu)", (uint32_t)(bits & 0xffffffffu), (uint32_t)(bits >> 32));
}

static EshkolWgslStatus emit_sf64_wgsl_expr_depth(const EshkolSymNode* expr, EshkolWgslBuf* out, int depth) {
    if (!expr) return EWGSL_ERR_NULL;
    if (depth > MPM_EMIT_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    switch (expr->op) {
    case ESYM_CONST:
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        emit_sf64_const_wgsl(out, expr->const_val);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_VAR:
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        mbuf_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG:
        mbuf_cat(out, "f64_neg(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ABS:
        mbuf_cat(out, "f64_abs(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ADD:
        mbuf_cat(out, "f64_add(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ", ");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->right, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_SUB:
        mbuf_cat(out, "f64_add(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ", f64_neg(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->right, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_MUL:
        mbuf_cat(out, "f64_mul(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ", ");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->right, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_DIV:
        mbuf_cat(out, "f64_div(");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->left, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ", ");
        { EshkolWgslStatus s = emit_sf64_wgsl_expr_depth(expr->right, out, depth + 1); if (s != EWGSL_OK) return s; }
        mbuf_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    default:
        /* Fail closed on unbound ESYM_PARAM or unsupported transcendentals */
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

static EshkolWgslStatus emit_sf64_wgsl_expr(const EshkolSymNode* expr, EshkolWgslBuf* out) {
    return emit_sf64_wgsl_expr_depth(expr, out, 0);
}

/* ============================================================================
 * Eshkol v1.4.0 Bit-Exact IEEE-754 `sf64` WGSL Prelude + RNE Subnormal f64_to_f32
 * ========================================================================== */

static void emit_wgsl_sf64_prelude(EshkolWgslBuf* out) {
    mbuf_cat(out,
        "// ---- Eshkol v1.4.0 Bit-Exact IEEE-754 Binary64 Softfloat (sf64) ----\n"
        "fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  let lo = a.x + b.x;\n"
        "  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));\n"
        "}\n"
        "fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));\n"
        "}\n"
        "fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {\n"
        "  return a.y < b.y || (a.y == b.y && a.x < b.x);\n"
        "}\n"
        "fn u64_zero(a: vec2<u32>) -> bool { return (a.x | a.y) == 0u; }\n"
        "fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {\n"
        "  if (n == 0u) { return a; }\n"
        "  if (n >= 64u) { return vec2<u32>(0u, 0u); }\n"
        "  if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }\n"
        "  return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));\n"
        "}\n"
        "fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {\n"
        "  if (n == 0u) { return a; }\n"
        "  if (n >= 64u) { return vec2<u32>(0u, 0u); }\n"
        "  if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }\n"
        "  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);\n"
        "}\n"
        "fn u64_shr_jam(a: vec2<u32>, n: u32) -> vec2<u32> {\n"
        "  if (n == 0u) { return a; }\n"
        "  if (n >= 64u) { return vec2<u32>(select(0u, 1u, !u64_zero(a)), 0u); }\n"
        "  let r = u64_shr(a, n);\n"
        "  let back = u64_shl(r, n);\n"
        "  return vec2<u32>(r.x | select(0u, 1u, back.x != a.x || back.y != a.y), r.y);\n"
        "}\n"
        "fn u64_clz(a: vec2<u32>) -> u32 {\n"
        "  if (a.y != 0u) { return countLeadingZeros(a.y); }\n"
        "  return 32u + countLeadingZeros(a.x);\n"
        "}\n"
        "fn mul32(a: u32, b: u32) -> vec2<u32> {\n"
        "  let a0 = a & 0xFFFFu; let a1 = a >> 16u;\n"
        "  let b0 = b & 0xFFFFu; let b1 = b >> 16u;\n"
        "  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;\n"
        "  let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);\n"
        "  return vec2<u32>((p00 & 0xFFFFu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));\n"
        "}\n"
        "struct U128 { hi: vec2<u32>, lo: vec2<u32> };\n"
        "fn mul64(a: vec2<u32>, b: vec2<u32>) -> U128 {\n"
        "  let p0 = mul32(a.x, b.x); let p1 = mul32(a.x, b.y);\n"
        "  let p2 = mul32(a.y, b.x); let p3 = mul32(a.y, b.y);\n"
        "  let t1 = p0.y + p1.x; let w1 = t1 + p2.x;\n"
        "  let c1 = select(0u, 1u, t1 < p0.y) + select(0u, 1u, w1 < t1);\n"
        "  let t2 = p1.y + p2.y; let t3 = t2 + p3.x; let w2 = t3 + c1;\n"
        "  let c2 = select(0u, 1u, t2 < p1.y) + select(0u, 1u, t3 < t2) + select(0u, 1u, w2 < t3);\n"
        "  return U128(vec2<u32>(w2, p3.y + c2), vec2<u32>(p0.x, w1));\n"
        "}\n"
    );
    mbuf_cat(out,
        "fn f64_exp(a: vec2<u32>) -> u32 { return (a.y >> 20u) & 0x7FFu; }\n"
        "fn f64_frac(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0xFFFFFu); }\n"
        "fn f64_neg_bit(a: vec2<u32>) -> bool { return (a.y >> 31u) != 0u; }\n"
        "fn f64_is_nan(a: vec2<u32>) -> bool { return f64_exp(a) == 0x7FFu && !u64_zero(f64_frac(a)); }\n"
        "fn f64_is_zero(a: vec2<u32>) -> bool { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }\n"
        "fn f64_nan(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  if (f64_is_nan(a)) { return vec2<u32>(a.x, a.y | 0x80000u); }\n"
        "  return vec2<u32>(b.x, b.y | 0x80000u);\n"
        "}\n"
        "fn f64_signed(neg: bool, bits_hi: u32) -> vec2<u32> { return vec2<u32>(0u, bits_hi | select(0u, 0x80000000u, neg)); }\n"
        "fn f64_qnan() -> vec2<u32> { return vec2<u32>(0u, 0x7FF80000u); }\n"
        "fn f64_neg(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y ^ 0x80000000u); }\n"
        "fn f64_abs(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0x7FFFFFFFu); }\n"
        "fn f64_round_pack(neg: bool, exp_in: i32, sig_in: vec2<u32>) -> vec2<u32> {\n"
        "  var e = exp_in; var sig = sig_in;\n"
        "  if (e < 0) { sig = u64_shr_jam(sig, u32(min(-e, 64))); e = 0; }\n"
        "  else if (e >= 0x7FD) {\n"
        "    if (e > 0x7FD || !u64_lt(u64_add(sig, vec2<u32>(0x200u, 0u)), vec2<u32>(0u, 0x80000000u))) { return f64_signed(neg, 0x7FF00000u); }\n"
        "  }\n"
        "  let round_bits = sig.x & 0x3FFu;\n"
        "  sig = u64_shr(u64_add(sig, vec2<u32>(0x200u, 0u)), 10u);\n"
        "  if (round_bits == 0x200u) { sig.x = sig.x & 0xFFFFFFFEu; }\n"
        "  if (u64_zero(sig)) { e = 0; }\n"
        "  return u64_add(vec2<u32>(0u, select(0u, 0x80000000u, neg) | (u32(e) << 20u)), sig);\n"
        "}\n"
        "fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  let na = f64_neg_bit(a); let nb = f64_neg_bit(b);\n"
        "  let ea = f64_exp(a); let eb = f64_exp(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }\n"
        "  if (ea == 0x7FFu) { if (eb == 0x7FFu && na != nb) { return f64_qnan(); } return a; }\n"
        "  if (eb == 0x7FFu) { return b; }\n"
        "  let za = f64_is_zero(a); let zb = f64_is_zero(b);\n"
        "  if (za && zb) { return f64_signed(na && nb, 0u); }\n"
        "  if (za) { return b; } if (zb) { return a; }\n"
        "  var fa = f64_frac(a); var fb = f64_frac(b);\n"
        "  var xa = i32(ea); var xb = i32(eb);\n"
        "  if (ea == 0u) { xa = 1; } else { fa.y = fa.y | 0x100000u; }\n"
        "  if (eb == 0u) { xb = 1; } else { fb.y = fb.y | 0x100000u; }\n"
        "  fa = u64_shl(fa, 10u); fb = u64_shl(fb, 10u);\n"
        "  var ez = xa;\n"
        "  if (xa > xb) { fb = u64_shr_jam(fb, u32(xa - xb)); }\n"
        "  else if (xb > xa) { fa = u64_shr_jam(fa, u32(xb - xa)); ez = xb; }\n"
        "  var nz = na; var fz: vec2<u32>;\n"
        "  if (na == nb) {\n"
        "    fz = u64_add(fa, fb);\n"
        "    if (fz.y >= 0x80000000u) { fz = u64_shr_jam(fz, 1u); ez = ez + 1; }\n"
        "  } else {\n"
        "    if (u64_lt(fa, fb)) { nz = nb; fz = u64_sub(fb, fa); }\n"
        "    else if (u64_lt(fb, fa)) { fz = u64_sub(fa, fb); }\n"
        "    else { return vec2<u32>(0u, 0u); }\n"
        "    let sh = i32(u64_clz(fz)) - 1;\n"
        "    if (sh > 0) { fz = u64_shl(fz, u32(sh)); ez = ez - sh; }\n"
        "  }\n"
        "  return f64_round_pack(nz, ez - 1, fz);\n"
        "}\n"
        "struct Norm64 { sig: vec2<u32>, e: i32 };\n"
        "fn f64_norm(a: vec2<u32>) -> Norm64 {\n"
        "  let ea = f64_exp(a); var f = f64_frac(a);\n"
        "  if (ea == 0u) { let s = u64_clz(f) - 11u; return Norm64(u64_shl(f, s), 1 - i32(s)); }\n"
        "  f.y = f.y | 0x100000u; return Norm64(f, i32(ea));\n"
        "}\n"
        "fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  let nz = f64_neg_bit(a) != f64_neg_bit(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }\n"
        "  if (f64_exp(a) == 0x7FFu) { if (f64_is_zero(b)) { return f64_qnan(); } return f64_signed(nz, 0x7FF00000u); }\n"
        "  if (f64_exp(b) == 0x7FFu) { if (f64_is_zero(a)) { return f64_qnan(); } return f64_signed(nz, 0x7FF00000u); }\n"
        "  if (f64_is_zero(a) || f64_is_zero(b)) { return f64_signed(nz, 0u); }\n"
        "  let ma = f64_norm(a); let mb = f64_norm(b);\n"
        "  var ez = ma.e + mb.e - 0x3FF;\n"
        "  let prod = mul64(u64_shl(ma.sig, 10u), u64_shl(mb.sig, 11u));\n"
        "  var fz = prod.hi;\n"
        "  if (!u64_zero(prod.lo)) { fz.x = fz.x | 1u; }\n"
        "  if (fz.y < 0x40000000u) { ez = ez - 1; fz = u64_shl(fz, 1u); }\n"
        "  return f64_round_pack(nz, ez, fz);\n"
        "}\n"
        "fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  let nz = f64_neg_bit(a) != f64_neg_bit(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }\n"
        "  if (f64_exp(a) == 0x7FFu) { if (f64_exp(b) == 0x7FFu) { return f64_qnan(); } return f64_signed(nz, 0x7FF00000u); }\n"
        "  if (f64_exp(b) == 0x7FFu) { return f64_signed(nz, 0u); }\n"
        "  if (f64_is_zero(b)) { if (f64_is_zero(a)) { return f64_qnan(); } return f64_signed(nz, 0x7FF00000u); }\n"
        "  if (f64_is_zero(a)) { return f64_signed(nz, 0u); }\n"
        "  let ma = f64_norm(a); let mb = f64_norm(b);\n"
        "  var ez = ma.e - mb.e + 0x3FE;\n"
        "  var rem = ma.sig;\n"
        "  if (u64_lt(rem, mb.sig)) { ez = ez - 1; rem = u64_shl(rem, 1u); }\n"
        "  var q = vec2<u32>(0u, 0u);\n"
        "  for (var i = 0u; i < 63u; i = i + 1u) {\n"
        "    q = u64_shl(q, 1u);\n"
        "    if (!u64_lt(rem, mb.sig)) { rem = u64_sub(rem, mb.sig); q.x = q.x | 1u; }\n"
        "    rem = u64_shl(rem, 1u);\n"
        "  }\n"
        "  if (!u64_zero(rem)) { q.x = q.x | 1u; }\n"
        "  return f64_round_pack(nz, ez, q);\n"
        "}\n"
        "fn f32_to_f64(x: f32) -> vec2<u32> {\n"
        "  let u = bitcast<u32>(x);\n"
        "  let sign = u & 0x80000000u;\n"
        "  let exp32 = (u >> 23u) & 0xFFu;\n"
        "  var frac = u & 0x7FFFFFu;\n"
        "  if (exp32 == 0u) {\n"
        "    if (frac == 0u) { return vec2<u32>(0u, sign); }\n"
        "    let lz = countLeadingZeros(frac) - 8u;\n"
        "    frac = (frac << lz) & 0x7FFFFFu;\n"
        "    let exp64 = (1023u - 126u) - lz;\n"
        "    return vec2<u32>(frac << 29u, sign | (exp64 << 20u) | (frac >> 3u));\n"
        "  }\n"
        "  if (exp32 == 0xFFu) { return vec2<u32>(frac << 29u, sign | 0x7FF00000u | (frac >> 3u)); }\n"
        "  let exp64 = exp32 + (1023u - 127u);\n"
        "  return vec2<u32>(frac << 29u, sign | (exp64 << 20u) | (frac >> 3u));\n"
        "}\n"
        "/* Exact IEEE-754 RNE binary64 -> binary32 including subnormals & 2^-149 / 2^-126 carry (Audit #6) */\n"
        "fn f64_to_f32(a: vec2<u32>) -> f32 {\n"
        "  let sign = a.y & 0x80000000u;\n"
        "  let exp64 = (a.y >> 20u) & 0x7FFu;\n"
        "  let frac_hi = a.y & 0xFFFFFu;\n"
        "  if (exp64 == 0u) { return bitcast<f32>(sign); }\n"
        "  if (exp64 == 0x7FFu) { return bitcast<f32>(sign | 0x7F800000u | select(0u, 0x400000u, (frac_hi | a.x) != 0u)); }\n"
        "  let e32 = i32(exp64) - (1023 - 127);\n"
        "  if (e32 >= 255) { return bitcast<f32>(sign | 0x7F800000u); }\n"
        "  let sig53 = vec2<u32>(a.x, 0x100000u | frac_hi);\n"
        "  if (e32 <= 0) {\n"
        "    let sh = u32(1 - e32);\n"
        "    if (sh > 25u) { return bitcast<f32>(sign); }\n"
        "    /* Align bit 52 -> bit (52 - sh); binary32 subnormal LSB sits at bit 29 */\n"
        "    let shifted = u64_shr_jam(sig53, sh);\n"
        "    let q = (shifted.y << 3u) | (shifted.x >> 29u);\n"
        "    let rem = shifted.x & 0x1FFFFFFFu;\n"
        "    let rup = (rem > 0x10000000u) || (rem == 0x10000000u && (q & 1u) != 0u);\n"
        "    return bitcast<f32>(sign | (q + select(0u, 1u, rup)));\n"
        "  }\n"
        "  let sig23 = ((frac_hi << 3u) | (a.x >> 29u)) & 0x7FFFFFu;\n"
        "  let rem29 = a.x & 0x1FFFFFFFu;\n"
        "  let rup = (rem29 > 0x10000000u) || (rem29 == 0x10000000u && (sig23 & 1u) != 0u);\n"
        "  let packed = (u32(e32) << 23u) | sig23;\n"
        "  return bitcast<f32>(sign | (packed + select(0u, 1u, rup)));\n"
        "}\n\n"
    );
}

/* ============================================================================
 * Target 1: WebGPU WGSL v2 — 2.5 KiB SRAM Cell-Reduced P2G + All 15 Audit Fixes
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_mpm_wgsl(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !out) return EWGSL_ERR_INVALID_ARG;
    const int use_sf64 = (spec->precision == EMPM_PREC_SF64);
    const int do_sort = spec->enable_cell_sort ? 1 : 0;

    mbuf_cat(out,
        "// ============================================================================\n"
        "// ULG 2.0 Eshkol Law-Kernel MLS-MPM v2 (WGSL — 2.5 KiB SRAM Cell-Reduced P2G)\n"
        "// Zero CAS spin loops, Active-Cell Indirect Dispatch, <= 7/8 storage bindings,\n"
        "// Scale-Invariant Exact 3x3 Jacobi SVD, CFL-Consistent J2, Bitwise Deterministic.\n"
        "// ============================================================================\n\n"
    );

    if (use_sf64) emit_wgsl_sf64_prelude(out);

    mbuf_cat(out,
        "struct MpmParams {\n"
        "  grid_dims: vec4<u32>,\n"
        "  counts: vec4<u32>,\n"
        "  origin_dt: vec4<f32>,\n"
        "  spacing_g: vec4<f32>,\n"
        "  scale_fric: vec4<f32>,\n"
        "  fsi0: vec4<f32>,\n"
        "  fsi1: vec4<f32>,\n"
        "  heat0: vec4<f32>,\n"
        "  heat1: vec4<f32>,\n"
        "  spawn_cfg: vec4<u32>,\n"
        "  obs0: vec4<f32>,\n"
        "  melt_cfg: vec4<u32>,\n"
        "  interact0: vec4<f32>,\n"
        "  interact1: vec4<f32>,\n"
        "};\n\n"
        "struct UnifiedMatRow {\n"
        "  mech: vec4<f32>, thermo: vec4<f32>, phase: vec4<f32>, em: vec4<f32>,\n"
        "  nuc: vec4<f32>, nuc2: vec4<f32>, pbr0: vec4<f32>, pbr1: vec4<f32>,\n"
        "};\n\n"
        "struct UnifiedMpmMeta {\n"
        "  mat_id: u32, body_id: u32, flags: u32, source_elem_idx: u32,\n"
        "};\n\n"
        "struct UnifiedMpmParticleAoS {\n"
        "  pos_m: vec4<f32>, vel_v0: vec4<f32>, f0_j: vec4<f32>, f1_ep: vec4<f32>,\n"
        "  f2_r: vec4<f32>, c0_mf: vec4<f32>, c1_dm: vec4<f32>, c2_t: vec4<f32>,\n"
        "};\n\n"
    );

    mbuf_cat(out, "fn eshkol_iso_pressure(J: f32, k_vol: f32) -> f32 {\n  return ");
    EshkolWgslStatus st = eshkol_wgsl_emit_expr(spec->iso_pressure_expr, "law_params", out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out, ";\n}\n\n");

    /* Exact scale-invariant 3x3 Jacobi SVD + rank-1 completion + Gram-Schmidt (Audit #5) */
    mbuf_cat(out,
        "fn bspline_w(f: f32) -> vec3<f32> {\n"
        "  let a = 1.5 - f; let b = f - 1.0; let c = f - 0.5;\n"
        "  return vec3<f32>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);\n"
        "}\n\n"
        "fn mat3_det(m: mat3x3<f32>) -> f32 { return dot(m[0], cross(m[1], m[2])); }\n\n"
        "fn svd3x3_polar_rot(F: mat3x3<f32>) -> mat3x3<f32> {\n"
        "  let eye = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));\n"
        "  var s00 = dot(F[0], F[0]); var s11 = dot(F[1], F[1]); var s22 = dot(F[2], F[2]);\n"
        "  var s01 = dot(F[0], F[1]); var s02 = dot(F[0], F[2]); var s12 = dot(F[1], F[2]);\n"
        "  let tr_s = s00 + s11 + s22;\n"
        "  if (!(tr_s > 1.0e-12)) { return eye; }\n"
        "  var v0 = vec3<f32>(1.0, 0.0, 0.0); var v1 = vec3<f32>(0.0, 1.0, 0.0); var v2 = vec3<f32>(0.0, 0.0, 1.0);\n"
        "  for (var sw = 0u; sw < 6u; sw = sw + 1u) {\n"
        "    if (abs(s01) > 1.0e-7 * (s00 + s11)) {\n"
        "      let tau = (s11 - s00) / (2.0 * s01);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns00 = c*c*s00 - 2.0*s*c*s01 + s*s*s11; let ns11 = s*s*s00 + 2.0*s*c*s01 + c*c*s11;\n"
        "      let ns02 = c*s02 - s*s12; let ns12 = s*s02 + c*s12;\n"
        "      s00 = ns00; s11 = ns11; s01 = 0.0; s02 = ns02; s12 = ns12;\n"
        "      let nv0 = c*v0 - s*v1; let nv1 = s*v0 + c*v1; v0 = nv0; v1 = nv1;\n"
        "    }\n"
        "    if (abs(s02) > 1.0e-7 * (s00 + s22)) {\n"
        "      let tau = (s22 - s00) / (2.0 * s02);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns00 = c*c*s00 - 2.0*s*c*s02 + s*s*s22; let ns22 = s*s*s00 + 2.0*s*c*s02 + c*c*s22;\n"
        "      let ns01 = c*s01 - s*s12; let ns12 = s*s01 + c*s12;\n"
        "      s00 = ns00; s22 = ns22; s02 = 0.0; s01 = ns01; s12 = ns12;\n"
        "      let nv0 = c*v0 - s*v2; let nv2 = s*v0 + c*v2; v0 = nv0; v2 = nv2;\n"
        "    }\n"
        "    if (abs(s12) > 1.0e-7 * (s11 + s22)) {\n"
        "      let tau = (s22 - s11) / (2.0 * s12);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns11 = c*c*s11 - 2.0*s*c*s12 + s*s*s22; let ns22 = s*s*s11 + 2.0*s*c*s12 + c*c*s22;\n"
        "      let ns01 = c*s01 - s*s02; let ns02 = s*s01 + c*s02;\n"
        "      s11 = ns11; s22 = ns22; s12 = 0.0; s01 = ns01; s02 = ns02;\n"
        "      let nv1 = c*v1 - s*v2; let nv2 = s*v1 + c*v2; v1 = nv1; v2 = nv2;\n"
        "    }\n"
        "  }\n"
        "  var V = mat3x3<f32>(v0, v1, v2);\n"
        "  if (mat3_det(V) < 0.0) { V[2] = -V[2]; }\n"
        "  let b0 = F * V[0]; let b1 = F * V[1]; let b2 = F * V[2];\n"
        "  let n0 = length(b0); let n1 = length(b1); let n2 = length(b2);\n"
        "  let n_ref = max(1.0e-6, 1.0e-5 * sqrt(tr_s));\n"
        "  let g0 = n0 > n_ref; let g1 = n1 > n_ref; let g2 = n2 > n_ref;\n"
        "  var u0 = vec3<f32>(1.0, 0.0, 0.0); var u1 = vec3<f32>(0.0, 1.0, 0.0); var u2 = vec3<f32>(0.0, 0.0, 1.0);\n"
        "  if (g0 && g1 && g2) {\n"
        "    u0 = b0 / n0;\n"
        "    let o1 = b1 - dot(b1, u0) * u0; u1 = o1 / max(1.0e-8, length(o1));\n"
        "    let o2 = b2 - dot(b2, u0) * u0 - dot(b2, u1) * u1; u2 = o2 / max(1.0e-8, length(o2));\n"
        "  } else if (g0 && g1) {\n"
        "    u0 = b0 / n0; let o1 = b1 - dot(b1, u0) * u0; u1 = o1 / max(1.0e-8, length(o1)); u2 = cross(u0, u1);\n"
        "  } else if (g0 && g2) {\n"
        "    u0 = b0 / n0; let o2 = b2 - dot(b2, u0) * u0; u2 = o2 / max(1.0e-8, length(o2)); u1 = cross(u2, u0);\n"
        "  } else if (g1 && g2) {\n"
        "    u1 = b1 / n1; let o2 = b2 - dot(b2, u1) * u1; u2 = o2 / max(1.0e-8, length(o2)); u0 = cross(u1, u2);\n"
        "  } else if (g0) {\n"
        "    u0 = b0 / n0; let ref_v = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u0.x) < 0.9);\n"
        "    u1 = normalize(cross(u0, ref_v)); u2 = cross(u0, u1);\n"
        "  } else if (g1) {\n"
        "    u1 = b1 / n1; let ref_v = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(u1.x) < 0.9);\n"
        "    u2 = normalize(cross(u1, ref_v)); u0 = cross(u1, u2);\n"
        "  } else if (g2) {\n"
        "    u2 = b2 / n2; let ref_v = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u2.x) < 0.9);\n"
        "    u0 = normalize(cross(u2, ref_v)); u1 = cross(u2, u0);\n"
        "  } else { return eye; }\n"
        "  var U = mat3x3<f32>(u0, u1, u2);\n"
        "  if (mat3_det(U) < 0.0) {\n"
        "    if (n0 <= n1 && n0 <= n2) { U[0] = -U[0]; }\n"
        "    else if (n1 <= n0 && n1 <= n2) { U[1] = -U[1]; }\n"
        "    else { U[2] = -U[2]; }\n"
        "  }\n"
        "  return U * transpose(V);\n"
        "}\n\n"
    );

    /* Module 0: AoS <-> Flat SoA Arena (9*cap vec4<f32>) */
    mbuf_cat(out,
        "// === MODULE: aos_soa_bridge ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> aos_in: array<UnifiedMpmParticleAoS>;\n"
        "@group(0) @binding(2) var<storage, read_write> p_soa: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_import_aos(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x; let cap = mp.counts.x;\n"
        "  if (pi >= cap) { return; }\n"
        "  let p = aos_in[pi];\n"
        "  p_soa[pi] = p.pos_m;\n"
        "  p_soa[cap + pi] = p.vel_v0;\n"
        "  p_soa[2u * cap + pi] = vec4<f32>(p.c0_mf.w, p.c1_dm.w, p.f1_ep.w, p.c2_t.w);\n"
        "  p_soa[3u * cap + pi] = p.f0_j;\n"
        "  p_soa[4u * cap + pi] = vec4<f32>(p.f1_ep.xyz, p.f2_r.w);\n"
        "  p_soa[5u * cap + pi] = vec4<f32>(p.f2_r.xyz, 0.0);\n"
        "  p_soa[6u * cap + pi] = vec4<f32>(p.c0_mf.xyz, 0.0);\n"
        "  p_soa[7u * cap + pi] = vec4<f32>(p.c1_dm.xyz, 0.0);\n"
        "  p_soa[8u * cap + pi] = vec4<f32>(p.c2_t.xyz, 0.0);\n"
        "}\n\n"
        "// === MODULE: soa_to_aos ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> aos_out: array<UnifiedMpmParticleAoS>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_export_aos(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x; let cap = mp.counts.x;\n"
        "  if (pi >= cap) { return; }\n"
        "  let pos_m = p_soa[pi]; let vel_v0 = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "  let f0_j = p_soa[3u * cap + pi]; let f1_r = p_soa[4u * cap + pi]; let f2_p = p_soa[5u * cap + pi];\n"
        "  let c0 = p_soa[6u * cap + pi]; let c1 = p_soa[7u * cap + pi]; let c2 = p_soa[8u * cap + pi];\n"
        "  aos_out[pi] = UnifiedMpmParticleAoS(\n"
        "    pos_m, vel_v0, f0_j,\n"
        "    vec4<f32>(f1_r.xyz, sth.z), vec4<f32>(f2_p.xyz, f1_r.w),\n"
        "    vec4<f32>(c0.xyz, sth.x), vec4<f32>(c1.xyz, sth.y), vec4<f32>(c2.xyz, sth.w)\n"
        "  );\n"
        "}\n\n"
    );

    /* Module 1: Bin clear + Active-cell counting & compaction (<= 5/8 storage buffers) */
    mbuf_cat(out,
        "// === MODULE: bin_count ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> cell_counts: array<atomic<u32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> sorted_pidx: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read_write> active_meta: array<atomic<u32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> active_cids: array<u32>;\n"
        "@group(0) @binding(6) var<storage, read_write> cell_active_id: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_bin_clear(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i == 0u) {\n"
        "    atomicStore(&active_meta[0u], 0u);\n"
        "    atomicStore(&active_meta[1u], 1u);\n"
        "    atomicStore(&active_meta[2u], 1u);\n"
        "  }\n"
        "  if (i < mp.grid_dims.w) {\n"
        "    atomicStore(&cell_counts[i], 0u);\n"
        "    cell_active_id[i] = 0xffffffffu;\n"
        "  }\n"
        "  if (i < mp.counts.x) { sorted_pidx[i] = 0xffffffffu; }\n"
        "}\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_bin_count(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x;\n"
        "  if (pi >= mp.counts.x) { return; }\n"
        "  let pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0) { return; }\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let gx = clamp((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1, f32(nx) - 2.1);\n"
        "  let gy = clamp((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1, f32(ny) - 2.1);\n"
        "  let gz = clamp((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1, f32(nz) - 2.1);\n"
        "  let bx = u32(clamp(i32(floor(gx - 0.5)), 0, i32(nx) - 3));\n"
        "  let by = u32(clamp(i32(floor(gy - 0.5)), 0, i32(ny) - 3));\n"
        "  let bz = u32(clamp(i32(floor(gz - 0.5)), 0, i32(nz) - 3));\n"
        "  let cid = (bz * ny + by) * nx + bx;\n"
        "  let prev = atomicAdd(&cell_counts[cid], 1u);\n"
        "  if (prev == 0u) {\n"
        "    let aid = atomicAdd(&active_meta[0u], 1u);\n"
        "    if (aid < arrayLength(&active_cids)) {\n"
        "      active_cids[aid] = cid;\n"
        "      cell_active_id[cid] = aid;\n"
        "    }\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 2: Bank-Conflict-Free 2-Level Blelloch Prefix Scan (no OOB select! Audit #9c & #15) */
    mbuf_cat(out,
        "// === MODULE: prefix_scan ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> cell_counts: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> cell_offsets: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read_write> block_sums: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read_write> cell_cursors: array<u32>;\n"
        "@group(0) @binding(5) var<storage, read_write> cell_span: array<vec2<u32>>;\n\n"
        "var<workgroup> scan_sh: array<u32, 528>;\n"
        "fn pad_idx(i: u32) -> u32 { return i + (i >> 5u); }\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_scan_blocks(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let base = wgid.x * 512u; let n = mp.grid_dims.w;\n"
        "  let i0 = base + tid; let i1 = base + tid + 256u;\n"
        "  var v0 = 0u; if (i0 < n) { v0 = cell_counts[i0]; }\n"
        "  var v1 = 0u; if (i1 < n) { v1 = cell_counts[i1]; }\n"
        "  scan_sh[pad_idx(tid)] = v0; scan_sh[pad_idx(tid + 256u)] = v1;\n"
        "  var off = 1u;\n"
        "  for (var d = 256u; d > 0u; d = d >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < d) {\n"
        "      let ai = pad_idx(off * (2u * tid + 1u) - 1u); let bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] = scan_sh[bi] + scan_sh[ai];\n"
        "    }\n"
        "    off = off << 1u;\n"
        "  }\n"
        "  if (tid == 0u) { block_sums[wgid.x] = scan_sh[pad_idx(511u)]; scan_sh[pad_idx(511u)] = 0u; }\n"
        "  for (var d = 1u; d < 512u; d = d << 1u) {\n"
        "    off = off >> 1u; workgroupBarrier();\n"
        "    if (tid < d) {\n"
        "      let ai = pad_idx(off * (2u * tid + 1u) - 1u); let bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      let t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] = scan_sh[bi] + t;\n"
        "    }\n"
        "  }\n"
        "  workgroupBarrier();\n"
        "  if (i0 < n) { cell_offsets[i0] = scan_sh[pad_idx(tid)]; }\n"
        "  if (i1 < n) { cell_offsets[i1] = scan_sh[pad_idx(tid + 256u)]; }\n"
        "}\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let nb = (mp.grid_dims.w + 511u) / 512u;\n"
        "  var v0 = 0u; if (tid < nb) { v0 = block_sums[tid]; }\n"
        "  var v1 = 0u; if ((tid + 256u) < nb) { v1 = block_sums[tid + 256u]; }\n"
        "  scan_sh[pad_idx(tid)] = v0; scan_sh[pad_idx(tid + 256u)] = v1;\n"
        "  var off = 1u;\n"
        "  for (var d = 256u; d > 0u; d = d >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < d) {\n"
        "      let ai = pad_idx(off * (2u * tid + 1u) - 1u); let bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] = scan_sh[bi] + scan_sh[ai];\n"
        "    }\n"
        "    off = off << 1u;\n"
        "  }\n"
        "  if (tid == 0u) { scan_sh[pad_idx(511u)] = 0u; }\n"
        "  for (var d = 1u; d < 512u; d = d << 1u) {\n"
        "    off = off >> 1u; workgroupBarrier();\n"
        "    if (tid < d) {\n"
        "      let ai = pad_idx(off * (2u * tid + 1u) - 1u); let bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      let t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] = scan_sh[bi] + t;\n"
        "    }\n"
        "  }\n"
        "  workgroupBarrier();\n"
        "  if (tid < nb) { block_sums[tid] = scan_sh[pad_idx(tid)]; }\n"
        "  if ((tid + 256u) < nb) { block_sums[tid + 256u] = scan_sh[pad_idx(tid + 256u)]; }\n"
        "}\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_scan_add_offsets(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let base = wgid.x * 512u; let n = mp.grid_dims.w; let add = block_sums[wgid.x];\n"
        "  let i0 = base + tid; let i1 = base + tid + 256u;\n"
        "  if (i0 < n) { let v = cell_offsets[i0] + add; cell_offsets[i0] = v; cell_cursors[i0] = v; cell_span[i0] = vec2<u32>(v, cell_counts[i0]); }\n"
        "  if (i1 < n) { let v = cell_offsets[i1] + add; cell_offsets[i1] = v; cell_cursors[i1] = v; cell_span[i1] = vec2<u32>(v, cell_counts[i1]); }\n"
        "}\n\n"
    );

    /* Module 3: Scatter particle indices + active-only cell sort */
    mbuf_cat(out,
        "// === MODULE: bin_scatter ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> cell_cursors: array<atomic<u32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> sorted_pidx: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_bin_scatter_idx(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x;\n"
        "  if (pi >= mp.counts.x) { return; }\n"
        "  let pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0) { return; }\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let gx = clamp((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1, f32(nx) - 2.1);\n"
        "  let gy = clamp((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1, f32(ny) - 2.1);\n"
        "  let gz = clamp((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1, f32(nz) - 2.1);\n"
        "  let bx = u32(clamp(i32(floor(gx - 0.5)), 0, i32(nx) - 3));\n"
        "  let by = u32(clamp(i32(floor(gy - 0.5)), 0, i32(ny) - 3));\n"
        "  let bz = u32(clamp(i32(floor(gz - 0.5)), 0, i32(nz) - 3));\n"
        "  let cid = (bz * ny + by) * nx + bx;\n"
        "  let slot = atomicAdd(&cell_cursors[cid], 1u);\n"
        "  if (slot < mp.counts.x) { sorted_pidx[slot] = pi; }\n"
        "}\n\n"
        "// === MODULE: cell_sort ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> active_meta: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read> active_cids: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read> cell_span: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> sorted_pidx: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_cell_sort_idx(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let aid = gid.x;\n"
        "  if (aid >= active_meta[0u]) { return; }\n"
        "  let cid = active_cids[aid];\n"
        "  let sp = cell_span[cid];\n"
        "  let start = sp.x; let cnt = sp.y;\n"
        "  if (cnt <= 1u || start + cnt > mp.counts.x) { return; }\n"
    );
    if (do_sort) {
        mbuf_cat(out,
            "  var gap = 1u;\n"
            "  while (gap < cnt / 3u) { gap = gap * 3u + 1u; }\n"
            "  while (gap >= 1u) {\n"
            "    for (var i = gap; i < cnt; i = i + 1u) {\n"
            "      let key = sorted_pidx[start + i];\n"
            "      var j = i;\n"
            "      while (j >= gap && sorted_pidx[start + j - gap] > key) {\n"
            "        sorted_pidx[start + j] = sorted_pidx[start + j - gap];\n"
            "        j = j - gap;\n"
            "      }\n"
            "      sorted_pidx[start + j] = key;\n"
            "    }\n"
            "    gap = gap / 3u;\n"
            "  }\n"
        );
    } else {
        /* Preserve binding liveness for layout: 'auto' (Audit #10e) */
        mbuf_cat(out, "  sorted_pidx[start] = sorted_pidx[start];\n");
    }
    mbuf_cat(out, "}\n\n");

    /* Module 4: 2.5 KiB Workgroup-SRAM Cell-Reduced P2G (7/8 storage bindings, wg=32, INDIRECT!) */
    mbuf_cat(out,
        "// === MODULE: cell_reduce_p2g ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> materials: array<UnifiedMatRow>;\n"
        "@group(0) @binding(2) var<storage, read> mpm_meta: array<UnifiedMpmMeta>;\n"
        "@group(0) @binding(3) var<storage, read> active_cids: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read> cell_span: array<vec2<u32>>;\n"
        "@group(0) @binding(5) var<storage, read> sorted_pidx: array<u32>;\n"
        "@group(0) @binding(6) var<storage, read> p_soa: array<vec4<f32>>;\n"
    );
    if (use_sf64) {
        mbuf_cat(out, "@group(0) @binding(7) var<storage, read_write> cell_corners: array<vec4<u32>>;\n\n");
    } else {
        mbuf_cat(out, "@group(0) @binding(7) var<storage, read_write> cell_corners: array<vec4<f32>>;\n\n");
    }
    mbuf_cat(out,
        "var<workgroup> sh_cid_span: vec4<u32>;\n"
        "var<workgroup> sh_fpos_m: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_v_dt: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a0_mcp: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a1_pin: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a2_pad: array<vec4<f32>, 32>;\n\n"
        "@compute @workgroup_size(32)\n"
        "fn mpm_cell_reduce_p2g(\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>\n"
        ") {\n"
        "  let aid = wgid.x; let tid = lid.x;\n"
        "  if (tid == 0u) {\n"
        "    let cid0 = active_cids[aid];\n"
        "    let sp0 = cell_span[cid0];\n"
        "    sh_cid_span = vec4<u32>(cid0, sp0.x, sp0.y, 0u);\n"
        "  }\n"
        "  let info = workgroupUniformLoad(&sh_cid_span);\n"
        "  let cid = info.x; let start = info.y; let cnt = info.z;\n"
        "  if (cnt == 0u) { return; }\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let cap = mp.counts.x;\n"
        "  let bx = cid % nx; let by = (cid / nx) % ny; let bz = cid / (nx * ny);\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let dt = mp.origin_dt.w;\n"
        "  let n_mats = max(1u, arrayLength(&materials));\n"
        "  let a_off = i32(tid % 3u); let b_off = i32((tid / 3u) % 3u); let c_off = i32(tid / 9u);\n"
        "  let is_center = (tid == 13u);\n"
    );

    if (use_sf64) {
        mbuf_cat(out,
            "  var m_acc = vec2<u32>(0u, 0u);\n"
            "  var px_acc = vec2<u32>(0u, 0u);\n"
            "  var py_acc = vec2<u32>(0u, 0u);\n"
            "  var pz_acc = vec2<u32>(0u, 0u);\n"
        );
    } else {
        mbuf_cat(out,
            "  var m_acc = 0.0;\n"
            "  var p_acc = vec3<f32>(0.0);\n"
        );
    }

    mbuf_cat(out,
        "  var eth_acc = 0.0; var mcp_acc = 0.0; var pinned_any = 0.0;\n"
        "  for (var base = 0u; base < cnt; base = base + 32u) {\n"
        "    let chunk = min(32u, cnt - base);\n"
        "    if (tid < chunk) {\n"
        "      let si = start + base + tid;\n"
        "      var pi = cap;\n"
        "      if (si < cap) { pi = sorted_pidx[si]; }\n"
        "      if (pi < cap) {\n"
        "        let pos_m = p_soa[pi];\n"
        "        let mass = pos_m.w;\n"
        "        if (mass > 0.0) {\n"
        "          let vel_v0 = p_soa[cap + pi];\n"
        "          let sth = p_soa[2u * cap + pi];\n"
        "          let mt = mpm_meta[pi];\n"
        "          let mat = materials[min(mt.mat_id, n_mats - 1u)];\n"
        "          let rho0 = max(100.0, mat.mech.x);\n"
        "          let k_mat = max(1.0e8, mat.mech.y);\n"
        "          let g_mat = max(0.0, mat.mech.z);\n"
        "          let cp_mat = max(120.0, mat.thermo.z);\n"
        "          let k_th = max(0.1, mat.thermo.w);\n"
        "          let m_mat = k_mat + 1.3333333 * g_mat;\n"
        "          let cfl_r = dx_min / max(1.0e-5, dt);\n"
        "          let stiff_scale = min(1.0, (0.14 * rho0 * cfl_r * cfl_r) / max(1.0e5, m_mat));\n"
        "          let k_num = k_mat * stiff_scale; let g_num = g_mat * stiff_scale;\n"
        "          let melt_f = clamp(sth.x, 0.0, 1.0); let dmg = clamp(sth.y, 0.0, 1.0);\n"
        "          let vol0 = max(1.0e-7, vel_v0.w);\n"
        "          let F = mat3x3<f32>(p_soa[3u * cap + pi].xyz, p_soa[4u * cap + pi].xyz, p_soa[5u * cap + pi].xyz);\n"
        "          let C = mat3x3<f32>(p_soa[6u * cap + pi].xyz, p_soa[7u * cap + pi].xyz, p_soa[8u * cap + pi].xyz);\n"
        "          let det_f = mat3_det(F);\n"
        "          let J = select(0.35, clamp(det_f, 0.35, 3.0), det_f > 0.05);\n"
        "          let intact_tens = (1.0 - melt_f) * (1.0 - dmg) * (1.0 - dmg);\n"
        "          let k_vol = select(k_num * intact_tens, k_num * mix(1.0, 0.45, melt_f), J < 1.0);\n"
        "          let p_iso = eshkol_iso_pressure(J, k_vol);\n"
        "          let g_eff = g_num * intact_tens;\n"
        "          let B = F * transpose(F);\n"
        "          let j_m23 = pow(J, -2.0 / 3.0);\n"
        "          let iso_diag = (B[0].x + B[1].y + B[2].z) * j_m23 * (1.0 / 3.0);\n"
        "          let mu_visc = melt_f * min(k_num * dt * 0.25, 2.5e3);\n"
        "          let sym_c0 = vec3<f32>(2.0*C[0].x, C[0].y+C[1].x, C[0].z+C[2].x);\n"
        "          let sym_c1 = vec3<f32>(C[1].x+C[0].y, 2.0*C[1].y, C[1].z+C[2].y);\n"
        "          let sym_c2 = vec3<f32>(C[2].x+C[0].z, C[2].y+C[1].z, 2.0*C[2].z);\n"
        "          let tau0 = vec3<f32>(p_iso + g_eff*(B[0].x*j_m23 - iso_diag) + mu_visc*sym_c0.x, g_eff*(B[0].y*j_m23) + mu_visc*sym_c0.y, g_eff*(B[0].z*j_m23) + mu_visc*sym_c0.z);\n"
        "          let tau1 = vec3<f32>(g_eff*(B[1].x*j_m23) + mu_visc*sym_c1.x, p_iso + g_eff*(B[1].y*j_m23 - iso_diag) + mu_visc*sym_c1.y, g_eff*(B[1].z*j_m23) + mu_visc*sym_c1.z);\n"
        "          let tau2 = vec3<f32>(g_eff*(B[2].x*j_m23) + mu_visc*sym_c2.x, g_eff*(B[2].y*j_m23) + mu_visc*sym_c2.y, p_iso + g_eff*(B[2].z*j_m23 - iso_diag) + mu_visc*sym_c2.z);\n"
        "          let A0 = mass * C[0] + tau0 * (-(dt * vol0) * (4.0 / (dx * dx)));\n"
        "          let A1 = mass * C[1] + tau1 * (-(dt * vol0) * (4.0 / (dy * dy)));\n"
        "          let A2 = mass * C[2] + tau2 * (-(dt * vol0) * (4.0 / (dz * dz)));\n"
        "          let gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1, f32(nx) - 2.1);\n"
        "          let gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1, f32(ny) - 2.1);\n"
        "          let gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1, f32(nz) - 2.1);\n"
        "          let cond_frac = clamp((k_th / (rho0 * cp_mat)) * dt / (dx_min * dx_min) * 2.0, 0.0, 0.20);\n"
        "          let mcp_cond = mass * cp_mat * cond_frac;\n"
        "          let dt_temp = clamp(sth.w - 300.0, -299.0, 9500.0);\n"
        "          let pin_f = select(0.0, 1.0, ((mt.flags & 1u) != 0u) && (melt_f < 0.55));\n"
        "          sh_fpos_m[tid] = vec4<f32>(gx - f32(bx), gy - f32(by), gz - f32(bz), mass);\n"
        "          sh_v_dt[tid] = vec4<f32>(vel_v0.xyz, dt_temp);\n"
        "          sh_a0_mcp[tid] = vec4<f32>(A0, mcp_cond);\n"
        "          sh_a1_pin[tid] = vec4<f32>(A1, pin_f);\n"
        "          sh_a2_pad[tid] = vec4<f32>(A2, 0.0);\n"
        "        } else { sh_fpos_m[tid] = vec4<f32>(0.0); }\n"
        "      } else { sh_fpos_m[tid] = vec4<f32>(0.0); }\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    if (tid < 27u) {\n"
        "      for (var k = 0u; k < chunk; k = k + 1u) {\n"
        "        let fm = sh_fpos_m[k]; let mass = fm.w;\n"
        "        if (mass <= 0.0) { continue; }\n"
        "        let wx = bspline_w(fm.x); let wy = bspline_w(fm.y); let wz = bspline_w(fm.z);\n"
        "        let w = wx[a_off] * wy[b_off] * wz[c_off];\n"
        "        if (w <= 0.0) { continue; }\n"
        "        let v_dt = sh_v_dt[k]; let a0_m = sh_a0_mcp[k]; let a1_p = sh_a1_pin[k]; let a2 = sh_a2_pad[k];\n"
        "        let dpos = vec3<f32>((f32(a_off) - fm.x) * dx, (f32(b_off) - fm.y) * dy, (f32(c_off) - fm.z) * dz);\n"
        "        let aff = mass * v_dt.xyz + a0_m.xyz * dpos.x + a1_p.xyz * dpos.y + a2.xyz * dpos.z;\n"
    );

    if (use_sf64) {
        mbuf_cat(out,
            "        let w64 = f32_to_f64(w);\n"
            "        m_acc = f64_add(m_acc, f64_mul(w64, f32_to_f64(mass)));\n"
            "        px_acc = f64_add(px_acc, f64_mul(w64, f32_to_f64(aff.x)));\n"
            "        py_acc = f64_add(py_acc, f64_mul(w64, f32_to_f64(aff.y)));\n"
            "        pz_acc = f64_add(pz_acc, f64_mul(w64, f32_to_f64(aff.z)));\n"
        );
    } else {
        mbuf_cat(out,
            "        m_acc = m_acc + w * mass;\n"
            "        p_acc = p_acc + w * aff;\n"
        );
    }

    mbuf_cat(out,
        "        if (a0_m.w > 0.0) { let wm = w * a0_m.w; eth_acc = eth_acc + wm * v_dt.w; mcp_acc = mcp_acc + wm; }\n"
        "        if (is_center && a1_p.w > 0.5) { pinned_any = 1.0; }\n"
        "      }\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    let out_i = (aid * 27u + tid) * 3u;\n"
            "    cell_corners[out_i] = vec4<u32>(px_acc.x, px_acc.y, py_acc.x, py_acc.y);\n"
            "    cell_corners[out_i + 1u] = vec4<u32>(pz_acc.x, pz_acc.y, m_acc.x, m_acc.y);\n"
            "    cell_corners[out_i + 2u] = vec4<u32>(bitcast<u32>(eth_acc), bitcast<u32>(mcp_acc), bitcast<u32>(pinned_any), 0u);\n"
            "  }\n"
            "}\n\n"
        );
    } else {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    let out_i = (aid * 27u + tid) * 2u;\n"
            "    cell_corners[out_i] = vec4<f32>(p_acc, m_acc);\n"
            "    cell_corners[out_i + 1u] = vec4<f32>(eth_acc, mcp_acc, pinned_any, 0.0);\n"
            "  }\n"
            "}\n\n"
        );
    }

    /* Module 5: Node Collect + Grid Update (ONLY 3/8 storage buffers, <= 27 reads/node!) */
    mbuf_cat(out,
        "// === MODULE: node_collect_update ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> cell_active_id: array<u32>;\n"
    );
    if (use_sf64) {
        mbuf_cat(out, "@group(0) @binding(2) var<storage, read> cell_corners: array<vec4<u32>>;\n");
    } else {
        mbuf_cat(out, "@group(0) @binding(2) var<storage, read> cell_corners: array<vec4<f32>>;\n");
    }
    mbuf_cat(out,
        "@group(0) @binding(3) var<storage, read_write> grid_out: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(4, 4, 4)\n"
        "fn mpm_node_collect_update(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= nx || iy >= ny || iz >= nz) { return; }\n"
        "  let n_idx = (iz * ny + iy) * nx + ix;\n"
        "  let n_total = mp.grid_dims.w;\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
    );

    if (use_sf64) {
        mbuf_cat(out,
            "  var m_acc = vec2<u32>(0u, 0u); var px_acc = vec2<u32>(0u, 0u);\n"
            "  var py_acc = vec2<u32>(0u, 0u); var pz_acc = vec2<u32>(0u, 0u);\n"
        );
    } else {
        mbuf_cat(out, "  var m_acc = 0.0; var p_acc = vec3<f32>(0.0);\n");
    }

    mbuf_cat(out,
        "  var eth_acc = 0.0; var mcp_acc = 0.0; var is_pinned = false;\n"
        "  let bx_min = max(0, i32(ix) - 2); let bx_max = min(i32(nx) - 3, i32(ix));\n"
        "  let by_min = max(0, i32(iy) - 2); let by_max = min(i32(ny) - 3, i32(iy));\n"
        "  let bz_min = max(0, i32(iz) - 2); let bz_max = min(i32(nz) - 3, i32(iz));\n"
        "  for (var bz = bz_min; bz <= bz_max; bz = bz + 1) {\n"
        "    let c_off = u32(i32(iz) - bz);\n"
        "    for (var by = by_min; by <= by_max; by = by + 1) {\n"
        "      let b_off = u32(i32(iy) - by);\n"
        "      for (var bx = bx_min; bx <= bx_max; bx = bx + 1) {\n"
        "        let cid = (u32(bz) * ny + u32(by)) * nx + u32(bx);\n"
        "        let aid = cell_active_id[cid];\n"
        "        if (aid == 0xffffffffu) { continue; }\n"
        "        let a_off = u32(i32(ix) - bx);\n"
        "        let corner = (c_off * 3u + b_off) * 3u + a_off;\n"
    );

    if (use_sf64) {
        mbuf_cat(out,
            "        let ci = (aid * 27u + corner) * 3u;\n"
            "        let c0 = cell_corners[ci];\n"
            "        let c1 = cell_corners[ci + 1u];\n"
            "        let c2 = cell_corners[ci + 2u];\n"
            "        px_acc = f64_add(px_acc, c0.xy);\n"
            "        py_acc = f64_add(py_acc, c0.zw);\n"
            "        pz_acc = f64_add(pz_acc, c1.xy);\n"
            "        m_acc = f64_add(m_acc, c1.zw);\n"
            "        eth_acc = eth_acc + bitcast<f32>(c2.x); mcp_acc = mcp_acc + bitcast<f32>(c2.y);\n"
            "        if (bitcast<f32>(c2.z) > 0.5) { is_pinned = true; }\n"
        );
    } else {
        mbuf_cat(out,
            "        let ci = (aid * 27u + corner) * 2u;\n"
            "        let pm = cell_corners[ci];\n"
            "        let th = cell_corners[ci + 1u];\n"
            "        m_acc = m_acc + pm.w;\n"
            "        p_acc = p_acc + pm.xyz;\n"
            "        eth_acc = eth_acc + th.x; mcp_acc = mcp_acc + th.y;\n"
            "        if (th.z > 0.5) { is_pinned = true; }\n"
        );
    }

    mbuf_cat(out,
        "      }\n"
        "    }\n"
        "  }\n"
    );

    if (use_sf64) {
        mbuf_cat(out,
            "  let m = f64_to_f32(m_acc);\n"
            "  if (!(m > 1.0e-12)) {\n"
            "    grid_out[n_idx] = vec4<f32>(0.0);\n"
            "    grid_out[n_total + n_idx] = vec4<f32>(mp.fsi1.w, 0.0, 0.0, 0.0);\n"
            "    return;\n"
            "  }\n"
            "  var v = vec3<f32>(f64_to_f32(f64_div(px_acc, m_acc)), f64_to_f32(f64_div(py_acc, m_acc)), f64_to_f32(f64_div(pz_acc, m_acc)));\n"
        );
    } else {
        mbuf_cat(out,
            "  let m = m_acc;\n"
            "  if (!(m > 1.0e-12)) {\n"
            "    grid_out[n_idx] = vec4<f32>(0.0);\n"
            "    grid_out[n_total + n_idx] = vec4<f32>(mp.fsi1.w, 0.0, 0.0, 0.0);\n"
            "    return;\n"
            "  }\n"
            "  var v = p_acc / m;\n"
        );
    }

    mbuf_cat(out,
        "  if (!(abs(v.x) < 1.0e6 && abs(v.y) < 1.0e6 && abs(v.z) < 1.0e6)) { v = vec3<f32>(0.0); }\n"
        "  var t_node = mp.fsi1.w; var has_t = 0.0;\n"
        "  if (mcp_acc > 1.0e-30) { t_node = clamp(300.0 + (eth_acc / mcp_acc), 1.9, 10000.0); has_t = 1.0; }\n"
        "  if (is_pinned) {\n"
        "    grid_out[n_idx] = vec4<f32>(0.0, 0.0, 0.0, m);\n"
        "    grid_out[n_total + n_idx] = vec4<f32>(t_node, has_t, 1.0, 0.0);\n"
        "    return;\n"
        "  }\n"
        "  let dt = mp.origin_dt.w;\n"
        "  v.y = v.y + mp.spacing_g.w * dt;\n"
        "  v = v * exp(-max(0.0, mp.scale_fric.w) * dt);\n"
        "  let y_world = mp.origin_dt.y + f32(iy) * dy;\n"
        "  let mu = max(0.0, mp.scale_fric.z);\n"
        "  if ((iy <= 1u || y_world <= mp.scale_fric.y) && v.y < 0.0) {\n"
        "    let dv_n = -v.y; v.y = 0.0;\n"
        "    let vt_len = length(vec2<f32>(v.x, v.z));\n"
        "    if (vt_len > 1.0e-5) { let sc = max(0.0, 1.0 - mu * dv_n / vt_len); v.x = v.x * sc; v.z = v.z * sc; }\n"
        "  }\n"
        "  if (iy >= ny - 2u && v.y > 0.0) { v.y = 0.0; }\n"
        "  if (ix <= 1u && v.x < 0.0) { v.x = 0.0; }\n"
        "  if (ix >= nx - 2u && v.x > 0.0) { v.x = 0.0; }\n"
        "  if (iz <= 1u && v.z < 0.0) { v.z = 0.0; }\n"
        "  if (iz >= nz - 2u && v.z > 0.0) { v.z = 0.0; }\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let v_cap = min(65.0, 0.45 * dx_min / max(1.0e-6, dt));\n"
        "  let spd = length(v);\n"
        "  if (spd > v_cap) { v = v * (v_cap / spd); }\n"
        "  grid_out[n_idx] = vec4<f32>(v, m);\n"
        "  grid_out[n_total + n_idx] = vec4<f32>(t_node, has_t, 0.0, 0.0);\n"
        "}\n\n"
    );

    /* Module 6: Cache-Coherent G2P + CFL-consistent J2 + Pinned & Det<=0.05 recovery (5/8 storage buffers, Audit #3, #7, #8) */
    mbuf_cat(out,
        "// === MODULE: g2p_svd ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> materials: array<UnifiedMatRow>;\n"
        "@group(0) @binding(2) var<storage, read> mpm_meta: array<UnifiedMpmMeta>;\n"
        "@group(0) @binding(3) var<storage, read> sorted_pidx: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read> grid_out: array<vec4<f32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> p_soa: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_g2p_svd(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let si = gid.x; let cap = mp.counts.x;\n"
        "  if (si >= cap) { return; }\n"
        "  let pi = sorted_pidx[si];\n"
        "  if (pi >= cap) { return; }\n"
        "  let pos_m = p_soa[pi]; let mass = pos_m.w;\n"
        "  if (mass <= 0.0) { return; }\n"
        "  let vel_v0 = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "  let mt = mpm_meta[pi];\n"
        "  let mat = materials[min(mt.mat_id, max(1u, arrayLength(&materials)) - 1u)];\n"
        "  let rho0 = max(100.0, mat.mech.x); let k_mat = max(1.0e8, mat.mech.y);\n"
        "  let g_mat = max(0.0, mat.mech.z); let sig_y0 = max(1.0e5, mat.mech.w);\n"
        "  let t_melt = max(250.0, mat.thermo.x); let cp_mat = max(120.0, mat.thermo.z);\n"
        "  let k_th = max(0.1, mat.thermo.w); let dh_fus = max(2.0e4, mat.phase.x);\n"
        "  let dt = mp.origin_dt.w;\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let n_total = mp.grid_dims.w;\n"
        "  let gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1, f32(nx) - 2.1);\n"
        "  let gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1, f32(ny) - 2.1);\n"
        "  let gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1, f32(nz) - 2.1);\n"
        "  let bx = i32(clamp(i32(floor(gx - 0.5)), 0, i32(nx) - 3));\n"
        "  let by = i32(clamp(i32(floor(gy - 0.5)), 0, i32(ny) - 3));\n"
        "  let bz = i32(clamp(i32(floor(gz - 0.5)), 0, i32(nz) - 3));\n"
        "  let fx = gx - f32(bx); let fy = gy - f32(by); let fz = gz - f32(bz);\n"
        "  let wx = bspline_w(fx); let wy = bspline_w(fy); let wz = bspline_w(fz);\n"
        "  let inv_d_scale = vec3<f32>(4.0 / (dx * dx), 4.0 / (dy * dy), 4.0 / (dz * dz));\n"
        "  var v_new = vec3<f32>(0.0);\n"
        "  var c0 = vec3<f32>(0.0); var c1 = vec3<f32>(0.0); var c2 = vec3<f32>(0.0);\n"
        "  var t_grid_sum = 0.0; var t_w_sum = 0.0;\n"
        "  for (var a = 0; a < 3; a = a + 1) {\n"
        "    let ix = u32(bx + a); let wa = wx[a];\n"
        "    for (var b_i = 0; b_i < 3; b_i = b_i + 1) {\n"
        "      let iy = u32(by + b_i); let wab = wa * wy[b_i];\n"
        "      for (var c = 0; c < 3; c = c + 1) {\n"
        "        let iz = u32(bz + c); let w = wab * wz[c];\n"
        "        if (w <= 0.0) { continue; }\n"
        "        let n_idx = (iz * ny + iy) * nx + ix;\n"
        "        let vn = grid_out[n_idx].xyz; let gth = grid_out[n_total + n_idx];\n"
        "        v_new = v_new + w * vn;\n"
        "        let dd = vec3<f32>((f32(a) - fx) * dx, (f32(b_i) - fy) * dy, (f32(c) - fz) * dz) * inv_d_scale * w;\n"
        "        c0 = c0 + vn * dd.x; c1 = c1 + vn * dd.y; c2 = c2 + vn * dd.z;\n"
        "        if (gth.y > 0.5) { t_grid_sum = t_grid_sum + w * gth.x; t_w_sum = t_w_sum + w; }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  var melt_f = clamp(sth.x, 0.0, 1.0); var dmg = clamp(sth.y, 0.0, 1.0);\n"
        "  var eq_pl = max(0.0, sth.z); var t_p = max(1.9, sth.w);\n"
        "  let h_sol = cp_mat * t_melt; let h_liq = h_sol + dh_fus;\n"
        "  var h_cur = cp_mat * t_p + melt_f * dh_fus;\n"
        "  if (t_w_sum > 1.0e-4) {\n"
        "    let cond_frac = clamp((k_th / (rho0 * cp_mat)) * dt / (dx_min * dx_min) * 2.0, 0.0, 0.20);\n"
        "    h_cur = max(cp_mat * 1.9, h_cur + cp_mat * ((t_grid_sum / t_w_sum) - t_p) * cond_frac);\n"
        "  }\n"
        "  if (h_cur <= h_sol) { melt_f = 0.0; t_p = h_cur / cp_mat; }\n"
        "  else if (h_cur >= h_liq) { melt_f = 1.0; t_p = t_melt + (h_cur - h_liq) / cp_mat; }\n"
        "  else { melt_f = clamp((h_cur - h_sol) / dh_fus, 0.0, 1.0); t_p = t_melt; }\n"
        "  let eye = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));\n"
        "  let is_pinned = ((mt.flags & 1u) != 0u) && (melt_f < 0.55);\n"
        "  if (is_pinned) {\n"
        "    /* Audit #7: zero velocity & C, reset F = I, skip advection/SVD */\n"
        "    p_soa[cap + pi] = vec4<f32>(0.0, 0.0, 0.0, vel_v0.w);\n"
        "    p_soa[2u * cap + pi] = vec4<f32>(melt_f, dmg, eq_pl, t_p);\n"
        "    p_soa[3u * cap + pi] = vec4<f32>(1.0, 0.0, 0.0, 1.0);\n"
        "    p_soa[4u * cap + pi] = vec4<f32>(0.0, 1.0, 0.0, p_soa[4u * cap + pi].w);\n"
        "    p_soa[5u * cap + pi] = vec4<f32>(0.0, 0.0, 1.0, 0.0);\n"
        "    p_soa[6u * cap + pi] = vec4<f32>(0.0); p_soa[7u * cap + pi] = vec4<f32>(0.0); p_soa[8u * cap + pi] = vec4<f32>(0.0);\n"
        "    return;\n"
        "  }\n"
        "  var pos_new = pos_m.xyz + v_new * dt;\n"
        "  let xmin = mp.origin_dt.x + 1.15 * dx; let xmax = mp.origin_dt.x + (f32(nx) - 2.15) * dx;\n"
        "  let ymin = max(mp.scale_fric.y, mp.origin_dt.y + 1.15 * dy); let ymax = mp.origin_dt.y + (f32(ny) - 2.15) * dy;\n"
        "  let zmin = mp.origin_dt.z + 1.15 * dz; let zmax = mp.origin_dt.z + (f32(nz) - 2.15) * dz;\n"
        "  /* Audit #8: zero outward velocity whenever particle hits clamp boundary */\n"
        "  if (pos_new.x < xmin) { pos_new.x = xmin; v_new.x = max(0.0, v_new.x); }\n"
        "  else if (pos_new.x > xmax) { pos_new.x = xmax; v_new.x = min(0.0, v_new.x); }\n"
        "  if (pos_new.y < ymin) { pos_new.y = ymin; v_new.y = max(0.0, v_new.y); }\n"
        "  else if (pos_new.y > ymax) { pos_new.y = ymax; v_new.y = min(0.0, v_new.y); }\n"
        "  if (pos_new.z < zmin) { pos_new.z = zmin; v_new.z = max(0.0, v_new.z); }\n"
        "  else if (pos_new.z > zmax) { pos_new.z = zmax; v_new.z = min(0.0, v_new.z); }\n"
        "  let F_old = mat3x3<f32>(p_soa[3u * cap + pi].xyz, p_soa[4u * cap + pi].xyz, p_soa[5u * cap + pi].xyz);\n"
        "  let I_dtC = mat3x3<f32>(eye[0] + dt * c0, eye[1] + dt * c1, eye[2] + dt * c2);\n"
        "  var F_new = I_dtC * F_old;\n"
        "  let det_trial = mat3_det(F_new);\n"
        "  let J_new = select(0.35, clamp(det_trial, 0.35, 3.0), det_trial > 0.05);\n"
        "  if (melt_f >= 0.65 || !(det_trial > 0.05)) {\n"
        "    let s_iso = pow(J_new, 1.0 / 3.0);\n"
        "    F_new = mat3x3<f32>(vec3<f32>(s_iso, 0.0, 0.0), vec3<f32>(0.0, s_iso, 0.0), vec3<f32>(0.0, 0.0, s_iso));\n"
        "  } else if (g_mat > 0.0) {\n"
        "    /* Audit #3: CFL-consistent g_num matching stress kernel */\n"
        "    let m_mat = k_mat + 1.3333333 * g_mat;\n"
        "    let cfl_r = dx_min / max(1.0e-5, dt);\n"
        "    let stiff_scale = min(1.0, (0.14 * rho0 * cfl_r * cfl_r) / max(1.0e5, m_mat));\n"
        "    let g_num = g_mat * stiff_scale;\n"
        "    let R = svd3x3_polar_rot(F_new);\n"
        "    let U_sym = transpose(R) * F_new;\n"
        "    let tr_e = (U_sym[0].x + U_sym[1].y + U_sym[2].z - 3.0) * (1.0 / 3.0);\n"
        "    let d0 = vec3<f32>(U_sym[0].x - 1.0 - tr_e, U_sym[0].y, U_sym[0].z);\n"
        "    let d1 = vec3<f32>(U_sym[1].x, U_sym[1].y - 1.0 - tr_e, U_sym[1].z);\n"
        "    let d2 = vec3<f32>(U_sym[2].x, U_sym[2].y, U_sym[2].z - 1.0 - tr_e);\n"
        "    let dev_norm = sqrt(max(0.0, dot(d0, d0) + dot(d1, d1) + dot(d2, d2)));\n"
        "    let eps_y = sig_y0 / max(1.0e5, 2.0 * max(1.0e5, g_num));\n"
        "    if (dev_norm > eps_y && dev_norm > 1.0e-6) {\n"
        "      let shrink = eps_y / dev_norm;\n"
        "      eq_pl = eq_pl + (dev_norm - eps_y);\n"
        "      let U_ret = mat3x3<f32>(\n"
        "        vec3<f32>(1.0 + tr_e + d0.x * shrink, d0.y * shrink, d0.z * shrink),\n"
        "        vec3<f32>(d1.x * shrink, 1.0 + tr_e + d1.y * shrink, d1.z * shrink),\n"
        "        vec3<f32>(d2.x * shrink, d2.y * shrink, 1.0 + tr_e + d2.z * shrink)\n"
        "      );\n"
        "      F_new = R * U_ret;\n"
        "    }\n"
        "  }\n"
        "  p_soa[pi] = vec4<f32>(pos_new, mass);\n"
        "  p_soa[cap + pi] = vec4<f32>(v_new, vel_v0.w);\n"
        "  p_soa[2u * cap + pi] = vec4<f32>(melt_f, dmg, eq_pl, t_p);\n"
        "  p_soa[3u * cap + pi] = vec4<f32>(F_new[0], J_new);\n"
        "  p_soa[4u * cap + pi] = vec4<f32>(F_new[1], p_soa[4u * cap + pi].w);\n"
        "  p_soa[5u * cap + pi] = vec4<f32>(F_new[2], 0.0);\n"
        "  p_soa[6u * cap + pi] = vec4<f32>(c0, 0.0);\n"
        "  p_soa[7u * cap + pi] = vec4<f32>(c1, 0.0);\n"
        "  p_soa[8u * cap + pi] = vec4<f32>(c2, 0.0);\n"
        "}\n\n"
    );

    /* Module 7: Full Telemetry Two-Pass Parallel Reduction (Audit #2) */
    mbuf_cat(out,
        "// === MODULE: reduce_pass1 ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;\n\n"
        "var<workgroup> red_a: array<vec4<f32>, 256>;\n"
        "var<workgroup> red_b: array<vec4<f32>, 256>;\n"
        "var<workgroup> red_c: array<vec4<f32>, 256>;\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_reduce_pass1(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let pi = wgid.x * 256u + tid; let cap = mp.counts.x;\n"
        "  var va = vec4<f32>(0.0); // active, mass, ke, max_t\n"
        "  var vb = vec4<f32>(0.0); // px, py, pz, melt_mass\n"
        "  var vc = vec4<f32>(0.0); // molten_cnt, frac_cnt, max_dmg, max_ep\n"
        "  if (pi < cap) {\n"
        "    let pm = p_soa[pi];\n"
        "    if (pm.w > 0.0) {\n"
        "      let vv = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "      let mf = clamp(sth.x, 0.0, 1.0); let dm = clamp(sth.y, 0.0, 1.0);\n"
        "      va = vec4<f32>(1.0, pm.w, 0.5 * pm.w * dot(vv.xyz, vv.xyz), sth.w);\n"
        "      vb = vec4<f32>(pm.w * vv.x, pm.w * vv.y, pm.w * vv.z, pm.w * mf);\n"
        "      vc = vec4<f32>(select(0.0, 1.0, mf >= 0.5), select(0.0, 1.0, dm >= 0.65), dm, sth.z);\n"
        "    }\n"
        "  }\n"
        "  red_a[tid] = va; red_b[tid] = vb; red_c[tid] = vc;\n"
        "  for (var s = 128u; s > 0u; s = s >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < s) {\n"
        "      let oa = red_a[tid + s]; let oc = red_c[tid + s];\n"
        "      red_a[tid] = vec4<f32>(red_a[tid].x + oa.x, red_a[tid].y + oa.y, red_a[tid].z + oa.z, max(red_a[tid].w, oa.w));\n"
        "      red_b[tid] = red_b[tid] + red_b[tid + s];\n"
        "      red_c[tid] = vec4<f32>(red_c[tid].x + oc.x, red_c[tid].y + oc.y, max(red_c[tid].z, oc.z), max(red_c[tid].w, oc.w));\n"
        "    }\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    partials[wgid.x * 3u] = red_a[0u]; partials[wgid.x * 3u + 1u] = red_b[0u]; partials[wgid.x * 3u + 2u] = red_c[0u];\n"
        "  }\n"
        "}\n\n"
        "// === MODULE: reduce_pass2 ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> metrics_out: array<vec4<f32>>;\n\n"
        "var<workgroup> r2_a: array<vec4<f32>, 256>;\n"
        "var<workgroup> r2_b: array<vec4<f32>, 256>;\n"
        "var<workgroup> r2_c: array<vec4<f32>, 256>;\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let n_wg = (mp.counts.x + 255u) / 256u;\n"
        "  var va = vec4<f32>(0.0); var vb = vec4<f32>(0.0); var vc = vec4<f32>(0.0);\n"
        "  for (var i = tid; i < n_wg; i = i + 256u) {\n"
        "    let pa = partials[i * 3u]; let pb = partials[i * 3u + 1u]; let pc = partials[i * 3u + 2u];\n"
        "    va = vec4<f32>(va.x + pa.x, va.y + pa.y, va.z + pa.z, max(va.w, pa.w));\n"
        "    vb = vb + pb;\n"
        "    vc = vec4<f32>(vc.x + pc.x, vc.y + pc.y, max(vc.z, pc.z), max(vc.w, pc.w));\n"
        "  }\n"
        "  r2_a[tid] = va; r2_b[tid] = vb; r2_c[tid] = vc;\n"
        "  for (var s = 128u; s > 0u; s = s >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < s) {\n"
        "      let oa = r2_a[tid + s]; let oc = r2_c[tid + s];\n"
        "      r2_a[tid] = vec4<f32>(r2_a[tid].x + oa.x, r2_a[tid].y + oa.y, r2_a[tid].z + oa.z, max(r2_a[tid].w, oa.w));\n"
        "      r2_b[tid] = r2_b[tid] + r2_b[tid + s];\n"
        "      r2_c[tid] = vec4<f32>(r2_c[tid].x + oc.x, r2_c[tid].y + oc.y, max(r2_c[tid].z, oc.z), max(r2_c[tid].w, oc.w));\n"
        "    }\n"
        "  }\n"
        "  if (tid == 0u) { metrics_out[0u] = r2_a[0u]; metrics_out[1u] = r2_b[0u]; metrics_out[2u] = r2_c[0u]; }\n"
        "}\n"
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

EshkolWgslStatus eshkol_emit_sf64_verify_wgsl(
    const EshkolSymNode* expr,
    const EshkolSymNode* deriv_expr,
    EshkolWgslBuf* out
) {
    if (!expr || !out) return EWGSL_ERR_INVALID_ARG;
    emit_wgsl_sf64_prelude(out);
    mbuf_cat(out,
        "struct Sf64Params { count: u32, pad0: u32, pad1: u32, pad2: u32 };\n"
        "@group(0) @binding(0) var<uniform> sp: Sf64Params;\n"
        "@group(0) @binding(1) var<storage, read> j_in: array<vec2<u32>>;\n"
        "@group(0) @binding(2) var<storage, read> k_in: array<vec2<u32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> p_out: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> dp_out: array<vec2<u32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn eval_sf64_law(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= sp.count) { return; }\n"
        "  let J = j_in[i]; let k_vol = k_in[i];\n"
        "  p_out[i] = "
    );
    EshkolWgslStatus st = emit_sf64_wgsl_expr(expr, out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out, ";\n  dp_out[i] = ");
    if (deriv_expr) {
        st = emit_sf64_wgsl_expr(deriv_expr, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "vec2<u32>(0u, 0u)");
    }
    mbuf_cat(out, ";\n}\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Target 2: Native Apple Metal MSL 3.0 v2 — f32 fast + 53-bit IEEE-754 sf64
 * ========================================================================== */

static void emit_metal_sf64_prelude(EshkolWgslBuf* out) {
    mbuf_cat(out,
        "// ---- Eshkol v1.4.0 Bit-Exact IEEE-754 Binary64 Softfloat (MSL 3.0 sf64) ----\n"
        "inline uint2 u64_add(uint2 a, uint2 b) { uint lo = a.x + b.x; return uint2(lo, a.y + b.y + (lo < a.x ? 1u : 0u)); }\n"
        "inline uint2 u64_sub(uint2 a, uint2 b) { return uint2(a.x - b.x, a.y - b.y - (a.x < b.x ? 1u : 0u)); }\n"
        "inline bool u64_lt(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }\n"
        "inline bool u64_zero(uint2 a) { return (a.x | a.y) == 0u; }\n"
        "inline uint2 u64_shl(uint2 a, uint n) {\n"
        "  if (n == 0u) return a; if (n >= 64u) return uint2(0u);\n"
        "  if (n >= 32u) return uint2(0u, a.x << (n - 32u));\n"
        "  return uint2(a.x << n, (a.y << n) | (a.x >> (32u - n)));\n"
        "}\n"
        "inline uint2 u64_shr(uint2 a, uint n) {\n"
        "  if (n == 0u) return a; if (n >= 64u) return uint2(0u);\n"
        "  if (n >= 32u) return uint2(a.y >> (n - 32u), 0u);\n"
        "  return uint2((a.x >> n) | (a.y << (32u - n)), a.y >> n);\n"
        "}\n"
        "inline uint2 u64_shr_jam(uint2 a, uint n) {\n"
        "  if (n == 0u) return a;\n"
        "  if (n >= 64u) return uint2(u64_zero(a) ? 0u : 1u, 0u);\n"
        "  uint2 r = u64_shr(a, n); uint2 bk = u64_shl(r, n);\n"
        "  return uint2(r.x | ((bk.x != a.x || bk.y != a.y) ? 1u : 0u), r.y);\n"
        "}\n"
        "inline uint u64_clz(uint2 a) { return (a.y != 0u) ? clz(a.y) : (32u + clz(a.x)); }\n"
        "inline uint2 mul32(uint a, uint b) {\n"
        "  uint a0 = a & 0xFFFFu, a1 = a >> 16u, b0 = b & 0xFFFFu, b1 = b >> 16u;\n"
        "  uint p00 = a0*b0, p01 = a0*b1, p10 = a1*b0, p11 = a1*b1;\n"
        "  uint mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);\n"
        "  return uint2((p00 & 0xFFFFu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));\n"
        "}\n"
        "struct U128 { uint2 hi; uint2 lo; };\n"
        "inline U128 mul64(uint2 a, uint2 b) {\n"
        "  uint2 p0 = mul32(a.x, b.x), p1 = mul32(a.x, b.y), p2 = mul32(a.y, b.x), p3 = mul32(a.y, b.y);\n"
        "  uint t1 = p0.y + p1.x, w1 = t1 + p2.x;\n"
        "  uint c1 = (t1 < p0.y ? 1u : 0u) + (w1 < t1 ? 1u : 0u);\n"
        "  uint t2 = p1.y + p2.y, t3 = t2 + p3.x, w2 = t3 + c1;\n"
        "  uint c2 = (t2 < p1.y ? 1u : 0u) + (t3 < t2 ? 1u : 0u) + (w2 < t3 ? 1u : 0u);\n"
        "  return U128{ uint2(w2, p3.y + c2), uint2(p0.x, w1) };\n"
        "}\n"
        "inline uint f64_exp(uint2 a) { return (a.y >> 20u) & 0x7FFu; }\n"
        "inline uint2 f64_frac(uint2 a) { return uint2(a.x, a.y & 0xFFFFFu); }\n"
        "inline bool f64_neg_bit(uint2 a) { return (a.y >> 31u) != 0u; }\n"
        "inline bool f64_is_nan(uint2 a) { return f64_exp(a) == 0x7FFu && !u64_zero(f64_frac(a)); }\n"
        "inline bool f64_is_zero(uint2 a) { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }\n"
        "inline uint2 f64_nan(uint2 a, uint2 b) { return f64_is_nan(a) ? uint2(a.x, a.y | 0x80000u) : uint2(b.x, b.y | 0x80000u); }\n"
        "inline uint2 f64_signed(bool neg, uint hi) { return uint2(0u, hi | (neg ? 0x80000000u : 0u)); }\n"
        "inline uint2 f64_qnan() { return uint2(0u, 0x7FF80000u); }\n"
        "inline uint2 f64_round_pack(bool neg, int e, uint2 sig) {\n"
        "  if (e < 0) { sig = u64_shr_jam(sig, uint(min(-e, 64))); e = 0; }\n"
        "  else if (e >= 0x7FD) { if (e > 0x7FD || !u64_lt(u64_add(sig, uint2(0x200u, 0u)), uint2(0u, 0x80000000u))) return f64_signed(neg, 0x7FF00000u); }\n"
        "  uint rb = sig.x & 0x3FFu; sig = u64_shr(u64_add(sig, uint2(0x200u, 0u)), 10u);\n"
        "  if (rb == 0x200u) sig.x &= 0xFFFFFFFEu;\n"
        "  if (u64_zero(sig)) e = 0;\n"
        "  return u64_add(uint2(0u, (neg ? 0x80000000u : 0u) | (uint(e) << 20u)), sig);\n"
        "}\n"
        "inline uint2 f64_add(uint2 a, uint2 b) {\n"
        "  bool na = f64_neg_bit(a), nb = f64_neg_bit(b); uint ea = f64_exp(a), eb = f64_exp(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) return f64_nan(a, b);\n"
        "  if (ea == 0x7FFu) return (eb == 0x7FFu && na != nb) ? f64_qnan() : a;\n"
        "  if (eb == 0x7FFu) return b;\n"
        "  bool za = f64_is_zero(a), zb = f64_is_zero(b);\n"
        "  if (za && zb) return f64_signed(na && nb, 0u); if (za) return b; if (zb) return a;\n"
        "  uint2 fa = f64_frac(a), fb = f64_frac(b); int xa = int(ea), xb = int(eb);\n"
        "  if (ea == 0u) xa = 1; else fa.y |= 0x100000u;\n"
        "  if (eb == 0u) xb = 1; else fb.y |= 0x100000u;\n"
        "  fa = u64_shl(fa, 10u); fb = u64_shl(fb, 10u); int ez = xa;\n"
        "  if (xa > xb) fb = u64_shr_jam(fb, uint(xa - xb)); else if (xb > xa) { fa = u64_shr_jam(fa, uint(xb - xa)); ez = xb; }\n"
        "  bool nz = na; uint2 fz;\n"
        "  if (na == nb) { fz = u64_add(fa, fb); if (fz.y >= 0x80000000u) { fz = u64_shr_jam(fz, 1u); ez += 1; } }\n"
        "  else {\n"
        "    if (u64_lt(fa, fb)) { nz = nb; fz = u64_sub(fb, fa); }\n"
        "    else if (u64_lt(fb, fa)) fz = u64_sub(fa, fb);\n"
        "    else return uint2(0u);\n"
        "    int sh = int(u64_clz(fz)) - 1; if (sh > 0) { fz = u64_shl(fz, uint(sh)); ez -= sh; }\n"
        "  }\n"
        "  return f64_round_pack(nz, ez - 1, fz);\n"
        "}\n"
        "struct Norm64 { uint2 sig; int e; };\n"
        "inline Norm64 f64_norm(uint2 a) {\n"
        "  uint ea = f64_exp(a); uint2 f = f64_frac(a);\n"
        "  if (ea == 0u) { uint s = u64_clz(f) - 11u; return Norm64{ u64_shl(f, s), 1 - int(s) }; }\n"
        "  f.y |= 0x100000u; return Norm64{ f, int(ea) };\n"
        "}\n"
        "inline uint2 f64_mul(uint2 a, uint2 b) {\n"
        "  bool nz = f64_neg_bit(a) != f64_neg_bit(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) return f64_nan(a, b);\n"
        "  if (f64_exp(a) == 0x7FFu) return f64_is_zero(b) ? f64_qnan() : f64_signed(nz, 0x7FF00000u);\n"
        "  if (f64_exp(b) == 0x7FFu) return f64_is_zero(a) ? f64_qnan() : f64_signed(nz, 0x7FF00000u);\n"
        "  if (f64_is_zero(a) || f64_is_zero(b)) return f64_signed(nz, 0u);\n"
        "  Norm64 ma = f64_norm(a), mb = f64_norm(b); int ez = ma.e + mb.e - 0x3FF;\n"
        "  U128 prod = mul64(u64_shl(ma.sig, 10u), u64_shl(mb.sig, 11u));\n"
        "  uint2 fz = prod.hi; if (!u64_zero(prod.lo)) fz.x |= 1u;\n"
        "  if (fz.y < 0x40000000u) { ez -= 1; fz = u64_shl(fz, 1u); }\n"
        "  return f64_round_pack(nz, ez, fz);\n"
        "}\n"
        "inline uint2 f64_div(uint2 a, uint2 b) {\n"
        "  bool nz = f64_neg_bit(a) != f64_neg_bit(b);\n"
        "  if (f64_is_nan(a) || f64_is_nan(b)) return f64_nan(a, b);\n"
        "  if (f64_exp(a) == 0x7FFu) return (f64_exp(b) == 0x7FFu) ? f64_qnan() : f64_signed(nz, 0x7FF00000u);\n"
        "  if (f64_exp(b) == 0x7FFu) return f64_signed(nz, 0u);\n"
        "  if (f64_is_zero(b)) return f64_is_zero(a) ? f64_qnan() : f64_signed(nz, 0x7FF00000u);\n"
        "  if (f64_is_zero(a)) return f64_signed(nz, 0u);\n"
        "  Norm64 ma = f64_norm(a), mb = f64_norm(b); int ez = ma.e - mb.e + 0x3FE;\n"
        "  uint2 rem = ma.sig; if (u64_lt(rem, mb.sig)) { ez -= 1; rem = u64_shl(rem, 1u); }\n"
        "  uint2 q(0u);\n"
        "  for (uint i = 0u; i < 63u; ++i) {\n"
        "    q = u64_shl(q, 1u);\n"
        "    if (!u64_lt(rem, mb.sig)) { rem = u64_sub(rem, mb.sig); q.x |= 1u; }\n"
        "    rem = u64_shl(rem, 1u);\n"
        "  }\n"
        "  if (!u64_zero(rem)) q.x |= 1u;\n"
        "  return f64_round_pack(nz, ez, q);\n"
        "}\n"
        "inline uint2 f32_to_f64(float x) {\n"
        "  uint u = as_type<uint>(x), sign = u & 0x80000000u, exp32 = (u >> 23u) & 0xFFu, frac = u & 0x7FFFFFu;\n"
        "  if (exp32 == 0u) {\n"
        "    if (frac == 0u) return uint2(0u, sign);\n"
        "    uint lz = clz(frac) - 8u; frac = (frac << lz) & 0x7FFFFFu;\n"
        "    return uint2(frac << 29u, sign | (((1023u - 126u) - lz) << 20u) | (frac >> 3u));\n"
        "  }\n"
        "  if (exp32 == 0xFFu) return uint2(frac << 29u, sign | 0x7FF00000u | (frac >> 3u));\n"
        "  return uint2(frac << 29u, sign | ((exp32 + (1023u - 127u)) << 20u) | (frac >> 3u));\n"
        "}\n"
        "inline float f64_to_f32(uint2 a) {\n"
        "  uint sign = a.y & 0x80000000u, exp64 = (a.y >> 20u) & 0x7FFu, frac_hi = a.y & 0xFFFFFu;\n"
        "  if (exp64 == 0u) return as_type<float>(sign);\n"
        "  if (exp64 == 0x7FFu) return as_type<float>(sign | 0x7F800000u | (((frac_hi | a.x) != 0u) ? 0x400000u : 0u));\n"
        "  int e32 = int(exp64) - (1023 - 127);\n"
        "  if (e32 >= 255) return as_type<float>(sign | 0x7F800000u);\n"
        "  uint2 sig53(a.x, 0x100000u | frac_hi);\n"
        "  if (e32 <= 0) {\n"
        "    uint sh = uint(1 - e32); if (sh > 25u) return as_type<float>(sign);\n"
        "    uint2 shifted = u64_shr_jam(sig53, sh);\n"
        "    uint q = (shifted.y << 3u) | (shifted.x >> 29u), rem = shifted.x & 0x1FFFFFFFu;\n"
        "    bool rup = (rem > 0x10000000u) || (rem == 0x10000000u && (q & 1u) != 0u);\n"
        "    return as_type<float>(sign | (q + (rup ? 1u : 0u)));\n"
        "  }\n"
        "  uint sig23 = ((frac_hi << 3u) | (a.x >> 29u)) & 0x7FFFFFu, rem29 = a.x & 0x1FFFFFFFu;\n"
        "  bool rup = (rem29 > 0x10000000u) || (rem29 == 0x10000000u && (sig23 & 1u) != 0u);\n"
        "  return as_type<float>(sign | (((uint(e32) << 23u) | sig23) + (rup ? 1u : 0u)));\n"
        "}\n\n"
    );
}

EshkolWgslStatus eshkol_emit_mpm_metal(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !out) return EWGSL_ERR_INVALID_ARG;
    const int use_sf64 = (spec->precision == EMPM_PREC_SF64);
    const int do_sort = spec->enable_cell_sort ? 1 : 0;

    mbuf_cat(out,
        "// ULG 2.0 Eshkol Law-Kernel MLS-MPM v2 (Apple Metal MSL 3.0 — 2.5 KiB SRAM Cell-Reduced P2G)\n"
        "#include <metal_stdlib>\n"
        "using namespace metal;\n\n"
    );
    if (use_sf64) emit_metal_sf64_prelude(out);
    mbuf_cat(out,
        "struct MpmParams {\n"
        "  uint4 grid_dims; uint4 counts;\n"
        "  float4 origin_dt; float4 spacing_g; float4 scale_fric;\n"
        "  float4 fsi0; float4 fsi1; float4 heat0; float4 heat1;\n"
        "  uint4 spawn_cfg; float4 obs0; uint4 melt_cfg;\n"
        "  float4 interact0; float4 interact1;\n"
        "};\n\n"
        "struct UnifiedMatRow {\n"
        "  float4 mech; float4 thermo; float4 phase; float4 em;\n"
        "  float4 nuc; float4 nuc2; float4 pbr0; float4 pbr1;\n"
        "};\n\n"
        "struct UnifiedMpmMeta {\n"
        "  uint mat_id; uint body_id; uint flags; uint source_elem_idx;\n"
        "};\n\n"
        "inline float eshkol_iso_pressure(float J, float k_vol) {\n  return "
    );
    EshkolWgslStatus st = emit_c_style_expr(spec->iso_pressure_expr, "", 1, out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out,
        ";\n}\n\n"
        "inline float3 bspline_w(float f) {\n"
        "  float a = 1.5f - f, b = f - 1.0f, c = f - 0.5f;\n"
        "  return float3(0.5f * a * a, 0.75f - b * b, 0.5f * c * c);\n"
        "}\n"
        "inline float mat3_det(float3x3 m) { return dot(m[0], cross(m[1], m[2])); }\n"
        "inline uint pad_idx(uint i) { return i + (i >> 5u); }\n\n"
        "inline float3x3 svd3x3_polar_rot(float3x3 F) {\n"
        "  float3x3 eye(float3(1,0,0), float3(0,1,0), float3(0,0,1));\n"
        "  float s00 = dot(F[0], F[0]), s11 = dot(F[1], F[1]), s22 = dot(F[2], F[2]);\n"
        "  float s01 = dot(F[0], F[1]), s02 = dot(F[0], F[2]), s12 = dot(F[1], F[2]);\n"
        "  float tr_s = s00 + s11 + s22;\n"
        "  if (!(tr_s > 1e-12f)) return eye;\n"
        "  float3 v0(1,0,0), v1(0,1,0), v2(0,0,1);\n"
        "  for (uint sw = 0; sw < 6; ++sw) {\n"
        "    if (fabs(s01) > 1e-7f * (s00 + s11)) {\n"
        "      float tau = (s11 - s00) / (2.0f * s01);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "      float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "      float ns00 = c*c*s00 - 2.0f*s*c*s01 + s*s*s11, ns11 = s*s*s00 + 2.0f*s*c*s01 + c*c*s11;\n"
        "      float ns02 = c*s02 - s*s12, ns12 = s*s02 + c*s12;\n"
        "      s00 = ns00; s11 = ns11; s01 = 0.0f; s02 = ns02; s12 = ns12;\n"
        "      float3 nv0 = c*v0 - s*v1, nv1 = s*v0 + c*v1; v0 = nv0; v1 = nv1;\n"
        "    }\n"
        "    if (fabs(s02) > 1e-7f * (s00 + s22)) {\n"
        "      float tau = (s22 - s00) / (2.0f * s02);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "      float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "      float ns00 = c*c*s00 - 2.0f*s*c*s02 + s*s*s22, ns22 = s*s*s00 + 2.0f*s*c*s02 + c*c*s22;\n"
        "      float ns01 = c*s01 - s*s12, ns12 = s*s01 + c*s12;\n"
        "      s00 = ns00; s22 = ns22; s02 = 0.0f; s01 = ns01; s12 = ns12;\n"
        "      float3 nv0 = c*v0 - s*v2, nv2 = s*v0 + c*v2; v0 = nv0; v2 = nv2;\n"
        "    }\n"
        "    if (fabs(s12) > 1e-7f * (s11 + s22)) {\n"
        "      float tau = (s22 - s11) / (2.0f * s12);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "      float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "      float ns11 = c*c*s11 - 2.0f*s*c*s12 + s*s*s22, ns22 = s*s*s11 + 2.0f*s*c*s12 + c*c*s22;\n"
        "      float ns01 = c*s01 - s*s02, ns02 = s*s01 + c*s02;\n"
        "      s11 = ns11; s22 = ns22; s12 = 0.0f; s01 = ns01; s02 = ns02;\n"
        "      float3 nv1 = c*v1 - s*v2, nv2 = s*v1 + c*v2; v1 = nv1; v2 = nv2;\n"
        "    }\n"
        "  }\n"
        "  float3x3 V(v0, v1, v2); if (mat3_det(V) < 0.0f) V[2] = -V[2];\n"
        "  float3 b0 = F * V[0], b1 = F * V[1], b2 = F * V[2];\n"
        "  float n0 = length(b0), n1 = length(b1), n2 = length(b2);\n"
        "  float n_ref = max(1e-6f, 1e-5f * sqrt(tr_s));\n"
        "  bool g0 = n0 > n_ref, g1 = n1 > n_ref, g2 = n2 > n_ref;\n"
        "  float3 u0(1,0,0), u1(0,1,0), u2(0,0,1);\n"
        "  if (g0 && g1 && g2) {\n"
        "    u0 = b0 / n0; float3 o1 = b1 - dot(b1, u0)*u0; u1 = o1 / max(1e-8f, length(o1));\n"
        "    float3 o2 = b2 - dot(b2, u0)*u0 - dot(b2, u1)*u1; u2 = o2 / max(1e-8f, length(o2));\n"
        "  } else if (g0 && g1) { u0 = b0/n0; float3 o1 = b1 - dot(b1,u0)*u0; u1 = o1/max(1e-8f,length(o1)); u2 = cross(u0,u1); }\n"
        "  else if (g0 && g2) { u0 = b0/n0; float3 o2 = b2 - dot(b2,u0)*u0; u2 = o2/max(1e-8f,length(o2)); u1 = cross(u2,u0); }\n"
        "  else if (g1 && g2) { u1 = b1/n1; float3 o2 = b2 - dot(b2,u1)*u1; u2 = o2/max(1e-8f,length(o2)); u0 = cross(u1,u2); }\n"
        "  else if (g0) { u0 = b0/n0; float3 r = (fabs(u0.x)<0.9f)?float3(1,0,0):float3(0,1,0); u1 = normalize(cross(u0,r)); u2 = cross(u0,u1); }\n"
        "  else if (g1) { u1 = b1/n1; float3 r = (fabs(u1.x)<0.9f)?float3(1,0,0):float3(0,0,1); u2 = normalize(cross(u1,r)); u0 = cross(u1,u2); }\n"
        "  else if (g2) { u2 = b2/n2; float3 r = (fabs(u2.x)<0.9f)?float3(1,0,0):float3(0,1,0); u0 = normalize(cross(u2,r)); u1 = cross(u2,u0); }\n"
        "  else return eye;\n"
        "  float3x3 U(u0, u1, u2);\n"
        "  if (mat3_det(U) < 0.0f) {\n"
        "    if (n0 <= n1 && n0 <= n2) U[0] = -U[0]; else if (n1 <= n0 && n1 <= n2) U[1] = -U[1]; else U[2] = -U[2];\n"
        "  }\n"
        "  return U * transpose(V);\n"
        "}\n\n"
    );

    /* Kernels in Metal MSL 3.0 mirroring WGSL v2 identically */
    mbuf_cat(out,
        "kernel void mpm_bin_clear(\n"
        "  constant MpmParams& mp [[buffer(0)]],\n"
        "  device atomic_uint* cell_counts [[buffer(1)]],\n"
        "  device uint* sorted_pidx [[buffer(2)]],\n"
        "  device atomic_uint* active_meta [[buffer(3)]],\n"
        "  device uint* cell_active_id [[buffer(4)]],\n"
        "  uint i [[thread_position_in_grid]]) {\n"
        "  if (i == 0u) {\n"
        "    atomic_store_explicit(&active_meta[0], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&active_meta[1], 1u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&active_meta[2], 1u, memory_order_relaxed);\n"
        "  }\n"
        "  if (i < mp.grid_dims.w) { atomic_store_explicit(&cell_counts[i], 0u, memory_order_relaxed); cell_active_id[i] = 0xffffffffu; }\n"
        "  if (i < mp.counts.x) sorted_pidx[i] = 0xffffffffu;\n"
        "}\n\n"
        "kernel void mpm_bin_count(\n"
        "  constant MpmParams& mp [[buffer(0)]],\n"
        "  device const float4* p_soa [[buffer(1)]],\n"
        "  device atomic_uint* cell_counts [[buffer(2)]],\n"
        "  device atomic_uint* active_meta [[buffer(3)]],\n"
        "  device uint* active_cids [[buffer(4)]],\n"
        "  device uint* cell_active_id [[buffer(5)]],\n"
        "  uint pi [[thread_position_in_grid]]) {\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  float4 pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0f) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  float gx = clamp((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = clamp((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = clamp((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1f, float(nz) - 2.1f);\n"
        "  uint bx = uint(clamp(int(floor(gx - 0.5f)), 0, int(nx) - 3));\n"
        "  uint by = uint(clamp(int(floor(gy - 0.5f)), 0, int(ny) - 3));\n"
        "  uint bz = uint(clamp(int(floor(gz - 0.5f)), 0, int(nz) - 3));\n"
        "  uint cid = (bz * ny + by) * nx + bx;\n"
        "  uint prev = atomic_fetch_add_explicit(&cell_counts[cid], 1u, memory_order_relaxed);\n"
        "  if (prev == 0u) {\n"
        "    uint aid = atomic_fetch_add_explicit(&active_meta[0], 1u, memory_order_relaxed);\n"
        "    if (aid < min(mp.grid_dims.w, mp.counts.x)) { active_cids[aid] = cid; cell_active_id[cid] = aid; }\n"
        "  }\n"
        "}\n\n"
        "kernel void mpm_scan_blocks(\n"
        "  constant MpmParams& mp [[buffer(0)]],\n"
        "  device const uint* cell_counts [[buffer(1)]],\n"
        "  device uint* cell_offsets [[buffer(2)]],\n"
        "  device uint* block_sums [[buffer(3)]],\n"
        "  uint wgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
        "  threadgroup uint sh[528];\n"
        "  uint base = wgid * 512u, n = mp.grid_dims.w, i0 = base + tid, i1 = base + tid + 256u;\n"
        "  sh[pad_idx(tid)] = (i0 < n) ? cell_counts[i0] : 0u;\n"
        "  sh[pad_idx(tid + 256u)] = (i1 < n) ? cell_counts[i1] : 0u;\n"
        "  uint off = 1u;\n"
        "  for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < d) { uint ai = pad_idx(off*(2u*tid+1u)-1u), bi = pad_idx(off*(2u*tid+2u)-1u); sh[bi] += sh[ai]; }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) { block_sums[wgid] = sh[pad_idx(511u)]; sh[pad_idx(511u)] = 0u; }\n"
        "  for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < d) { uint ai = pad_idx(off*(2u*tid+1u)-1u), bi = pad_idx(off*(2u*tid+2u)-1u); uint t = sh[ai]; sh[ai] = sh[bi]; sh[bi] += t; }\n"
        "  }\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  if (i0 < n) cell_offsets[i0] = sh[pad_idx(tid)];\n"
        "  if (i1 < n) cell_offsets[i1] = sh[pad_idx(tid + 256u)];\n"
        "}\n\n"
        "kernel void mpm_scan_block_sums(\n"
        "  constant MpmParams& mp [[buffer(0)]], device uint* block_sums [[buffer(1)]],\n"
        "  uint tid [[thread_position_in_threadgroup]]) {\n"
        "  threadgroup uint sh[528]; uint nb = (mp.grid_dims.w + 511u) / 512u;\n"
        "  sh[pad_idx(tid)] = (tid < nb) ? block_sums[tid] : 0u;\n"
        "  sh[pad_idx(tid + 256u)] = ((tid + 256u) < nb) ? block_sums[tid + 256u] : 0u;\n"
        "  uint off = 1u;\n"
        "  for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < d) { uint ai = pad_idx(off*(2u*tid+1u)-1u), bi = pad_idx(off*(2u*tid+2u)-1u); sh[bi] += sh[ai]; }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) sh[pad_idx(511u)] = 0u;\n"
        "  for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < d) { uint ai = pad_idx(off*(2u*tid+1u)-1u), bi = pad_idx(off*(2u*tid+2u)-1u); uint t = sh[ai]; sh[ai] = sh[bi]; sh[bi] += t; }\n"
        "  }\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  if (tid < nb) block_sums[tid] = sh[pad_idx(tid)];\n"
        "  if ((tid + 256u) < nb) block_sums[tid + 256u] = sh[pad_idx(tid + 256u)];\n"
        "}\n\n"
        "kernel void mpm_scan_add_offsets(\n"
        "  constant MpmParams& mp [[buffer(0)]], device const uint* cell_counts [[buffer(1)]],\n"
        "  device const uint* block_sums [[buffer(2)]], device uint* cell_offsets [[buffer(3)]],\n"
        "  device uint* cell_cursors [[buffer(4)]], device uint2* cell_span [[buffer(5)]],\n"
        "  uint wgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
        "  uint base = wgid * 512u, n = mp.grid_dims.w, add = block_sums[wgid];\n"
        "  uint i0 = base + tid, i1 = base + tid + 256u;\n"
        "  if (i0 < n) { uint v = cell_offsets[i0] + add; cell_offsets[i0] = v; cell_cursors[i0] = v; cell_span[i0] = uint2(v, cell_counts[i0]); }\n"
        "  if (i1 < n) { uint v = cell_offsets[i1] + add; cell_offsets[i1] = v; cell_cursors[i1] = v; cell_span[i1] = uint2(v, cell_counts[i1]); }\n"
        "}\n\n"
        "kernel void mpm_bin_scatter_idx(\n"
        "  constant MpmParams& mp [[buffer(0)]], device const float4* p_soa [[buffer(1)]],\n"
        "  device atomic_uint* cell_cursors [[buffer(2)]], device uint* sorted_pidx [[buffer(3)]],\n"
        "  uint pi [[thread_position_in_grid]]) {\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  float4 pm = p_soa[pi]; if (pm.w <= 0.0f) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  float gx = clamp((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = clamp((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = clamp((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1f, float(nz) - 2.1f);\n"
        "  uint bx = uint(clamp(int(floor(gx - 0.5f)), 0, int(nx) - 3));\n"
        "  uint by = uint(clamp(int(floor(gy - 0.5f)), 0, int(ny) - 3));\n"
        "  uint bz = uint(clamp(int(floor(gz - 0.5f)), 0, int(nz) - 3));\n"
        "  uint cid = (bz * ny + by) * nx + bx;\n"
        "  uint slot = atomic_fetch_add_explicit(&cell_cursors[cid], 1u, memory_order_relaxed);\n"
        "  if (slot < mp.counts.x) sorted_pidx[slot] = pi;\n"
        "}\n\n"
        "kernel void mpm_cell_sort_idx(\n"
        "  constant MpmParams& mp [[buffer(0)]], device const uint* active_meta [[buffer(1)]],\n"
        "  device const uint* active_cids [[buffer(2)]], device const uint2* cell_span [[buffer(3)]],\n"
        "  device uint* sorted_pidx [[buffer(4)]], uint aid [[thread_position_in_grid]]) {\n"
        "  if (aid >= active_meta[0]) return;\n"
        "  uint2 sp = cell_span[active_cids[aid]]; uint start = sp.x, cnt = sp.y;\n"
        "  if (cnt <= 1u || start + cnt > mp.counts.x) return;\n"
    );
    if (do_sort) {
        mbuf_cat(out,
            "  uint gap = 1u; while (gap < cnt / 3u) gap = gap * 3u + 1u;\n"
            "  while (gap >= 1u) {\n"
            "    for (uint i = gap; i < cnt; ++i) {\n"
            "      uint key = sorted_pidx[start + i]; uint j = i;\n"
            "      while (j >= gap && sorted_pidx[start + j - gap] > key) { sorted_pidx[start + j] = sorted_pidx[start + j - gap]; j -= gap; }\n"
            "      sorted_pidx[start + j] = key;\n"
            "    }\n"
            "    gap /= 3u;\n"
            "  }\n"
        );
    }
    mbuf_cat(out,
        "}\n\n"
        "kernel void mpm_cell_reduce_p2g(\n"
        "  constant MpmParams& mp [[buffer(0)]], device const UnifiedMatRow* materials [[buffer(1)]],\n"
        "  device const UnifiedMpmMeta* mpm_meta [[buffer(2)]], device const uint* active_cids [[buffer(3)]],\n"
        "  device const uint2* cell_span [[buffer(4)]], device const uint* sorted_pidx [[buffer(5)]],\n"
        "  device const float4* p_soa [[buffer(6)]], "
    );
    if (use_sf64) mbuf_cat(out, "device uint4* cell_corners [[buffer(7)]],\n");
    else mbuf_cat(out, "device float4* cell_corners [[buffer(7)]],\n");
    mbuf_cat(out,
        "  uint aid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
        "  threadgroup uint4 sh_info;\n"
        "  threadgroup float4 sh_fpos_m[32], sh_v_dt[32], sh_a0_mcp[32], sh_a1_pin[32], sh_a2_pad[32];\n"
        "  if (tid == 0u) { uint c0 = active_cids[aid]; uint2 s0 = cell_span[c0]; sh_info = uint4(c0, s0.x, s0.y, 0u); }\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  uint cid = sh_info.x, start = sh_info.y, cnt = sh_info.z;\n"
        "  if (cnt == 0u) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z, cap = mp.counts.x;\n"
        "  uint bx = cid % nx, by = (cid / nx) % ny, bz = cid / (nx * ny);\n"
        "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z, dx_min = min(dx, min(dy, dz));\n"
        "  float dt = mp.origin_dt.w;\n"
        "  uint n_mats = max(1u, mp.spawn_cfg.w);\n"
        "  int a_off = int(tid % 3u), b_off = int((tid / 3u) % 3u), c_off = int(tid / 9u);\n"
        "  bool is_center = (tid == 13u);\n"
    );
    if (use_sf64) {
        mbuf_cat(out, "  uint2 m_acc(0u), px_acc(0u), py_acc(0u), pz_acc(0u); float eth_acc = 0.0f, mcp_acc = 0.0f, pinned_any = 0.0f;\n");
    } else {
        mbuf_cat(out, "  float m_acc = 0.0f; float3 p_acc(0.0f); float eth_acc = 0.0f, mcp_acc = 0.0f, pinned_any = 0.0f;\n");
    }
    mbuf_cat(out,
        "  for (uint base = 0u; base < cnt; base += 32u) {\n"
        "    uint chunk = min(32u, cnt - base);\n"
        "    if (tid < chunk) {\n"
        "      uint si = start + base + tid;\n"
        "      uint pi = (si < cap) ? sorted_pidx[si] : cap;\n"
        "      if (pi < cap) {\n"
        "        float4 pos_m = p_soa[pi]; float mass = pos_m.w;\n"
        "        if (mass > 0.0f) {\n"
        "          float4 vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
        "          UnifiedMpmMeta mt = mpm_meta[pi];\n"
        "          UnifiedMatRow mat = materials[min(mt.mat_id, n_mats - 1u)];\n"
        "          float rho0 = max(100.0f, mat.mech.x), k_mat = max(1e8f, mat.mech.y), g_mat = max(0.0f, mat.mech.z);\n"
        "          float cp_mat = max(120.0f, mat.thermo.z), k_th = max(0.1f, mat.thermo.w);\n"
        "          float cfl_r = dx_min / max(1e-5f, dt);\n"
        "          float stiff_scale = min(1.0f, (0.14f * rho0 * cfl_r * cfl_r) / max(1e5f, k_mat + 1.3333333f * g_mat));\n"
        "          float k_num = k_mat * stiff_scale, g_num = g_mat * stiff_scale;\n"
        "          float melt_f = clamp(sth.x, 0.0f, 1.0f), dmg = clamp(sth.y, 0.0f, 1.0f), vol0 = max(1e-7f, vel_v0.w);\n"
        "          float3x3 F(p_soa[3u*cap+pi].xyz, p_soa[4u*cap+pi].xyz, p_soa[5u*cap+pi].xyz);\n"
        "          float3x3 C(p_soa[6u*cap+pi].xyz, p_soa[7u*cap+pi].xyz, p_soa[8u*cap+pi].xyz);\n"
        "          float det_f = mat3_det(F); float J = (det_f > 0.05f) ? clamp(det_f, 0.35f, 3.0f) : 0.35f;\n"
        "          float intact_tens = (1.0f - melt_f) * (1.0f - dmg) * (1.0f - dmg);\n"
        "          float k_vol = (J < 1.0f) ? (k_num * mix(1.0f, 0.45f, melt_f)) : (k_num * intact_tens);\n"
        "          float p_iso = eshkol_iso_pressure(J, k_vol);\n"
        "          float g_eff = g_num * intact_tens;\n"
        "          float3x3 B = F * transpose(F); float j_m23 = pow(J, -2.0f / 3.0f);\n"
        "          float iso_diag = (B[0].x + B[1].y + B[2].z) * j_m23 * (1.0f / 3.0f);\n"
        "          float mu_visc = melt_f * min(k_num * dt * 0.25f, 2.5e3f);\n"
        "          float3 sym_c0(2.0f*C[0].x, C[0].y+C[1].x, C[0].z+C[2].x);\n"
        "          float3 sym_c1(C[1].x+C[0].y, 2.0f*C[1].y, C[1].z+C[2].y);\n"
        "          float3 sym_c2(C[2].x+C[0].z, C[2].y+C[1].z, 2.0f*C[2].z);\n"
        "          float3 tau0(p_iso+g_eff*(B[0].x*j_m23-iso_diag)+mu_visc*sym_c0.x, g_eff*(B[0].y*j_m23)+mu_visc*sym_c0.y, g_eff*(B[0].z*j_m23)+mu_visc*sym_c0.z);\n"
        "          float3 tau1(g_eff*(B[1].x*j_m23)+mu_visc*sym_c1.x, p_iso+g_eff*(B[1].y*j_m23-iso_diag)+mu_visc*sym_c1.y, g_eff*(B[1].z*j_m23)+mu_visc*sym_c1.z);\n"
        "          float3 tau2(g_eff*(B[2].x*j_m23)+mu_visc*sym_c2.x, g_eff*(B[2].y*j_m23)+mu_visc*sym_c2.y, p_iso+g_eff*(B[2].z*j_m23-iso_diag)+mu_visc*sym_c2.z);\n"
        "          float3 A0 = mass * C[0] + tau0 * (-(dt * vol0) * (4.0f / (dx * dx)));\n"
        "          float3 A1 = mass * C[1] + tau1 * (-(dt * vol0) * (4.0f / (dy * dy)));\n"
        "          float3 A2 = mass * C[2] + tau2 * (-(dt * vol0) * (4.0f / (dz * dz)));\n"
        "          float gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1f, float(nx) - 2.1f);\n"
        "          float gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1f, float(ny) - 2.1f);\n"
        "          float gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1f, float(nz) - 2.1f);\n"
        "          float cond_frac = clamp((k_th / (rho0 * cp_mat)) * dt / (dx_min * dx_min) * 2.0f, 0.0f, 0.20f);\n"
        "          sh_fpos_m[tid] = float4(gx - float(bx), gy - float(by), gz - float(bz), mass);\n"
        "          sh_v_dt[tid] = float4(vel_v0.xyz, clamp(sth.w - 300.0f, -299.0f, 9500.0f));\n"
        "          sh_a0_mcp[tid] = float4(A0, mass * cp_mat * cond_frac);\n"
        "          sh_a1_pin[tid] = float4(A1, (((mt.flags & 1u) != 0u) && (melt_f < 0.55f)) ? 1.0f : 0.0f);\n"
        "          sh_a2_pad[tid] = float4(A2, 0.0f);\n"
        "        } else sh_fpos_m[tid] = float4(0.0f);\n"
        "      } else sh_fpos_m[tid] = float4(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < 27u) {\n"
        "      for (uint k = 0u; k < chunk; ++k) {\n"
        "        float4 fm = sh_fpos_m[k]; float mass = fm.w;\n"
        "        if (mass <= 0.0f) continue;\n"
        "        float3 wx = bspline_w(fm.x), wy = bspline_w(fm.y), wz = bspline_w(fm.z);\n"
        "        float w = wx[a_off] * wy[b_off] * wz[c_off];\n"
        "        if (w <= 0.0f) continue;\n"
        "        float4 v_dt = sh_v_dt[k], a0_m = sh_a0_mcp[k], a1_p = sh_a1_pin[k], a2 = sh_a2_pad[k];\n"
        "        float3 dpos((float(a_off) - fm.x) * dx, (float(b_off) - fm.y) * dy, (float(c_off) - fm.z) * dz);\n"
        "        float3 aff = mass * v_dt.xyz + a0_m.xyz * dpos.x + a1_p.xyz * dpos.y + a2.xyz * dpos.z;\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "        uint2 w64 = f32_to_f64(w);\n"
            "        m_acc = f64_add(m_acc, f64_mul(w64, f32_to_f64(mass)));\n"
            "        px_acc = f64_add(px_acc, f64_mul(w64, f32_to_f64(aff.x)));\n"
            "        py_acc = f64_add(py_acc, f64_mul(w64, f32_to_f64(aff.y)));\n"
            "        pz_acc = f64_add(pz_acc, f64_mul(w64, f32_to_f64(aff.z)));\n"
        );
    } else {
        mbuf_cat(out, "        m_acc += w * mass; p_acc += w * aff;\n");
    }
    mbuf_cat(out,
        "        if (a0_m.w > 0.0f) { float wm = w * a0_m.w; eth_acc += wm * v_dt.w; mcp_acc += wm; }\n"
        "        if (is_center && a1_p.w > 0.5f) pinned_any = 1.0f;\n"
        "      }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "  }\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    uint oi = (aid * 27u + tid) * 3u;\n"
            "    cell_corners[oi] = uint4(px_acc.x, px_acc.y, py_acc.x, py_acc.y);\n"
            "    cell_corners[oi + 1u] = uint4(pz_acc.x, pz_acc.y, m_acc.x, m_acc.y);\n"
            "    cell_corners[oi + 2u] = uint4(as_type<uint>(eth_acc), as_type<uint>(mcp_acc), as_type<uint>(pinned_any), 0u);\n"
            "  }\n"
            "}\n\n"
            "kernel void mpm_node_collect_update(\n"
            "  constant MpmParams& mp [[buffer(0)]], device const uint* cell_active_id [[buffer(1)]],\n"
            "  device const uint4* cell_corners [[buffer(2)]], device float4* grid_out [[buffer(3)]],\n"
            "  uint3 gid [[thread_position_in_grid]]) {\n"
            "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
            "  uint ix = gid.x, iy = gid.y, iz = gid.z;\n"
            "  if (ix >= nx || iy >= ny || iz >= nz) return;\n"
            "  uint n_idx = (iz * ny + iy) * nx + ix, n_total = mp.grid_dims.w;\n"
            "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z;\n"
            "  uint2 m64(0u), px64(0u), py64(0u), pz64(0u); float eth_acc = 0.0f, mcp_acc = 0.0f; bool is_pinned = false;\n"
            "  int bx_min = max(0, int(ix) - 2), bx_max = min(int(nx) - 3, int(ix));\n"
            "  int by_min = max(0, int(iy) - 2), by_max = min(int(ny) - 3, int(iy));\n"
            "  int bz_min = max(0, int(iz) - 2), bz_max = min(int(nz) - 3, int(iz));\n"
            "  for (int bz = bz_min; bz <= bz_max; ++bz) {\n"
            "    uint c_off = uint(int(iz) - bz);\n"
            "    for (int by = by_min; by <= by_max; ++by) {\n"
            "      uint b_off = uint(int(iy) - by);\n"
            "      for (int bx = bx_min; bx <= bx_max; ++bx) {\n"
            "        uint cid = (uint(bz) * ny + uint(by)) * nx + uint(bx);\n"
            "        uint aid = cell_active_id[cid];\n"
            "        if (aid == 0xffffffffu) continue;\n"
            "        uint corner = (c_off * 3u + b_off) * 3u + uint(int(ix) - bx);\n"
            "        uint ci = (aid * 27u + corner) * 3u;\n"
            "        uint4 c0 = cell_corners[ci], c1 = cell_corners[ci + 1u], c2 = cell_corners[ci + 2u];\n"
            "        px64 = f64_add(px64, c0.xy); py64 = f64_add(py64, c0.zw);\n"
            "        pz64 = f64_add(pz64, c1.xy); m64 = f64_add(m64, c1.zw);\n"
            "        eth_acc += as_type<float>(c2.x); mcp_acc += as_type<float>(c2.y);\n"
            "        if (as_type<float>(c2.z) > 0.5f) is_pinned = true;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  float m_acc = f64_to_f32(m64);\n"
            "  if (!(m_acc > 1e-12f)) { grid_out[n_idx] = float4(0.0f); grid_out[n_total + n_idx] = float4(mp.fsi1.w, 0, 0, 0); return; }\n"
            "  float3 v(f64_to_f32(f64_div(px64, m64)), f64_to_f32(f64_div(py64, m64)), f64_to_f32(f64_div(pz64, m64)));\n"
        );
    } else {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    uint oi = (aid * 27u + tid) * 2u;\n"
            "    cell_corners[oi] = float4(p_acc, m_acc);\n"
            "    cell_corners[oi + 1u] = float4(eth_acc, mcp_acc, pinned_any, 0.0f);\n"
            "  }\n"
            "}\n\n"
            "kernel void mpm_node_collect_update(\n"
            "  constant MpmParams& mp [[buffer(0)]], device const uint* cell_active_id [[buffer(1)]],\n"
            "  device const float4* cell_corners [[buffer(2)]], device float4* grid_out [[buffer(3)]],\n"
            "  uint3 gid [[thread_position_in_grid]]) {\n"
            "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
            "  uint ix = gid.x, iy = gid.y, iz = gid.z;\n"
            "  if (ix >= nx || iy >= ny || iz >= nz) return;\n"
            "  uint n_idx = (iz * ny + iy) * nx + ix, n_total = mp.grid_dims.w;\n"
            "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z;\n"
            "  float m_acc = 0.0f; float3 p_acc(0.0f); float eth_acc = 0.0f, mcp_acc = 0.0f; bool is_pinned = false;\n"
            "  int bx_min = max(0, int(ix) - 2), bx_max = min(int(nx) - 3, int(ix));\n"
            "  int by_min = max(0, int(iy) - 2), by_max = min(int(ny) - 3, int(iy));\n"
            "  int bz_min = max(0, int(iz) - 2), bz_max = min(int(nz) - 3, int(iz));\n"
            "  for (int bz = bz_min; bz <= bz_max; ++bz) {\n"
            "    uint c_off = uint(int(iz) - bz);\n"
            "    for (int by = by_min; by <= by_max; ++by) {\n"
            "      uint b_off = uint(int(iy) - by);\n"
            "      for (int bx = bx_min; bx <= bx_max; ++bx) {\n"
            "        uint cid = (uint(bz) * ny + uint(by)) * nx + uint(bx);\n"
            "        uint aid = cell_active_id[cid];\n"
            "        if (aid == 0xffffffffu) continue;\n"
            "        uint corner = (c_off * 3u + b_off) * 3u + uint(int(ix) - bx);\n"
            "        uint ci = (aid * 27u + corner) * 2u;\n"
            "        float4 pm = cell_corners[ci], th = cell_corners[ci + 1u];\n"
            "        m_acc += pm.w; p_acc += pm.xyz; eth_acc += th.x; mcp_acc += th.y;\n"
            "        if (th.z > 0.5f) is_pinned = true;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  if (!(m_acc > 1e-12f)) { grid_out[n_idx] = float4(0.0f); grid_out[n_total + n_idx] = float4(mp.fsi1.w, 0, 0, 0); return; }\n"
            "  float3 v = p_acc / m_acc;\n"
        );
    }
    mbuf_cat(out,
        "  if (!(fabs(v.x) < 1e6f && fabs(v.y) < 1e6f && fabs(v.z) < 1e6f)) v = float3(0.0f);\n"
        "  float t_node = mp.fsi1.w, has_t = 0.0f;\n"
        "  if (mcp_acc > 1e-12f) { t_node = clamp(300.0f + eth_acc / mcp_acc, 1.9f, 10000.0f); has_t = 1.0f; }\n"
        "  if (is_pinned) { grid_out[n_idx] = float4(0,0,0,m_acc); grid_out[n_total + n_idx] = float4(t_node, has_t, 1.0f, 0.0f); return; }\n"
        "  float dt = mp.origin_dt.w; v.y += mp.spacing_g.w * dt; v *= exp(-max(0.0f, mp.scale_fric.w) * dt);\n"
        "  float y_world = mp.origin_dt.y + float(iy) * dy, mu = max(0.0f, mp.scale_fric.z);\n"
        "  if ((iy <= 1u || y_world <= mp.scale_fric.y) && v.y < 0.0f) {\n"
        "    float dv_n = -v.y; v.y = 0.0f; float vt_len = length(float2(v.x, v.z));\n"
        "    if (vt_len > 1e-5f) { float sc = max(0.0f, 1.0f - mu * dv_n / vt_len); v.x *= sc; v.z *= sc; }\n"
        "  }\n"
        "  if (iy >= ny - 2u && v.y > 0.0f) v.y = 0.0f;\n"
        "  if (ix <= 1u && v.x < 0.0f) v.x = 0.0f; if (ix >= nx - 2u && v.x > 0.0f) v.x = 0.0f;\n"
        "  if (iz <= 1u && v.z < 0.0f) v.z = 0.0f; if (iz >= nz - 2u && v.z > 0.0f) v.z = 0.0f;\n"
        "  float dx_min = min(dx, min(dy, dz));\n"
        "  float v_cap = min(65.0f, 0.45f * dx_min / max(1e-6f, dt));\n"
        "  float spd = length(v); if (spd > v_cap) v *= (v_cap / spd);\n"
        "  grid_out[n_idx] = float4(v, m_acc); grid_out[n_total + n_idx] = float4(t_node, has_t, 0.0f, 0.0f);\n"
        "}\n\n"
        "kernel void mpm_g2p_svd(\n"
        "  constant MpmParams& mp [[buffer(0)]], device const UnifiedMatRow* materials [[buffer(1)]],\n"
        "  device const UnifiedMpmMeta* mpm_meta [[buffer(2)]], device const uint* sorted_pidx [[buffer(3)]],\n"
        "  device const float4* grid_out [[buffer(4)]], device float4* p_soa [[buffer(5)]],\n"
        "  uint si [[thread_position_in_grid]]) {\n"
        "  uint cap = mp.counts.x; if (si >= cap) return;\n"
        "  uint pi = sorted_pidx[si]; if (pi >= cap) return;\n"
        "  float4 pos_m = p_soa[pi]; float mass = pos_m.w; if (mass <= 0.0f) return;\n"
        "  float4 vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
        "  UnifiedMpmMeta mt = mpm_meta[pi];\n"
        "  UnifiedMatRow mat = materials[min(mt.mat_id, max(1u, mp.spawn_cfg.w) - 1u)];\n"
        "  float rho0 = max(100.0f, mat.mech.x), k_mat = max(1e8f, mat.mech.y), g_mat = max(0.0f, mat.mech.z), sig_y0 = max(1e5f, mat.mech.w);\n"
        "  float t_melt = max(250.0f, mat.thermo.x), cp_mat = max(120.0f, mat.thermo.z), k_th = max(0.1f, mat.thermo.w), dh_fus = max(2e4f, mat.phase.x);\n"
        "  float dt = mp.origin_dt.w, dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z, dx_min = min(dx, min(dy, dz));\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z, n_total = mp.grid_dims.w;\n"
        "  float gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1f, float(nz) - 2.1f);\n"
        "  int bx = clamp(int(floor(gx - 0.5f)), 0, int(nx) - 3), by = clamp(int(floor(gy - 0.5f)), 0, int(ny) - 3), bz = clamp(int(floor(gz - 0.5f)), 0, int(nz) - 3);\n"
        "  float fx = gx - float(bx), fy = gy - float(by), fz = gz - float(bz);\n"
        "  float3 wx = bspline_w(fx), wy = bspline_w(fy), wz = bspline_w(fz);\n"
        "  float3 inv_d_scale(4.0f/(dx*dx), 4.0f/(dy*dy), 4.0f/(dz*dz));\n"
        "  float3 v_new(0.0f), c0(0.0f), c1(0.0f), c2(0.0f); float t_grid_sum = 0.0f, t_w_sum = 0.0f;\n"
        "  for (int a = 0; a < 3; ++a) {\n"
        "    uint ix = uint(bx + a); float wa = wx[a];\n"
        "    for (int b_i = 0; b_i < 3; ++b_i) {\n"
        "      uint iy = uint(by + b_i); float wab = wa * wy[b_i];\n"
        "      for (int c = 0; c < 3; ++c) {\n"
        "        uint iz = uint(bz + c); float w = wab * wz[c];\n"
        "        if (w <= 0.0f) continue;\n"
        "        uint n_idx = (iz * ny + iy) * nx + ix;\n"
        "        float3 vn = grid_out[n_idx].xyz; float4 gth = grid_out[n_total + n_idx];\n"
        "        v_new += w * vn;\n"
        "        float3 dd = float3((float(a)-fx)*dx, (float(b_i)-fy)*dy, (float(c)-fz)*dz) * inv_d_scale * w;\n"
        "        c0 += vn * dd.x; c1 += vn * dd.y; c2 += vn * dd.z;\n"
        "        if (gth.y > 0.5f) { t_grid_sum += w * gth.x; t_w_sum += w; }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  float melt_f = clamp(sth.x, 0.0f, 1.0f), dmg = clamp(sth.y, 0.0f, 1.0f), eq_pl = max(0.0f, sth.z), t_p = max(1.9f, sth.w);\n"
        "  float h_sol = cp_mat * t_melt, h_liq = h_sol + dh_fus, h_cur = cp_mat * t_p + melt_f * dh_fus;\n"
        "  if (t_w_sum > 1e-4f) {\n"
        "    float cond_frac = clamp((k_th / (rho0 * cp_mat)) * dt / (dx_min * dx_min) * 2.0f, 0.0f, 0.20f);\n"
        "    h_cur = max(cp_mat * 1.9f, h_cur + cp_mat * (t_grid_sum / t_w_sum - t_p) * cond_frac);\n"
        "  }\n"
        "  if (h_cur <= h_sol) { melt_f = 0.0f; t_p = h_cur / cp_mat; }\n"
        "  else if (h_cur >= h_liq) { melt_f = 1.0f; t_p = t_melt + (h_cur - h_liq) / cp_mat; }\n"
        "  else { melt_f = clamp((h_cur - h_sol) / dh_fus, 0.0f, 1.0f); t_p = t_melt; }\n"
        "  if (((mt.flags & 1u) != 0u) && (melt_f < 0.55f)) {\n"
        "    p_soa[cap + pi] = float4(0,0,0,vel_v0.w); p_soa[2u*cap+pi] = float4(melt_f,dmg,eq_pl,t_p);\n"
        "    p_soa[3u*cap+pi] = float4(1,0,0,1); p_soa[4u*cap+pi] = float4(0,1,0,p_soa[4u*cap+pi].w); p_soa[5u*cap+pi] = float4(0,0,1,0);\n"
        "    p_soa[6u*cap+pi] = float4(0); p_soa[7u*cap+pi] = float4(0); p_soa[8u*cap+pi] = float4(0);\n"
        "    return;\n"
        "  }\n"
        "  float3 pos_new = pos_m.xyz + v_new * dt;\n"
        "  float xmin = mp.origin_dt.x + 1.15f*dx, xmax = mp.origin_dt.x + (float(nx)-2.15f)*dx;\n"
        "  float ymin = max(mp.scale_fric.y, mp.origin_dt.y + 1.15f*dy), ymax = mp.origin_dt.y + (float(ny)-2.15f)*dy;\n"
        "  float zmin = mp.origin_dt.z + 1.15f*dz, zmax = mp.origin_dt.z + (float(nz)-2.15f)*dz;\n"
        "  if (pos_new.x < xmin) { pos_new.x = xmin; v_new.x = max(0.0f, v_new.x); } else if (pos_new.x > xmax) { pos_new.x = xmax; v_new.x = min(0.0f, v_new.x); }\n"
        "  if (pos_new.y < ymin) { pos_new.y = ymin; v_new.y = max(0.0f, v_new.y); } else if (pos_new.y > ymax) { pos_new.y = ymax; v_new.y = min(0.0f, v_new.y); }\n"
        "  if (pos_new.z < zmin) { pos_new.z = zmin; v_new.z = max(0.0f, v_new.z); } else if (pos_new.z > zmax) { pos_new.z = zmax; v_new.z = min(0.0f, v_new.z); }\n"
        "  float3x3 F_old(p_soa[3u*cap+pi].xyz, p_soa[4u*cap+pi].xyz, p_soa[5u*cap+pi].xyz);\n"
        "  float3x3 I_dtC(float3(1,0,0)+dt*c0, float3(0,1,0)+dt*c1, float3(0,0,1)+dt*c2);\n"
        "  float3x3 F_new = I_dtC * F_old;\n"
        "  float det_trial = mat3_det(F_new), J_new = (det_trial > 0.05f) ? clamp(det_trial, 0.35f, 3.0f) : 0.35f;\n"
        "  if (melt_f >= 0.65f || !(det_trial > 0.05f)) {\n"
        "    float s_iso = pow(J_new, 1.0f / 3.0f);\n"
        "    F_new = float3x3(float3(s_iso,0,0), float3(0,s_iso,0), float3(0,0,s_iso));\n"
        "  } else if (g_mat > 0.0f) {\n"
        "    float cfl_r = dx_min / max(1e-5f, dt);\n"
        "    float stiff_scale = min(1.0f, (0.14f * rho0 * cfl_r * cfl_r) / max(1e5f, k_mat + 1.3333333f * g_mat));\n"
        "    float g_num = g_mat * stiff_scale;\n"
        "    float3x3 R = svd3x3_polar_rot(F_new), U_sym = transpose(R) * F_new;\n"
        "    float tr_e = (U_sym[0].x + U_sym[1].y + U_sym[2].z - 3.0f) * (1.0f / 3.0f);\n"
        "    float3 d0(U_sym[0].x-1.0f-tr_e, U_sym[0].y, U_sym[0].z);\n"
        "    float3 d1(U_sym[1].x, U_sym[1].y-1.0f-tr_e, U_sym[1].z);\n"
        "    float3 d2(U_sym[2].x, U_sym[2].y, U_sym[2].z-1.0f-tr_e);\n"
        "    float dev_norm = sqrt(max(0.0f, dot(d0,d0)+dot(d1,d1)+dot(d2,d2)));\n"
        "    float eps_y = sig_y0 / max(1e5f, 2.0f * max(1e5f, g_num));\n"
        "    if (dev_norm > eps_y && dev_norm > 1e-6f) {\n"
        "      float shrink = eps_y / dev_norm; eq_pl += (dev_norm - eps_y);\n"
        "      float3x3 U_ret(float3(1.0f+tr_e+d0.x*shrink, d0.y*shrink, d0.z*shrink), float3(d1.x*shrink, 1.0f+tr_e+d1.y*shrink, d1.z*shrink), float3(d2.x*shrink, d2.y*shrink, 1.0f+tr_e+d2.z*shrink));\n"
        "      F_new = R * U_ret;\n"
        "    }\n"
        "  }\n"
        "  p_soa[pi] = float4(pos_new, mass); p_soa[cap+pi] = float4(v_new, vel_v0.w); p_soa[2u*cap+pi] = float4(melt_f, dmg, eq_pl, t_p);\n"
        "  p_soa[3u*cap+pi] = float4(F_new[0], J_new); p_soa[4u*cap+pi] = float4(F_new[1], p_soa[4u*cap+pi].w); p_soa[5u*cap+pi] = float4(F_new[2], 0.0f);\n"
        "  p_soa[6u*cap+pi] = float4(c0, 0.0f); p_soa[7u*cap+pi] = float4(c1, 0.0f); p_soa[8u*cap+pi] = float4(c2, 0.0f);\n"
        "}\n"
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

EshkolWgslStatus eshkol_emit_mpm_sse1_wgsl(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !out) return EWGSL_ERR_INVALID_ARG;
    const int use_sf64 = (spec->precision == EMPM_PREC_SF64);
    const int do_sort = spec->enable_cell_sort ? 1 : 0;

    mbuf_cat(out,
        "// ============================================================================\n"
        "// ULG 2.0 Canonical ADR-0003 SSE1/SST1-Native Eshkol Multi-Law MLS-MPM (WGSL)\n"
        "// Consumes schroederSpatialDirectoryGpu single-buffer SSE1 (0x53534531) +\n"
        "// SST1 (0x53535431) directly (ZERO private grid, ZERO duplicate prefix scan),\n"
        "// 2.5 KiB Workgroup-SRAM Cell-Reduced P2G via dispatchWorkgroupsIndirect,\n"
        "// Dynamic Eshkol Constitutive/Stefan/Fourier/Representative-Sampling Laws,\n"
        "// and Direct Sparse-Brick Atlas Emitter for webgpu-marching-cubes.\n"
        "// ============================================================================\n\n"
    );

    if (use_sf64) emit_wgsl_sf64_prelude(out);

    mbuf_cat(out,
        "const SS_DIR_MAGIC_U32: u32 = 0x53534531u;\n"
        "const SS_TILE_AUX_MAGIC_U32: u32 = 0x53535431u;\n"
        "const SS_DIR_INVALID_CELL: u32 = 0xffffffffu;\n\n"
        "struct MpmParams {\n"
        "  grid_dims: vec4<u32>,\n"
        "  counts: vec4<u32>,\n"
        "  origin_dt: vec4<f32>,\n"
        "  spacing_g: vec4<f32>,\n"
        "  scale_fric: vec4<f32>,\n"
        "  fsi0: vec4<f32>,\n"
        "  fsi1: vec4<f32>,\n"
        "  heat0: vec4<f32>,\n"
        "  heat1: vec4<f32>,\n"
        "  spawn_cfg: vec4<u32>,\n"
        "  obs0: vec4<f32>,\n"
        "  melt_cfg: vec4<u32>,\n"
        "  interact0: vec4<f32>,\n"
        "  interact1: vec4<f32>,\n"
        "};\n\n"
        "struct UnifiedMatRow {\n"
        "  mech: vec4<f32>, thermo: vec4<f32>, phase: vec4<f32>, em: vec4<f32>,\n"
        "  nuc: vec4<f32>, nuc2: vec4<f32>, pbr0: vec4<f32>, pbr1: vec4<f32>,\n"
        "};\n\n"
        "struct UnifiedMpmMeta {\n"
        "  mat_id: u32, body_id: u32, flags: u32, source_elem_idx: u32,\n"
        "};\n\n"
        "struct UnifiedMpmParticleAoS {\n"
        "  pos_m: vec4<f32>, vel_v0: vec4<f32>, f0_j: vec4<f32>, f1_ep: vec4<f32>,\n"
        "  f2_r: vec4<f32>, c0_mf: vec4<f32>, c1_dm: vec4<f32>, c2_t: vec4<f32>,\n"
        "};\n\n"
    );

    /* Emit ALL 5 Eshkol-derived constitutive, thermodynamic & representative laws */
    EshkolWgslStatus st = EWGSL_OK;
    mbuf_cat(out, "fn eshkol_iso_pressure(J: f32, k_vol: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->iso_pressure_expr, "law_params", out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out, ";\n}\n\nfn eshkol_tait_pressure(j_val: f32, stiffnessPa: f32, gamma: f32) -> f32 {\n  return ");
    if (spec->tait_pressure_expr) {
        st = eshkol_wgsl_emit_expr(spec->tait_pressure_expr, "law_params", out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "stiffnessPa * (pow(1.0 / j_val, gamma) - 1.0)");
    }
    mbuf_cat(out, ";\n}\n\nfn eshkol_stefan_melt_fraction(h_spec: f32, h_sol: f32, dh_fus: f32) -> f32 {\n  return ");
    if (spec->stefan_melt_expr) {
        st = eshkol_wgsl_emit_expr(spec->stefan_melt_expr, "law_params", out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "min(1.0, max(0.0, (h_spec - h_sol) / dh_fus))");
    }
    mbuf_cat(out, ";\n}\n\nfn eshkol_fourier_cond_alpha(k_th: f32, rho0: f32, cp_mat: f32, dt: f32, dx_min: f32) -> f32 {\n  return ");
    if (spec->fourier_alpha_expr) {
        st = eshkol_wgsl_emit_expr(spec->fourier_alpha_expr, "law_params", out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "min(0.20, max(0.0, 2.0 * ((k_th / (rho0 * cp_mat)) * dt) / (dx_min * dx_min)))");
    }
    mbuf_cat(out, ";\n}\n\nfn eshkol_rep_mass_scale(mass_phys: f32, rep_count: f32) -> f32 {\n  return ");
    if (spec->rep_mass_expr) {
        st = eshkol_wgsl_emit_expr(spec->rep_mass_expr, "law_params", out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "mass_phys * max(1.0, rep_count)");
    }
    mbuf_cat(out, ";\n}\n\n");

    mbuf_cat(out,
        "fn ss_signed_order_u32(v: i32) -> u32 { return bitcast<u32>(v) ^ 0x80000000u; }\n"
        "fn ss_unsign_order_i32(u: u32) -> i32 { return bitcast<i32>(u ^ 0x80000000u); }\n"
        "fn ss_dir_header_ok(magic: u32, ver: u32, status: u32) -> bool {\n"
        "  return (magic == SS_DIR_MAGIC_U32) && (ver == 1u || ver == 2u) && ((status & 3u) == 3u) && ((status & 28u) == 0u);\n"
        "}\n"
        "fn ss_dir_aux_safe(dir_len: u32, w32: u32, w17: u32) -> u32 {\n"
        "  if (dir_len < 48u || w32 > dir_len || w17 > dir_len - w32) { return SS_DIR_INVALID_CELL; }\n"
        "  let aux = w32 + w17;\n"
        "  if (aux > dir_len || dir_len - aux < 16u) { return SS_DIR_INVALID_CELL; }\n"
        "  return aux;\n"
        "}\n"
        "fn bspline_w(f: f32) -> vec3<f32> {\n"
        "  let a = 1.5 - f; let b = f - 1.0; let c = f - 0.5;\n"
        "  return vec3<f32>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);\n"
        "}\n"
        "fn mat3_det(m: mat3x3<f32>) -> f32 { return dot(m[0], cross(m[1], m[2])); }\n\n"
        "fn svd3x3_polar_rot(F: mat3x3<f32>) -> mat3x3<f32> {\n"
        "  let eye = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));\n"
        "  var s00 = dot(F[0], F[0]); var s11 = dot(F[1], F[1]); var s22 = dot(F[2], F[2]);\n"
        "  var s01 = dot(F[0], F[1]); var s02 = dot(F[0], F[2]); var s12 = dot(F[1], F[2]);\n"
        "  let tr_s = s00 + s11 + s22;\n"
        "  if (!(tr_s > 1.0e-12)) { return eye; }\n"
        "  var v0 = vec3<f32>(1.0, 0.0, 0.0); var v1 = vec3<f32>(0.0, 1.0, 0.0); var v2 = vec3<f32>(0.0, 0.0, 1.0);\n"
        "  for (var sw = 0u; sw < 6u; sw = sw + 1u) {\n"
        "    if (abs(s01) > 1.0e-7 * (s00 + s11)) {\n"
        "      let tau = (s11 - s00) / (2.0 * s01);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns00 = c*c*s00 - 2.0*s*c*s01 + s*s*s11; let ns11 = s*s*s00 + 2.0*s*c*s01 + c*c*s11;\n"
        "      let ns02 = c*s02 - s*s12; let ns12 = s*s02 + c*s12;\n"
        "      s00 = ns00; s11 = ns11; s01 = 0.0; s02 = ns02; s12 = ns12;\n"
        "      let nv0 = c*v0 - s*v1; let nv1 = s*v0 + c*v1; v0 = nv0; v1 = nv1;\n"
        "    }\n"
        "    if (abs(s02) > 1.0e-7 * (s00 + s22)) {\n"
        "      let tau = (s22 - s00) / (2.0 * s02);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns00 = c*c*s00 - 2.0*s*c*s02 + s*s*s22; let ns22 = s*s*s00 + 2.0*s*c*s02 + c*c*s22;\n"
        "      let ns01 = c*s01 - s*s12; let ns12 = s*s01 + c*s12;\n"
        "      s00 = ns00; s22 = ns22; s02 = 0.0; s01 = ns01; s12 = ns12;\n"
        "      let nv0 = c*v0 - s*v2; let nv2 = s*v0 + c*v2; v0 = nv0; v2 = nv2;\n"
        "    }\n"
        "    if (abs(s12) > 1.0e-7 * (s11 + s22)) {\n"
        "      let tau = (s22 - s11) / (2.0 * s12);\n"
        "      let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);\n"
        "      let c = 1.0 / sqrt(1.0 + t * t); let s = t * c;\n"
        "      let ns11 = c*c*s11 - 2.0*s*c*s12 + s*s*s22; let ns22 = s*s*s11 + 2.0*s*c*s12 + c*c*s22;\n"
        "      let ns01 = c*s01 - s*s02; let ns02 = s*s01 + c*s02;\n"
        "      s11 = ns11; s22 = ns22; s12 = 0.0; s01 = ns01; s02 = ns02;\n"
        "      let nv1 = c*v1 - s*v2; let nv2 = s*v1 + c*v2; v1 = nv1; v2 = nv2;\n"
        "    }\n"
        "  }\n"
        "  var V = mat3x3<f32>(v0, v1, v2);\n"
        "  if (mat3_det(V) < 0.0) { V[2] = -V[2]; }\n"
        "  let b0 = F * V[0]; let b1 = F * V[1]; let b2 = F * V[2];\n"
        "  let n0 = length(b0); let n1 = length(b1); let n2 = length(b2);\n"
        "  let n_ref = max(1.0e-6, 1.0e-5 * sqrt(tr_s));\n"
        "  let g0 = n0 > n_ref; let g1 = n1 > n_ref; let g2 = n2 > n_ref;\n"
        "  var u0 = vec3<f32>(1.0, 0.0, 0.0); var u1 = vec3<f32>(0.0, 1.0, 0.0); var u2 = vec3<f32>(0.0, 0.0, 1.0);\n"
        "  if (g0 && g1 && g2) {\n"
        "    u0 = b0 / n0;\n"
        "    let o1 = b1 - dot(b1, u0) * u0; u1 = o1 / max(1.0e-8, length(o1));\n"
        "    let o2 = b2 - dot(b2, u0) * u0 - dot(b2, u1) * u1; u2 = o2 / max(1.0e-8, length(o2));\n"
        "  } else if (g0 && g1) {\n"
        "    u0 = b0 / n0; let o1 = b1 - dot(b1, u0) * u0; u1 = o1 / max(1.0e-8, length(o1)); u2 = cross(u0, u1);\n"
        "  } else if (g0 && g2) {\n"
        "    u0 = b0 / n0; let o2 = b2 - dot(b2, u0) * u0; u2 = o2 / max(1.0e-8, length(o2)); u1 = cross(u2, u0);\n"
        "  } else if (g1 && g2) {\n"
        "    u1 = b1 / n1; let o2 = b2 - dot(b2, u1) * u1; u2 = o2 / max(1.0e-8, length(o2)); u0 = cross(u1, u2);\n"
        "  } else if (g0) {\n"
        "    u0 = b0 / n0; let rv = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u0.x) < 0.9);\n"
        "    u1 = normalize(cross(u0, rv)); u2 = cross(u0, u1);\n"
        "  } else if (g1) {\n"
        "    u1 = b1 / n1; let rv = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(u1.x) < 0.9);\n"
        "    u2 = normalize(cross(u1, rv)); u0 = cross(u1, u2);\n"
        "  } else if (g2) {\n"
        "    u2 = b2 / n2; let rv = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u2.x) < 0.9);\n"
        "    u0 = normalize(cross(u2, rv)); u1 = cross(u2, u0);\n"
        "  } else { return eye; }\n"
        "  var U = mat3x3<f32>(u0, u1, u2);\n"
        "  if (mat3_det(U) < 0.0) {\n"
        "    if (n0 <= n1 && n0 <= n2) { U[0] = -U[0]; }\n"
        "    else if (n1 <= n0 && n1 <= n2) { U[1] = -U[1]; }\n"
        "    else { U[2] = -U[2]; }\n"
        "  }\n"
        "  return U * transpose(V);\n"
        "}\n\n"
    );

    /* Module 0: AoS <-> Flat SoA Arena (p_soa[5*cap+pi].w carries rep_count >= 1.0) */
    mbuf_cat(out,
        "// === MODULE: aos_soa_bridge ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> aos_in: array<UnifiedMpmParticleAoS>;\n"
        "@group(0) @binding(2) var<storage, read_write> p_soa: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_import_aos(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x; let cap = mp.counts.x;\n"
        "  if (pi >= cap) { return; }\n"
        "  let p = aos_in[pi];\n"
        "  let rep_w = max(1.0, mp.interact0.x);\n"
        "  p_soa[pi] = p.pos_m;\n"
        "  p_soa[cap + pi] = p.vel_v0;\n"
        "  p_soa[2u * cap + pi] = vec4<f32>(p.c0_mf.w, p.c1_dm.w, p.f1_ep.w, p.c2_t.w);\n"
        "  p_soa[3u * cap + pi] = p.f0_j;\n"
        "  p_soa[4u * cap + pi] = vec4<f32>(p.f1_ep.xyz, p.f2_r.w);\n"
        "  p_soa[5u * cap + pi] = vec4<f32>(p.f2_r.xyz, rep_w);\n"
        "  p_soa[6u * cap + pi] = vec4<f32>(p.c0_mf.xyz, 0.0);\n"
        "  p_soa[7u * cap + pi] = vec4<f32>(p.c1_dm.xyz, 0.0);\n"
        "  p_soa[8u * cap + pi] = vec4<f32>(p.c2_t.xyz, 0.0);\n"
        "}\n\n"
        "// === MODULE: soa_to_aos ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> aos_out: array<UnifiedMpmParticleAoS>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_export_aos(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let pi = gid.x; let cap = mp.counts.x;\n"
        "  if (pi >= cap) { return; }\n"
        "  let pos_m = p_soa[pi]; let vel_v0 = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "  let f0_j = p_soa[3u * cap + pi]; let f1_r = p_soa[4u * cap + pi]; let f2_p = p_soa[5u * cap + pi];\n"
        "  let c0 = p_soa[6u * cap + pi]; let c1 = p_soa[7u * cap + pi]; let c2 = p_soa[8u * cap + pi];\n"
        "  aos_out[pi] = UnifiedMpmParticleAoS(\n"
        "    pos_m, vel_v0, f0_j,\n"
        "    vec4<f32>(f1_r.xyz, sth.z), vec4<f32>(f2_p.xyz, f1_r.w),\n"
        "    vec4<f32>(c0.xyz, sth.x), vec4<f32>(c1.xyz, sth.y), vec4<f32>(c2.xyz, sth.w)\n"
        "  );\n"
        "}\n\n"
    );

    /* Module 1: Validate canonical SSE1/SST1 header & populate indirect dispatch args (2 storage bufs) */
    mbuf_cat(out,
        "// === MODULE: sse1_prep_indirect ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> ss_dir: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> active_meta: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_sse1_prep_indirect(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  if (lid.x != 0u) { return; }\n"
        "  let dir_len = arrayLength(&ss_dir);\n"
        "  var n_cells = 0u;\n"
        "  if (dir_len >= 48u && ss_dir_header_ok(ss_dir[0u], ss_dir[1u], ss_dir[2u])) {\n"
        "    let aux = ss_dir_aux_safe(dir_len, ss_dir[32u], ss_dir[17u]);\n"
        "    if (aux != SS_DIR_INVALID_CELL && ss_dir[aux] == SS_TILE_AUX_MAGIC_U32) {\n"
        "      let tile_cells = (mp.grid_dims.x - 2u) * (mp.grid_dims.y - 2u) * (mp.grid_dims.z - 2u);\n"
        "      n_cells = min(ss_dir[18u], min(tile_cells, mp.counts.x));\n"
        "    }\n"
        "  }\n"
        "  active_meta[0u] = n_cells;\n"
        "  active_meta[1u] = 1u;\n"
        "  active_meta[2u] = 1u;\n"
        "  active_meta[3u] = (n_cells + 63u) / 64u;\n"
        "}\n\n"
    );

    /* Module 2: Deterministic ascending pidx sort inside SSE1 cellMembers (1 storage buf) */
    mbuf_cat(out,
        "// === MODULE: sse1_cell_sort ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read_write> ss_dir: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_sse1_cell_sort(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let dir_len = arrayLength(&ss_dir);\n"
        "  if (dir_len < 48u || !ss_dir_header_ok(ss_dir[0u], ss_dir[1u], ss_dir[2u])) { return; }\n"
        "  let aux = ss_dir_aux_safe(dir_len, ss_dir[32u], ss_dir[17u]);\n"
        "  if (aux == SS_DIR_INVALID_CELL || ss_dir[aux] != SS_TILE_AUX_MAGIC_U32) { return; }\n"
        "  let aid = gid.x;\n"
        "  let tile_cells = (mp.grid_dims.x - 2u) * (mp.grid_dims.y - 2u) * (mp.grid_dims.z - 2u);\n"
        "  let n_cells = min(ss_dir[18u], min(tile_cells, mp.counts.x));\n"
        "  if (aid >= n_cells) { return; }\n"
        "  let off_base = ss_dir[30u];\n"
        "  let mem_base = ss_dir[31u];\n"
        "  if (off_base > dir_len || aid + 1u >= dir_len - off_base) { return; }\n"
        "  let start = ss_dir[off_base + aid];\n"
        "  let end_i = ss_dir[off_base + aid + 1u];\n"
        "  if (end_i <= start + 1u) { return; }\n"
        "  let cnt = end_i - start;\n"
        "  if (mem_base > dir_len || end_i > dir_len - mem_base) { return; }\n"
    );
    if (do_sort) {
        mbuf_cat(out,
            "  var gap = 1u;\n"
            "  while (gap < cnt / 3u) { gap = gap * 3u + 1u; }\n"
            "  while (gap >= 1u) {\n"
            "    for (var i = gap; i < cnt; i = i + 1u) {\n"
            "      let key = ss_dir[mem_base + start + i];\n"
            "      var j = i;\n"
            "      while (j >= gap && ss_dir[mem_base + start + j - gap] > key) {\n"
            "        ss_dir[mem_base + start + j] = ss_dir[mem_base + start + j - gap];\n"
            "        j = j - gap;\n"
            "      }\n"
            "      ss_dir[mem_base + start + j] = key;\n"
            "    }\n"
            "    gap = gap / 3u;\n"
            "  }\n"
        );
    } else {
        mbuf_cat(out, "  ss_dir[mem_base + start] = ss_dir[mem_base + start];\n");
    }
    mbuf_cat(out, "}\n\n");

    /* Module 3: SSE1-Native 2.5 KiB Workgroup-SRAM Cell-Reduced P2G (ONLY 5/8 storage bufs!) */
    mbuf_cat(out,
        "// === MODULE: sse1_cell_reduce_p2g ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> materials: array<UnifiedMatRow>;\n"
        "@group(0) @binding(2) var<storage, read> mpm_meta: array<UnifiedMpmMeta>;\n"
        "@group(0) @binding(3) var<storage, read> ss_dir: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read> p_soa: array<vec4<f32>>;\n"
    );
    if (use_sf64) {
        mbuf_cat(out, "@group(0) @binding(5) var<storage, read_write> cell_corners: array<vec4<u32>>;\n\n");
    } else {
        mbuf_cat(out, "@group(0) @binding(5) var<storage, read_write> cell_corners: array<vec4<f32>>;\n\n");
    }
    mbuf_cat(out,
        "var<workgroup> sh_cell_info: vec4<u32>;\n"
        "var<workgroup> sh_cell_xyz: vec4<i32>;\n"
        "var<workgroup> sh_fpos_m: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_v_dt: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a0_mcp: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a1_pin: array<vec4<f32>, 32>;\n"
        "var<workgroup> sh_a2_pad: array<vec4<f32>, 32>;\n\n"
        "@compute @workgroup_size(32)\n"
        "fn mpm_sse1_cell_reduce_p2g(\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>\n"
        ") {\n"
        "  let aid = wgid.x; let tid = lid.x;\n"
        "  if (tid == 0u) {\n"
        "    let dir_len0 = arrayLength(&ss_dir);\n"
        "    var start0 = 0u; var cnt0 = 0u; var mem0 = 0u;\n"
        "    var cx0 = 0; var cy0 = 0; var cz0 = 0;\n"
        "    if (dir_len0 >= 48u && ss_dir_header_ok(ss_dir[0u], ss_dir[1u], ss_dir[2u])) {\n"
        "      let aux0 = ss_dir_aux_safe(dir_len0, ss_dir[32u], ss_dir[17u]);\n"
        "      if (aux0 != SS_DIR_INVALID_CELL && ss_dir[aux0] == SS_TILE_AUX_MAGIC_U32) {\n"
        "        let keys_off = ss_dir[29u];\n"
        "        let off_base = ss_dir[30u];\n"
        "        let mem_base = ss_dir[31u];\n"
        "        let k_rel = aid * 5u;\n"
        "        if (off_base <= dir_len0 && aid + 1u < dir_len0 - off_base &&\n"
        "            keys_off <= dir_len0 && k_rel + 4u < dir_len0 - keys_off &&\n"
        "            mem_base <= dir_len0) {\n"
        "          let s_i = ss_dir[off_base + aid];\n"
        "          let e_i = ss_dir[off_base + aid + 1u];\n"
        "          if (e_i > s_i && e_i <= dir_len0 - mem_base) {\n"
        "            let kb = keys_off + k_rel;\n"
        "            start0 = s_i; cnt0 = e_i - s_i; mem0 = mem_base;\n"
        "            cx0 = ss_unsign_order_i32(ss_dir[kb + 2u]);\n"
        "            cy0 = ss_unsign_order_i32(ss_dir[kb + 3u]);\n"
        "            cz0 = ss_unsign_order_i32(ss_dir[kb + 4u]);\n"
        "          }\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    sh_cell_info = vec4<u32>(start0, cnt0, mem0, 0u);\n"
        "    sh_cell_xyz = vec4<i32>(cx0, cy0, cz0, 0);\n"
        "  }\n"
        "  let info = workgroupUniformLoad(&sh_cell_info);\n"
        "  let cxyz = workgroupUniformLoad(&sh_cell_xyz);\n"
        "  let start = info.x; let cnt = info.y; let mem_base = info.z;\n"
        "  if (cnt == 0u) { return; }\n"
        "  let bx = cxyz.x; let by = cxyz.y; let bz = cxyz.z;\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let cap = mp.counts.x;\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let dt = mp.origin_dt.w;\n"
        "  let n_mats = max(1u, arrayLength(&materials));\n"
        "  let dir_len = arrayLength(&ss_dir);\n"
        "  let a_off = i32(tid % 3u); let b_off = i32((tid / 3u) % 3u); let c_off = i32(tid / 9u);\n"
        "  let is_center = (tid == 13u);\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "  var m_acc = vec2<u32>(0u, 0u); var px_acc = vec2<u32>(0u, 0u);\n"
            "  var py_acc = vec2<u32>(0u, 0u); var pz_acc = vec2<u32>(0u, 0u);\n"
        );
    } else {
        mbuf_cat(out, "  var m_acc = 0.0; var p_acc = vec3<f32>(0.0);\n");
    }
    mbuf_cat(out,
        "  var eth_acc = 0.0; var mcp_acc = 0.0; var pinned_any = 0.0;\n"
        "  for (var base = 0u; base < cnt; base = base + 32u) {\n"
        "    let chunk = min(32u, cnt - base);\n"
        "    if (tid < chunk) {\n"
        "      let mpos = mem_base + start + base + tid;\n"
        "      var pi = cap;\n"
        "      if (mpos < dir_len) { pi = ss_dir[mpos]; }\n"
        "      if (pi < cap) {\n"
        "        let pos_m = p_soa[pi];\n"
        "        let mass_raw = pos_m.w;\n"
        "        if (mass_raw > 0.0) {\n"
        "          let vel_v0 = p_soa[cap + pi];\n"
        "          let sth = p_soa[2u * cap + pi];\n"
        "          let f2_rep = p_soa[5u * cap + pi];\n"
        "          let rep_w = max(f2_rep.w, max(1.0, mp.interact0.x));\n"
        "          let mass = eshkol_rep_mass_scale(mass_raw, rep_w);\n"
        "          let vol0 = max(1.0e-9, vel_v0.w) * (mass / mass_raw);\n"
        "          let mt = mpm_meta[pi];\n"
        "          let mat = materials[min(mt.mat_id, n_mats - 1u)];\n"
        "          let rho0 = max(100.0, mat.mech.x);\n"
        "          let k_mat = max(1.0e8, mat.mech.y);\n"
        "          let g_mat = max(0.0, mat.mech.z);\n"
        "          let cp_mat = max(120.0, mat.thermo.z);\n"
        "          let k_th = max(0.1, mat.thermo.w);\n"
        "          let m_mat = k_mat + 1.3333333 * g_mat;\n"
        "          let cfl_r = dx_min / max(1.0e-5, dt);\n"
        "          let stiff_scale = min(1.0, (0.14 * rho0 * cfl_r * cfl_r) / max(1.0e5, m_mat));\n"
        "          let k_num = k_mat * stiff_scale; let g_num = g_mat * stiff_scale;\n"
        "          let melt_f = clamp(sth.x, 0.0, 1.0); let dmg = clamp(sth.y, 0.0, 1.0);\n"
        "          let F = mat3x3<f32>(p_soa[3u * cap + pi].xyz, p_soa[4u * cap + pi].xyz, f2_rep.xyz);\n"
        "          let C = mat3x3<f32>(p_soa[6u * cap + pi].xyz, p_soa[7u * cap + pi].xyz, p_soa[8u * cap + pi].xyz);\n"
        "          let det_f = mat3_det(F);\n"
        "          let J = select(0.35, clamp(det_f, 0.35, 3.0), det_f > 0.05);\n"
        "          let intact_tens = (1.0 - melt_f) * (1.0 - dmg) * (1.0 - dmg);\n"
        "          let k_vol = select(k_num * intact_tens, k_num * mix(1.0, 0.45, melt_f), J < 1.0);\n"
        "          let p_solid = eshkol_iso_pressure(J, k_vol);\n"
        "          let p_liq = -eshkol_tait_pressure(clamp(J, 0.5, 2.0), k_num * 0.08, 7.0);\n"
        "          let p_iso = mix(p_solid, p_liq, smoothstep(0.45, 0.85, melt_f));\n"
        "          let g_eff = g_num * intact_tens;\n"
        "          let B = F * transpose(F);\n"
        "          let j_m23 = pow(J, -2.0 / 3.0);\n"
        "          let iso_diag = (B[0].x + B[1].y + B[2].z) * j_m23 * (1.0 / 3.0);\n"
        "          let mu_visc = melt_f * min(k_num * dt * 0.25, 2.5e3);\n"
        "          let sym_c0 = vec3<f32>(2.0*C[0].x, C[0].y+C[1].x, C[0].z+C[2].x);\n"
        "          let sym_c1 = vec3<f32>(C[1].x+C[0].y, 2.0*C[1].y, C[1].z+C[2].y);\n"
        "          let sym_c2 = vec3<f32>(C[2].x+C[0].z, C[2].y+C[1].z, 2.0*C[2].z);\n"
        "          let tau0 = vec3<f32>(p_iso + g_eff*(B[0].x*j_m23 - iso_diag) + mu_visc*sym_c0.x, g_eff*(B[0].y*j_m23) + mu_visc*sym_c0.y, g_eff*(B[0].z*j_m23) + mu_visc*sym_c0.z);\n"
        "          let tau1 = vec3<f32>(g_eff*(B[1].x*j_m23) + mu_visc*sym_c1.x, p_iso + g_eff*(B[1].y*j_m23 - iso_diag) + mu_visc*sym_c1.y, g_eff*(B[1].z*j_m23) + mu_visc*sym_c1.z);\n"
        "          let tau2 = vec3<f32>(g_eff*(B[2].x*j_m23) + mu_visc*sym_c2.x, g_eff*(B[2].y*j_m23) + mu_visc*sym_c2.y, p_iso + g_eff*(B[2].z*j_m23 - iso_diag) + mu_visc*sym_c2.z);\n"
        "          let A0 = mass * C[0] + tau0 * (-(dt * vol0) * (4.0 / (dx * dx)));\n"
        "          let A1 = mass * C[1] + tau1 * (-(dt * vol0) * (4.0 / (dy * dy)));\n"
        "          let A2 = mass * C[2] + tau2 * (-(dt * vol0) * (4.0 / (dz * dz)));\n"
        "          let gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1, f32(nx) - 2.1);\n"
        "          let gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1, f32(ny) - 2.1);\n"
        "          let gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1, f32(nz) - 2.1);\n"
        "          let fx = clamp(gx - f32(bx), 0.0, 2.0);\n"
        "          let fy = clamp(gy - f32(by), 0.0, 2.0);\n"
        "          let fz = clamp(gz - f32(bz), 0.0, 2.0);\n"
        "          let cond_frac = eshkol_fourier_cond_alpha(k_th, rho0, cp_mat, dt, dx_min);\n"
        "          let mcp_cond = mass * cp_mat * cond_frac;\n"
        "          let dt_temp = clamp(sth.w - 300.0, -299.0, 9500.0);\n"
        "          let pin_f = select(0.0, 1.0, ((mt.flags & 1u) != 0u) && (melt_f < 0.55));\n"
        "          sh_fpos_m[tid] = vec4<f32>(fx, fy, fz, mass);\n"
        "          sh_v_dt[tid] = vec4<f32>(vel_v0.xyz, dt_temp);\n"
        "          sh_a0_mcp[tid] = vec4<f32>(A0, mcp_cond);\n"
        "          sh_a1_pin[tid] = vec4<f32>(A1, pin_f);\n"
        "          sh_a2_pad[tid] = vec4<f32>(A2, 0.0);\n"
        "        } else { sh_fpos_m[tid] = vec4<f32>(0.0); }\n"
        "      } else { sh_fpos_m[tid] = vec4<f32>(0.0); }\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    if (tid < 27u) {\n"
        "      for (var k = 0u; k < chunk; k = k + 1u) {\n"
        "        let fm = sh_fpos_m[k]; let mass = fm.w;\n"
        "        if (mass <= 0.0) { continue; }\n"
        "        let wx = bspline_w(fm.x); let wy = bspline_w(fm.y); let wz = bspline_w(fm.z);\n"
        "        let w = wx[a_off] * wy[b_off] * wz[c_off];\n"
        "        if (w <= 0.0) { continue; }\n"
        "        let v_dt = sh_v_dt[k]; let a0_m = sh_a0_mcp[k]; let a1_p = sh_a1_pin[k]; let a2 = sh_a2_pad[k];\n"
        "        let dpos = vec3<f32>((f32(a_off) - fm.x) * dx, (f32(b_off) - fm.y) * dy, (f32(c_off) - fm.z) * dz);\n"
        "        let aff = mass * v_dt.xyz + a0_m.xyz * dpos.x + a1_p.xyz * dpos.y + a2.xyz * dpos.z;\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "        let w64 = f32_to_f64(w);\n"
            "        m_acc = f64_add(m_acc, f64_mul(w64, f32_to_f64(mass)));\n"
            "        px_acc = f64_add(px_acc, f64_mul(w64, f32_to_f64(aff.x)));\n"
            "        py_acc = f64_add(py_acc, f64_mul(w64, f32_to_f64(aff.y)));\n"
            "        pz_acc = f64_add(pz_acc, f64_mul(w64, f32_to_f64(aff.z)));\n"
        );
    } else {
        mbuf_cat(out,
            "        m_acc = m_acc + w * mass;\n"
            "        p_acc = p_acc + w * aff;\n"
        );
    }
    mbuf_cat(out,
        "        if (a0_m.w > 0.0) { let wm = w * a0_m.w; eth_acc = eth_acc + wm * v_dt.w; mcp_acc = mcp_acc + wm; }\n"
        "        if (is_center && a1_p.w > 0.5) { pinned_any = 1.0; }\n"
        "      }\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    let out_i = (aid * 27u + tid) * 3u;\n"
            "    if (out_i + 2u < arrayLength(&cell_corners)) {\n"
            "      cell_corners[out_i] = vec4<u32>(px_acc.x, px_acc.y, py_acc.x, py_acc.y);\n"
            "      cell_corners[out_i + 1u] = vec4<u32>(pz_acc.x, pz_acc.y, m_acc.x, m_acc.y);\n"
            "      cell_corners[out_i + 2u] = vec4<u32>(bitcast<u32>(eth_acc), bitcast<u32>(mcp_acc), bitcast<u32>(pinned_any), 0u);\n"
            "    }\n"
            "  }\n"
            "}\n\n"
        );
    } else {
        mbuf_cat(out,
            "  if (tid < 27u) {\n"
            "    let out_i = (aid * 27u + tid) * 2u;\n"
            "    if (out_i + 1u < arrayLength(&cell_corners)) {\n"
            "      cell_corners[out_i] = vec4<f32>(p_acc, m_acc);\n"
            "      cell_corners[out_i + 1u] = vec4<f32>(eth_acc, mcp_acc, pinned_any, 0.0);\n"
            "    }\n"
            "  }\n"
            "}\n\n"
        );
    }

    /* Module 4: SSE1/SST1 O(1) Node Collect + Grid Update (ONLY 3/8 storage bufs!) */
    mbuf_cat(out,
        "// === MODULE: sse1_node_collect_update ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> ss_dir: array<u32>;\n"
    );
    if (use_sf64) {
        mbuf_cat(out, "@group(0) @binding(2) var<storage, read> cell_corners: array<vec4<u32>>;\n");
    } else {
        mbuf_cat(out, "@group(0) @binding(2) var<storage, read> cell_corners: array<vec4<f32>>;\n");
    }
    mbuf_cat(out,
        "@group(0) @binding(3) var<storage, read_write> grid_out: array<vec4<f32>>;\n\n"
        "fn ss_dir_lookup_o1(c: vec3<i32>, dir_len: u32, tmin: vec3<i32>, tdims: vec3<i32>, lut_off: u32) -> u32 {\n"
        "  let rel = c - tmin;\n"
        "  if (rel.x < 0 || rel.y < 0 || rel.z < 0 || rel.x >= tdims.x || rel.y >= tdims.y || rel.z >= tdims.z) {\n"
        "    return SS_DIR_INVALID_CELL;\n"
        "  }\n"
        "  let lut_idx = (u32(rel.x) * u32(tdims.y) + u32(rel.y)) * u32(tdims.z) + u32(rel.z);\n"
        "  if (lut_off > dir_len || lut_idx >= dir_len - lut_off) { return SS_DIR_INVALID_CELL; }\n"
        "  return ss_dir[lut_off + lut_idx];\n"
        "}\n\n"
        "@compute @workgroup_size(4, 4, 4)\n"
        "fn mpm_sse1_node_collect_update(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= nx || iy >= ny || iz >= nz) { return; }\n"
        "  let n_idx = (iz * ny + iy) * nx + ix;\n"
        "  let n_total = mp.grid_dims.w;\n"
        "  let dir_len = arrayLength(&ss_dir);\n"
        "  var aux = SS_DIR_INVALID_CELL;\n"
        "  if (dir_len >= 48u && ss_dir_header_ok(ss_dir[0u], ss_dir[1u], ss_dir[2u])) {\n"
        "    aux = ss_dir_aux_safe(dir_len, ss_dir[32u], ss_dir[17u]);\n"
        "  }\n"
        "  if (aux == SS_DIR_INVALID_CELL || ss_dir[aux] != SS_TILE_AUX_MAGIC_U32) {\n"
        "    grid_out[n_idx] = vec4<f32>(0.0);\n"
        "    grid_out[n_total + n_idx] = vec4<f32>(mp.fsi1.w, 0.0, 0.0, 0.0);\n"
        "    return;\n"
        "  }\n"
        "  let lut_off = ss_dir[aux + 1u];\n"
        "  let tdims = vec3<i32>(i32(ss_dir[aux + 2u]), i32(ss_dir[aux + 3u]), i32(ss_dir[aux + 4u]));\n"
        "  let tmin = vec3<i32>(bitcast<i32>(ss_dir[aux + 5u]), bitcast<i32>(ss_dir[aux + 6u]), bitcast<i32>(ss_dir[aux + 7u]));\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
        "  let cc_len = arrayLength(&cell_corners);\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "  var m_acc = vec2<u32>(0u, 0u); var px_acc = vec2<u32>(0u, 0u);\n"
            "  var py_acc = vec2<u32>(0u, 0u); var pz_acc = vec2<u32>(0u, 0u);\n"
        );
    } else {
        mbuf_cat(out, "  var m_acc = 0.0; var p_acc = vec3<f32>(0.0);\n");
    }
    mbuf_cat(out,
        "  var eth_acc = 0.0; var mcp_acc = 0.0; var is_pinned = false;\n"
        "  let bx_min = max(0, i32(ix) - 2); let bx_max = min(i32(nx) - 3, i32(ix));\n"
        "  let by_min = max(0, i32(iy) - 2); let by_max = min(i32(ny) - 3, i32(iy));\n"
        "  let bz_min = max(0, i32(iz) - 2); let bz_max = min(i32(nz) - 3, i32(iz));\n"
        "  for (var bz = bz_min; bz <= bz_max; bz = bz + 1) {\n"
        "    let c_off = u32(i32(iz) - bz);\n"
        "    for (var by = by_min; by <= by_max; by = by + 1) {\n"
        "      let b_off = u32(i32(iy) - by);\n"
        "      for (var bx = bx_min; bx <= bx_max; bx = bx + 1) {\n"
        "        let aid = ss_dir_lookup_o1(vec3<i32>(bx, by, bz), dir_len, tmin, tdims, lut_off);\n"
        "        if (aid == SS_DIR_INVALID_CELL) { continue; }\n"
        "        let a_off = u32(i32(ix) - bx);\n"
        "        let corner = (c_off * 3u + b_off) * 3u + a_off;\n"
    );
    if (use_sf64) {
        mbuf_cat(out,
            "        let ci = (aid * 27u + corner) * 3u;\n"
            "        if (ci + 2u >= cc_len) { continue; }\n"
            "        let c0 = cell_corners[ci]; let c1 = cell_corners[ci + 1u]; let c2 = cell_corners[ci + 2u];\n"
            "        px_acc = f64_add(px_acc, c0.xy); py_acc = f64_add(py_acc, c0.zw);\n"
            "        pz_acc = f64_add(pz_acc, c1.xy); m_acc = f64_add(m_acc, c1.zw);\n"
            "        eth_acc = eth_acc + bitcast<f32>(c2.x); mcp_acc = mcp_acc + bitcast<f32>(c2.y);\n"
            "        if (bitcast<f32>(c2.z) > 0.5) { is_pinned = true; }\n"
        );
    } else {
        mbuf_cat(out,
            "        let ci = (aid * 27u + corner) * 2u;\n"
            "        if (ci + 1u >= cc_len) { continue; }\n"
            "        let pm = cell_corners[ci]; let th = cell_corners[ci + 1u];\n"
            "        m_acc = m_acc + pm.w; p_acc = p_acc + pm.xyz;\n"
            "        eth_acc = eth_acc + th.x; mcp_acc = mcp_acc + th.y;\n"
            "        if (th.z > 0.5) { is_pinned = true; }\n"
        );
    }
    mbuf_cat(out, "      }\n    }\n  }\n");
    if (use_sf64) {
        mbuf_cat(out,
            "  let m = f64_to_f32(m_acc);\n"
            "  if (!(m > 1.0e-12)) {\n"
            "    grid_out[n_idx] = vec4<f32>(0.0);\n"
            "    grid_out[n_total + n_idx] = vec4<f32>(mp.fsi1.w, 0.0, 0.0, 0.0);\n"
            "    return;\n"
            "  }\n"
            "  var v = vec3<f32>(f64_to_f32(f64_div(px_acc, m_acc)), f64_to_f32(f64_div(py_acc, m_acc)), f64_to_f32(f64_div(pz_acc, m_acc)));\n"
        );
    } else {
        mbuf_cat(out,
            "  let m = m_acc;\n"
            "  if (!(m > 1.0e-12)) {\n"
            "    grid_out[n_idx] = vec4<f32>(0.0);\n"
            "    grid_out[n_total + n_idx] = vec4<f32>(mp.fsi1.w, 0.0, 0.0, 0.0);\n"
            "    return;\n"
            "  }\n"
            "  var v = p_acc / m;\n"
        );
    }
    mbuf_cat(out,
        "  if (!(abs(v.x) < 1.0e6 && abs(v.y) < 1.0e6 && abs(v.z) < 1.0e6)) { v = vec3<f32>(0.0); }\n"
        "  var t_node = mp.fsi1.w; var has_t = 0.0;\n"
        "  if (mcp_acc > 1.0e-30) { t_node = clamp(300.0 + (eth_acc / mcp_acc), 1.9, 10000.0); has_t = 1.0; }\n"
        "  if (is_pinned) {\n"
        "    grid_out[n_idx] = vec4<f32>(0.0, 0.0, 0.0, m);\n"
        "    grid_out[n_total + n_idx] = vec4<f32>(t_node, has_t, 1.0, 0.0);\n"
        "    return;\n"
        "  }\n"
        "  let dt = mp.origin_dt.w;\n"
        "  v.y = v.y + mp.spacing_g.w * dt;\n"
        "  v = v * exp(-max(0.0, mp.scale_fric.w) * dt);\n"
        "  let y_world = mp.origin_dt.y + f32(iy) * dy;\n"
        "  let mu = max(0.0, mp.scale_fric.z);\n"
        "  if ((iy <= 1u || y_world <= mp.scale_fric.y) && v.y < 0.0) {\n"
        "    let dv_n = -v.y; v.y = 0.0;\n"
        "    let vt_len = length(vec2<f32>(v.x, v.z));\n"
        "    if (vt_len > 1.0e-5) { let sc = max(0.0, 1.0 - mu * dv_n / vt_len); v.x = v.x * sc; v.z = v.z * sc; }\n"
        "  }\n"
        "  if (iy >= ny - 2u && v.y > 0.0) { v.y = 0.0; }\n"
        "  if (ix <= 1u && v.x < 0.0) { v.x = 0.0; }\n"
        "  if (ix >= nx - 2u && v.x > 0.0) { v.x = 0.0; }\n"
        "  if (iz <= 1u && v.z < 0.0) { v.z = 0.0; }\n"
        "  if (iz >= nz - 2u && v.z > 0.0) { v.z = 0.0; }\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let v_cap = min(65.0, 0.45 * dx_min / max(1.0e-6, dt));\n"
        "  let spd = length(v);\n"
        "  if (spd > v_cap) { v = v * (v_cap / spd); }\n"
        "  grid_out[n_idx] = vec4<f32>(v, m);\n"
        "  grid_out[n_total + n_idx] = vec4<f32>(t_node, has_t, 0.0, 0.0);\n"
        "}\n\n"
    );

    /* Module 5: SSE1 Cache-Coherent G2P + Eshkol Stefan Melting/Boiling + SVD (5/8 storage bufs!) */
    mbuf_cat(out,
        "// === MODULE: sse1_g2p_svd ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> materials: array<UnifiedMatRow>;\n"
        "@group(0) @binding(2) var<storage, read> mpm_meta: array<UnifiedMpmMeta>;\n"
        "@group(0) @binding(3) var<storage, read> ss_dir: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read> grid_out: array<vec4<f32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> p_soa: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_sse1_g2p_svd(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let si = gid.x; let cap = mp.counts.x;\n"
        "  let dir_len = arrayLength(&ss_dir);\n"
        "  if (si >= cap || dir_len < 48u || !ss_dir_header_ok(ss_dir[0u], ss_dir[1u], ss_dir[2u])) { return; }\n"
        "  let aux = ss_dir_aux_safe(dir_len, ss_dir[32u], ss_dir[17u]);\n"
        "  if (aux == SS_DIR_INVALID_CELL || ss_dir[aux] != SS_TILE_AUX_MAGIC_U32) { return; }\n"
        "  let n_members = ss_dir[aux + 15u];\n"
        "  if (si >= n_members) { return; }\n"
        "  let mem_base = ss_dir[31u];\n"
        "  if (mem_base > dir_len || si >= dir_len - mem_base) { return; }\n"
        "  let pi = ss_dir[mem_base + si];\n"
        "  if (pi >= cap) { return; }\n"
        "  let pos_m = p_soa[pi]; let mass = pos_m.w;\n"
        "  if (mass <= 0.0) { return; }\n"
        "  let vel_v0 = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "  let mt = mpm_meta[pi];\n"
        "  let mat = materials[min(mt.mat_id, max(1u, arrayLength(&materials)) - 1u)];\n"
        "  let rho0 = max(100.0, mat.mech.x); let k_mat = max(1.0e8, mat.mech.y);\n"
        "  let g_mat = max(0.0, mat.mech.z); let sig_y0 = max(1.0e5, mat.mech.w);\n"
        "  let t_melt = max(250.0, mat.thermo.x); let t_boil = max(t_melt + 50.0, mat.thermo.y);\n"
        "  let cp_mat = max(120.0, mat.thermo.z); let k_th = max(0.1, mat.thermo.w);\n"
        "  let dh_fus = max(2.0e4, mat.phase.x);\n"
        "  let dt = mp.origin_dt.w;\n"
        "  let dx = mp.spacing_g.x; let dy = mp.spacing_g.y; let dz = mp.spacing_g.z;\n"
        "  let dx_min = min(dx, min(dy, dz));\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let n_total = mp.grid_dims.w;\n"
        "  let gx = clamp((pos_m.x - mp.origin_dt.x) / dx, 1.1, f32(nx) - 2.1);\n"
        "  let gy = clamp((pos_m.y - mp.origin_dt.y) / dy, 1.1, f32(ny) - 2.1);\n"
        "  let gz = clamp((pos_m.z - mp.origin_dt.z) / dz, 1.1, f32(nz) - 2.1);\n"
        "  let bx = i32(clamp(i32(floor(gx - 0.5)), 0, i32(nx) - 3));\n"
        "  let by = i32(clamp(i32(floor(gy - 0.5)), 0, i32(ny) - 3));\n"
        "  let bz = i32(clamp(i32(floor(gz - 0.5)), 0, i32(nz) - 3));\n"
        "  let fx = gx - f32(bx); let fy = gy - f32(by); let fz = gz - f32(bz);\n"
        "  let wx = bspline_w(fx); let wy = bspline_w(fy); let wz = bspline_w(fz);\n"
        "  let inv_d_scale = vec3<f32>(4.0 / (dx * dx), 4.0 / (dy * dy), 4.0 / (dz * dz));\n"
        "  var v_new = vec3<f32>(0.0);\n"
        "  var c0 = vec3<f32>(0.0); var c1 = vec3<f32>(0.0); var c2 = vec3<f32>(0.0);\n"
        "  var t_grid_sum = 0.0; var t_w_sum = 0.0;\n"
        "  for (var a = 0; a < 3; a = a + 1) {\n"
        "    let ix = u32(bx + a); let wa = wx[a];\n"
        "    for (var b_i = 0; b_i < 3; b_i = b_i + 1) {\n"
        "      let iy = u32(by + b_i); let wab = wa * wy[b_i];\n"
        "      for (var c = 0; c < 3; c = c + 1) {\n"
        "        let iz = u32(bz + c); let w = wab * wz[c];\n"
        "        if (w <= 0.0) { continue; }\n"
        "        let n_idx = (iz * ny + iy) * nx + ix;\n"
        "        let vn = grid_out[n_idx].xyz; let gth = grid_out[n_total + n_idx];\n"
        "        v_new = v_new + w * vn;\n"
        "        let dd = vec3<f32>((f32(a) - fx) * dx, (f32(b_i) - fy) * dy, (f32(c) - fz) * dz) * inv_d_scale * w;\n"
        "        c0 = c0 + vn * dd.x; c1 = c1 + vn * dd.y; c2 = c2 + vn * dd.z;\n"
        "        if (gth.y > 0.5) { t_grid_sum = t_grid_sum + w * gth.x; t_w_sum = t_w_sum + w; }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  var melt_f = clamp(sth.x, 0.0, 1.0); var dmg = clamp(sth.y, 0.0, 1.0);\n"
        "  var eq_pl = max(0.0, sth.z); var t_p = max(1.9, sth.w);\n"
        "  let dh_vap = max(0.0, mat.phase.y);\n"
        "  var vap_f = clamp(p_soa[6u * cap + pi].w, 0.0, 1.0);\n"
        "  let h_sol = cp_mat * t_melt;\n"
        "  let h_boil = cp_mat * t_boil + dh_fus;\n"
        "  var h_cur = cp_mat * t_p + melt_f * dh_fus + vap_f * dh_vap;\n"
        "  if (t_w_sum > 1.0e-4) {\n"
        "    let cond_frac = eshkol_fourier_cond_alpha(k_th, rho0, cp_mat, dt, dx_min);\n"
        "    h_cur = max(cp_mat * 1.9, h_cur + cp_mat * ((t_grid_sum / t_w_sum) - t_p) * cond_frac);\n"
        "  }\n"
        "  melt_f = clamp(eshkol_stefan_melt_fraction(h_cur, h_sol, dh_fus), 0.0, 1.0);\n"
        "  if (dh_vap > 0.0 && h_cur > h_boil) {\n"
        "    vap_f = clamp((h_cur - h_boil) / dh_vap, 0.0, 1.0);\n"
        "  } else {\n"
        "    vap_f = 0.0;\n"
        "  }\n"
        "  t_p = clamp((h_cur - melt_f * dh_fus - vap_f * dh_vap) / cp_mat, 1.9, 10000.0);\n"
        "  /* Default-OFF explicit buoyancy gate (mp.interact0.y == 0.0 preserves strict momentum conservation) */\n"
        "  if (mp.interact0.y > 0.0 && t_p > t_boil && melt_f > 0.9) {\n"
        "    v_new.y = v_new.y + min(12.0, (t_p - t_boil) * mp.interact0.y) * dt;\n"
        "  }\n"
        "  let eye = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));\n"
        "  let is_pinned = ((mt.flags & 1u) != 0u) && (melt_f < 0.55);\n"
        "  let rep_w = max(p_soa[5u * cap + pi].w, max(1.0, mp.interact0.x));\n"
        "  if (is_pinned) {\n"
        "    p_soa[cap + pi] = vec4<f32>(0.0, 0.0, 0.0, vel_v0.w);\n"
        "    p_soa[2u * cap + pi] = vec4<f32>(melt_f, dmg, eq_pl, t_p);\n"
        "    p_soa[3u * cap + pi] = vec4<f32>(1.0, 0.0, 0.0, 1.0);\n"
        "    p_soa[4u * cap + pi] = vec4<f32>(0.0, 1.0, 0.0, p_soa[4u * cap + pi].w);\n"
        "    p_soa[5u * cap + pi] = vec4<f32>(0.0, 0.0, 1.0, rep_w);\n"
        "    p_soa[6u * cap + pi] = vec4<f32>(0.0, 0.0, 0.0, vap_f); p_soa[7u * cap + pi] = vec4<f32>(0.0); p_soa[8u * cap + pi] = vec4<f32>(0.0);\n"
        "    return;\n"
        "  }\n"
        "  var pos_new = pos_m.xyz + v_new * dt;\n"
        "  let xmin = mp.origin_dt.x + 1.15 * dx; let xmax = mp.origin_dt.x + (f32(nx) - 2.15) * dx;\n"
        "  let ymin = max(mp.scale_fric.y, mp.origin_dt.y + 1.15 * dy); let ymax = mp.origin_dt.y + (f32(ny) - 2.15) * dy;\n"
        "  let zmin = mp.origin_dt.z + 1.15 * dz; let zmax = mp.origin_dt.z + (f32(nz) - 2.15) * dz;\n"
        "  if (pos_new.x < xmin) { pos_new.x = xmin; v_new.x = max(0.0, v_new.x); }\n"
        "  else if (pos_new.x > xmax) { pos_new.x = xmax; v_new.x = min(0.0, v_new.x); }\n"
        "  if (pos_new.y < ymin) { pos_new.y = ymin; v_new.y = max(0.0, v_new.y); }\n"
        "  else if (pos_new.y > ymax) { pos_new.y = ymax; v_new.y = min(0.0, v_new.y); }\n"
        "  if (pos_new.z < zmin) { pos_new.z = zmin; v_new.z = max(0.0, v_new.z); }\n"
        "  else if (pos_new.z > zmax) { pos_new.z = zmax; v_new.z = min(0.0, v_new.z); }\n"
        "  let F_old = mat3x3<f32>(p_soa[3u * cap + pi].xyz, p_soa[4u * cap + pi].xyz, p_soa[5u * cap + pi].xyz);\n"
        "  let I_dtC = mat3x3<f32>(eye[0] + dt * c0, eye[1] + dt * c1, eye[2] + dt * c2);\n"
        "  var F_new = I_dtC * F_old;\n"
        "  let det_trial = mat3_det(F_new);\n"
        "  let J_new = select(0.35, clamp(det_trial, 0.35, 3.0), det_trial > 0.05);\n"
        "  if (melt_f >= 0.65 || !(det_trial > 0.05)) {\n"
        "    let s_iso = pow(J_new, 1.0 / 3.0);\n"
        "    F_new = mat3x3<f32>(vec3<f32>(s_iso, 0.0, 0.0), vec3<f32>(0.0, s_iso, 0.0), vec3<f32>(0.0, 0.0, s_iso));\n"
        "  } else if (g_mat > 0.0) {\n"
        "    let m_mat = k_mat + 1.3333333 * g_mat;\n"
        "    let cfl_r = dx_min / max(1.0e-5, dt);\n"
        "    let stiff_scale = min(1.0, (0.14 * rho0 * cfl_r * cfl_r) / max(1.0e5, m_mat));\n"
        "    let g_num = g_mat * stiff_scale;\n"
        "    let R = svd3x3_polar_rot(F_new);\n"
        "    let U_sym = transpose(R) * F_new;\n"
        "    let tr_e = (U_sym[0].x + U_sym[1].y + U_sym[2].z - 3.0) * (1.0 / 3.0);\n"
        "    let d0 = vec3<f32>(U_sym[0].x - 1.0 - tr_e, U_sym[0].y, U_sym[0].z);\n"
        "    let d1 = vec3<f32>(U_sym[1].x, U_sym[1].y - 1.0 - tr_e, U_sym[1].z);\n"
        "    let d2 = vec3<f32>(U_sym[2].x, U_sym[2].y, U_sym[2].z - 1.0 - tr_e);\n"
        "    let dev_norm = sqrt(max(0.0, dot(d0, d0) + dot(d1, d1) + dot(d2, d2)));\n"
        "    let eps_y = sig_y0 / max(1.0e5, 2.0 * max(1.0e5, g_num));\n"
        "    if (dev_norm > eps_y && dev_norm > 1.0e-6) {\n"
        "      let shrink = eps_y / dev_norm;\n"
        "      eq_pl = eq_pl + (dev_norm - eps_y);\n"
        "      let U_ret = mat3x3<f32>(\n"
        "        vec3<f32>(1.0 + tr_e + d0.x * shrink, d0.y * shrink, d0.z * shrink),\n"
        "        vec3<f32>(d1.x * shrink, 1.0 + tr_e + d1.y * shrink, d1.z * shrink),\n"
        "        vec3<f32>(d2.x * shrink, d2.y * shrink, 1.0 + tr_e + d2.z * shrink)\n"
        "      );\n"
        "      F_new = R * U_ret;\n"
        "    }\n"
        "  }\n"
        "  p_soa[pi] = vec4<f32>(pos_new, mass);\n"
        "  p_soa[cap + pi] = vec4<f32>(v_new, vel_v0.w);\n"
        "  p_soa[2u * cap + pi] = vec4<f32>(melt_f, dmg, eq_pl, t_p);\n"
        "  p_soa[3u * cap + pi] = vec4<f32>(F_new[0], J_new);\n"
        "  p_soa[4u * cap + pi] = vec4<f32>(F_new[1], p_soa[4u * cap + pi].w);\n"
        "  p_soa[5u * cap + pi] = vec4<f32>(F_new[2], rep_w);\n"
        "  p_soa[6u * cap + pi] = vec4<f32>(c0, vap_f);\n"
        "  p_soa[7u * cap + pi] = vec4<f32>(c1, 0.0);\n"
        "  p_soa[8u * cap + pi] = vec4<f32>(c2, 0.0);\n"
        "}\n\n"
    );

    /* Module 6: Direct Sparse-Brick Atlas Emitter for webgpu-marching-cubes (race-free atomicStore, 26-neighbor, non-mult-of-8 safe, <= 4 storage bufs!) */
    mbuf_cat(out,
        "// === MODULE: sparse_brick_clear ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read_write> brick_dir: array<atomic<u32>>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_brick_clear(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x < arrayLength(&brick_dir)) { atomicStore(&brick_dir[gid.x], 0u); }\n"
        "}\n\n"
        "// === MODULE: sparse_brick_mark ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> grid_out: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> brick_dir: array<atomic<u32>>;\n\n"
        "@compute @workgroup_size(4, 4, 4)\n"
        "fn mpm_brick_mark(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }\n"
        "  let n_idx = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "  if (!(grid_out[n_idx].w > 1.0e-7)) { return; }\n"
        "  let bcx = (nx + 7u) / 8u; let bcy = (ny + 7u) / 8u; let bcz = (nz + 7u) / 8u;\n"
        "  let bx = gid.x / 8u; let by = gid.y / 8u; let bz = gid.z / 8u;\n"
        "  let lx = gid.x % 8u; let ly = gid.y % 8u; let lz = gid.z % 8u;\n"
        "  let dx_lo = select(0, -1, lx == 0u && bx > 0u);\n"
        "  let dx_hi = select(0, 1, lx == 7u && bx + 1u < bcx);\n"
        "  let dy_lo = select(0, -1, ly == 0u && by > 0u);\n"
        "  let dy_hi = select(0, 1, ly == 7u && by + 1u < bcy);\n"
        "  let dz_lo = select(0, -1, lz == 0u && bz > 0u);\n"
        "  let dz_hi = select(0, 1, lz == 7u && bz + 1u < bcz);\n"
        "  let dir_len = arrayLength(&brick_dir);\n"
        "  /* Mark brick + full 26-neighbor face/edge/corner boundary bricks atomically */\n"
        "  for (var oz = dz_lo; oz <= dz_hi; oz = oz + 1) {\n"
        "    let nbz = u32(i32(bz) + oz);\n"
        "    for (var oy = dy_lo; oy <= dy_hi; oy = oy + 1) {\n"
        "      let nby = u32(i32(by) + oy);\n"
        "      for (var ox = dx_lo; ox <= dx_hi; ox = ox + 1) {\n"
        "        let nbx = u32(i32(bx) + ox);\n"
        "        let nbidx = nbx + bcx * (nby + bcy * nbz);\n"
        "        if (nbidx < dir_len) { atomicStore(&brick_dir[nbidx], 1u); }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n\n"
        "// === MODULE: sparse_brick_alloc ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read_write> brick_dir: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> active_brick_rows: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read_write> cand_indirect: array<u32>;\n\n"
        "var<workgroup> sh_brick: array<u32, 64>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn mpm_brick_alloc(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  let n_bricks = arrayLength(&brick_dir);\n"
        "  let max_rows = arrayLength(&active_brick_rows) / 16u;\n"
        "  var running = 0u;\n"
        "  for (var base = 0u; base < n_bricks; base = base + 64u) {\n"
        "    let idx = base + tid;\n"
        "    var flag = 0u;\n"
        "    if (idx < n_bricks && brick_dir[idx] != 0u) { flag = 1u; }\n"
        "    sh_brick[tid] = flag;\n"
        "    workgroupBarrier();\n"
        "    /* Inclusive scan in workgroup SRAM (64 threads, zero serial WG(1)) */\n"
        "    for (var off = 1u; off < 64u; off = off << 1u) {\n"
        "      var add_v = 0u;\n"
        "      if (tid >= off) { add_v = sh_brick[tid - off]; }\n"
        "      workgroupBarrier();\n"
        "      sh_brick[tid] = sh_brick[tid] + add_v;\n"
        "      workgroupBarrier();\n"
        "    }\n"
        "    if (idx < n_bricks) {\n"
        "      let excl = running + sh_brick[tid] - flag;\n"
        "      if (flag != 0u && excl < max_rows) {\n"
        "        brick_dir[idx] = excl;\n"
        "        active_brick_rows[excl * 16u + 7u] = excl * 512u;\n"
        "      } else {\n"
        "        brick_dir[idx] = 0xffffffffu;\n"
        "      }\n"
        "    }\n"
        "    running = min(max_rows, running + sh_brick[63u]);\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    /* 512 candidate voxels/active brick / WORKGROUP_SIZE(32) = 16 workgroups/brick */\n"
        "    cand_indirect[0u] = running * 16u;\n"
        "    cand_indirect[1u] = 1u;\n"
        "    cand_indirect[2u] = 1u;\n"
        "    cand_indirect[3u] = running;\n"
        "  }\n"
        "}\n\n"
        "// === MODULE: sparse_brick_pack ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> grid_out: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> brick_dir: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read_write> atlas: array<f32>;\n"
        "@group(0) @binding(4) var<storage, read_write> cand_voxels: array<u32>;\n\n"
        "@compute @workgroup_size(4, 4, 4)\n"
        "fn mpm_brick_pack(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = mp.grid_dims.x; let ny = mp.grid_dims.y; let nz = mp.grid_dims.z;\n"
        "  let bcx = (nx + 7u) / 8u; let bcy = (ny + 7u) / 8u; let bcz = (nz + 7u) / 8u;\n"
        "  if (gid.x >= bcx * 8u || gid.y >= bcy * 8u || gid.z >= bcz * 8u) { return; }\n"
        "  let bx = gid.x / 8u; let by = gid.y / 8u; let bz = gid.z / 8u;\n"
        "  let bidx = bx + bcx * (by + bcy * bz);\n"
        "  if (bidx >= arrayLength(&brick_dir)) { return; }\n"
        "  let ab = brick_dir[bidx];\n"
        "  if (ab == 0xffffffffu) { return; }\n"
        "  let lx = gid.x % 8u; let ly = gid.y % 8u; let lz = gid.z % 8u;\n"
        "  let local_cell = lx + 8u * (ly + 8u * lz);\n"
        "  let atlas_cell = ab * 512u + local_cell;\n"
        "  let in_bounds = (gid.x < nx) && (gid.y < ny) && (gid.z < nz);\n"
        "  var scalar_v = 0.0;\n"
        "  if (in_bounds) {\n"
        "    let n_idx = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "    let rep_scale = max(1.0, mp.interact0.x);\n"
        "    let mass_ref = max(1.0e-6, mp.scale_fric.x * rep_scale);\n"
        "    scalar_v = clamp(grid_out[n_idx].w / mass_ref, 0.0, 8.0);\n"
        "  }\n"
        "  if (atlas_cell * 8u < arrayLength(&atlas)) { atlas[atlas_cell * 8u] = scalar_v; }\n"
        "  if (atlas_cell < arrayLength(&cand_voxels)) {\n"
        "    if (in_bounds && gid.x + 1u < nx && gid.y + 1u < ny && gid.z + 1u < nz) {\n"
        "      cand_voxels[atlas_cell] = gid.x + (nx - 1u) * (gid.y + (ny - 1u) * gid.z);\n"
        "    } else {\n"
        "      cand_voxels[atlas_cell] = 0xffffffffu;\n"
        "    }\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 7: Conservation & Representative-Sampling Telemetry Reduction */
    mbuf_cat(out,
        "// === MODULE: reduce_pass1 ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> p_soa: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;\n\n"
        "var<workgroup> red_a: array<vec4<f32>, 256>;\n"
        "var<workgroup> red_b: array<vec4<f32>, 256>;\n"
        "var<workgroup> red_c: array<vec4<f32>, 256>;\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_reduce_pass1(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let pi = wgid.x * 256u + tid; let cap = mp.counts.x;\n"
        "  var va = vec4<f32>(0.0); var vb = vec4<f32>(0.0); var vc = vec4<f32>(0.0);\n"
        "  if (pi < cap) {\n"
        "    let pm = p_soa[pi];\n"
        "    if (pm.w > 0.0) {\n"
        "      let vv = p_soa[cap + pi]; let sth = p_soa[2u * cap + pi];\n"
        "      let rep_w = max(p_soa[5u * cap + pi].w, max(1.0, mp.interact0.x));\n"
        "      let m_eff = eshkol_rep_mass_scale(pm.w, rep_w);\n"
        "      let mf = clamp(sth.x, 0.0, 1.0); let dm = clamp(sth.y, 0.0, 1.0);\n"
        "      va = vec4<f32>(1.0, m_eff, 0.5 * m_eff * dot(vv.xyz, vv.xyz), sth.w);\n"
        "      vb = vec4<f32>(m_eff * vv.x, m_eff * vv.y, m_eff * vv.z, m_eff * mf);\n"
        "      vc = vec4<f32>(select(0.0, 1.0, mf >= 0.5), rep_w, dm, sth.z);\n"
        "    }\n"
        "  }\n"
        "  red_a[tid] = va; red_b[tid] = vb; red_c[tid] = vc;\n"
        "  for (var s = 128u; s > 0u; s = s >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < s) {\n"
        "      let oa = red_a[tid + s]; let oc = red_c[tid + s];\n"
        "      red_a[tid] = vec4<f32>(red_a[tid].x + oa.x, red_a[tid].y + oa.y, red_a[tid].z + oa.z, max(red_a[tid].w, oa.w));\n"
        "      red_b[tid] = red_b[tid] + red_b[tid + s];\n"
        "      red_c[tid] = vec4<f32>(red_c[tid].x + oc.x, red_c[tid].y + oc.y, max(red_c[tid].z, oc.z), max(red_c[tid].w, oc.w));\n"
        "    }\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    partials[wgid.x * 3u] = red_a[0u]; partials[wgid.x * 3u + 1u] = red_b[0u]; partials[wgid.x * 3u + 2u] = red_c[0u];\n"
        "  }\n"
        "}\n\n"
        "// === MODULE: reduce_pass2 ===\n"
        "@group(0) @binding(0) var<uniform> mp: MpmParams;\n"
        "@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> metrics_out: array<vec4<f32>>;\n\n"
        "var<workgroup> r2_a: array<vec4<f32>, 256>;\n"
        "var<workgroup> r2_b: array<vec4<f32>, 256>;\n"
        "var<workgroup> r2_c: array<vec4<f32>, 256>;\n\n"
        "@compute @workgroup_size(256)\n"
        "fn mpm_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x; let n_wg = (mp.counts.x + 255u) / 256u;\n"
        "  var va = vec4<f32>(0.0); var vb = vec4<f32>(0.0); var vc = vec4<f32>(0.0);\n"
        "  for (var i = tid; i < n_wg; i = i + 256u) {\n"
        "    let pa = partials[i * 3u]; let pb = partials[i * 3u + 1u]; let pc = partials[i * 3u + 2u];\n"
        "    va = vec4<f32>(va.x + pa.x, va.y + pa.y, va.z + pa.z, max(va.w, pa.w));\n"
        "    vb = vb + pb;\n"
        "    vc = vec4<f32>(vc.x + pc.x, vc.y + pc.y, max(vc.z, pc.z), max(vc.w, pc.w));\n"
        "  }\n"
        "  r2_a[tid] = va; r2_b[tid] = vb; r2_c[tid] = vc;\n"
        "  for (var s = 128u; s > 0u; s = s >> 1u) {\n"
        "    workgroupBarrier();\n"
        "    if (tid < s) {\n"
        "      let oa = r2_a[tid + s]; let oc = r2_c[tid + s];\n"
        "      r2_a[tid] = vec4<f32>(r2_a[tid].x + oa.x, r2_a[tid].y + oa.y, r2_a[tid].z + oa.z, max(r2_a[tid].w, oa.w));\n"
        "      r2_b[tid] = r2_b[tid] + r2_b[tid + s];\n"
        "      r2_c[tid] = vec4<f32>(r2_c[tid].x + oc.x, r2_c[tid].y + oc.y, max(r2_c[tid].z, oc.z), max(r2_c[tid].w, oc.w));\n"
        "    }\n"
        "  }\n"
        "  if (tid == 0u) { metrics_out[0u] = r2_a[0u]; metrics_out[1u] = r2_b[0u]; metrics_out[2u] = r2_c[0u]; }\n"
        "}\n"
    );
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

EshkolWgslStatus eshkol_emit_mpm_c99(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !spec->iso_stiffness_expr || !out) return EWGSL_ERR_INVALID_ARG;
    mbuf_cat(out,
        "/* Emitted by ULG 2.0 Eshkol Law-Kernel Multi-Target Emitter (-std=c99 -ffp-contract=off) */\n"
        "#ifndef ULG_EMITTED_MPM_C99_H\n"
        "#define ULG_EMITTED_MPM_C99_H\n"
        "#include <math.h>\n"
        "#include <stdint.h>\n\n"
        "static inline double eshkol_iso_pressure_f64(double J, double k_vol) {\n  return "
    );
    EshkolWgslStatus st = emit_c_style_expr(spec->iso_pressure_expr, "", 0, out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out, ";\n}\n\nstatic inline double eshkol_iso_stiffness_f64(double J, double k_vol) {\n  return ");
    st = emit_c_style_expr(spec->iso_stiffness_expr, "", 0, out);
    if (st != EWGSL_OK) return st;
    if (spec->tait_pressure_expr) {
        mbuf_cat(out, ";\n}\n\nstatic inline double eshkol_tait_pressure_f64(double j_val, double stiffnessPa, double gamma) {\n  return ");
        st = emit_c_style_expr(spec->tait_pressure_expr, "", 0, out);
        if (st != EWGSL_OK) return st;
    }
    if (spec->stefan_melt_expr) {
        mbuf_cat(out, ";\n}\n\nstatic inline double eshkol_stefan_melt_f64(double h_spec, double h_sol, double dh_fus) {\n  return ");
        st = emit_c_style_expr(spec->stefan_melt_expr, "", 0, out);
        if (st != EWGSL_OK) return st;
    }
    if (spec->fourier_alpha_expr) {
        mbuf_cat(out, ";\n}\n\nstatic inline double eshkol_fourier_alpha_f64(double k_th, double rho0, double cp_mat, double dt, double dx_min) {\n  return ");
        st = emit_c_style_expr(spec->fourier_alpha_expr, "", 0, out);
        if (st != EWGSL_OK) return st;
    }
    if (spec->rep_mass_expr) {
        mbuf_cat(out, ";\n}\n\nstatic inline double eshkol_rep_mass_f64(double mass_phys, double rep_count) {\n  return ");
        st = emit_c_style_expr(spec->rep_mass_expr, "", 0, out);
        if (st != EWGSL_OK) return st;
    }
    mbuf_cat(out, ";\n}\n\n#endif /* ULG_EMITTED_MPM_C99_H */\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Target 4: Native NVIDIA CUDA (.cu) — Complete 14-Kernel MLS-MPM Pipeline
 *           f32 fast + native hardware IEEE-754 FP64 (constitutive + P2G + reduce)
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_mpm_cuda(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !out) return EWGSL_ERR_INVALID_ARG;
    const int use_f64 = (spec->precision == EMPM_PREC_SF64);
    const int do_sort = spec->enable_cell_sort ? 1 : 0;

    mbuf_cat(out,
        "// ============================================================================\n"
        "// ULG 2.0 Eshkol Multi-Target GPU Law Emitter — NVIDIA CUDA (.cu)\n"
        "// Complete 14-Kernel Self-Contained MLS-MPM Pipeline + 5 Dynamic .esk Laws\n"
        "// Native hardware IEEE-754 binary64 (double) laws & accumulation when SF64.\n"
        "// ============================================================================\n"
        "#include <stdint.h>\n"
        "#include <math.h>\n\n"
        "static __device__ __forceinline__ float ulg_minf(float a, float b) { return fminf(a, b); }\n"
        "static __device__ __forceinline__ float ulg_maxf(float a, float b) { return fmaxf(a, b); }\n"
        "static __device__ __forceinline__ float ulg_clampf(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }\n"
        "static __device__ __forceinline__ float ulg_mixf(float a, float b, float t) { return a + (b - a) * t; }\n"
        "static __device__ __forceinline__ float ulg_smoothstep(float e0, float e1, float x) {\n"
        "  float t = ulg_clampf((x - e0) / (e1 - e0), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t);\n"
        "}\n"
        "static __device__ __forceinline__ uint32_t ulg_pad_idx(uint32_t i) { return i + (i >> 5u); }\n\n"
        "struct __align__(16) UlgMpmParamsCuda {\n"
        "  uint4 grid_dims, counts;\n"
        "  float4 origin_dt, spacing_g, scale_fric, fsi0, fsi1, heat0, heat1;\n"
        "  uint4 spawn_cfg; float4 obs0; uint4 melt_cfg; float4 interact0, interact1;\n"
        "};\n"
        "struct __align__(16) UlgUnifiedMatRowCuda {\n"
        "  float4 mech, thermo, phase, em, nuc, nuc2, pbr0, pbr1;\n"
        "};\n"
        "struct __align__(16) UlgUnifiedMpmMetaCuda {\n"
        "  uint32_t mat_id, body_id, flags, source_elem_idx;\n"
        "};\n"
        "struct __align__(16) UlgUnifiedMpmParticleAoSCuda {\n"
        "  float4 pos_m, vel_v0, f0_j, f1_ep, f2_r, c0_mf, c1_dm, c2_t;\n"
        "};\n"
        "struct __align__(16) UlgMat3Cuda { float3 c0, c1, c2; };\n\n"
        "static __device__ __forceinline__ float3 ulg_add3(float3 a, float3 b) { return make_float3(a.x+b.x, a.y+b.y, a.z+b.z); }\n"
        "static __device__ __forceinline__ float3 ulg_sub3(float3 a, float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }\n"
        "static __device__ __forceinline__ float3 ulg_mul3(float3 a, float s) { return make_float3(a.x*s, a.y*s, a.z*s); }\n"
        "static __device__ __forceinline__ float ulg_dot3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }\n"
        "static __device__ __forceinline__ float3 ulg_cross3(float3 a, float3 b) {\n"
        "  return make_float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);\n"
        "}\n"
        "static __device__ __forceinline__ float ulg_len3(float3 a) { return sqrtf(ulg_dot3(a, a)); }\n"
        "static __device__ __forceinline__ float ulg_mat3_det(UlgMat3Cuda m) { return ulg_dot3(m.c0, ulg_cross3(m.c1, m.c2)); }\n"
        "static __device__ __forceinline__ float3 ulg_mat3_mv(UlgMat3Cuda m, float3 v) {\n"
        "  return ulg_add3(ulg_add3(ulg_mul3(m.c0, v.x), ulg_mul3(m.c1, v.y)), ulg_mul3(m.c2, v.z));\n"
        "}\n"
        "static __device__ __forceinline__ UlgMat3Cuda ulg_mat3_mul(UlgMat3Cuda a, UlgMat3Cuda b) {\n"
        "  UlgMat3Cuda r; r.c0 = ulg_mat3_mv(a, b.c0); r.c1 = ulg_mat3_mv(a, b.c1); r.c2 = ulg_mat3_mv(a, b.c2); return r;\n"
        "}\n"
        "static __device__ __forceinline__ UlgMat3Cuda ulg_mat3_T(UlgMat3Cuda m) {\n"
        "  UlgMat3Cuda t; t.c0 = make_float3(m.c0.x, m.c1.x, m.c2.x);\n"
        "  t.c1 = make_float3(m.c0.y, m.c1.y, m.c2.y); t.c2 = make_float3(m.c0.z, m.c1.z, m.c2.z); return t;\n"
        "}\n"
        "static __device__ __forceinline__ float3 ulg_bspline_w(float f) {\n"
        "  float a = 1.5f - f, b = f - 1.0f, c = f - 0.5f;\n"
        "  return make_float3(0.5f * a * a, 0.75f - b * b, 0.5f * c * c);\n"
        "}\n\n"
    );

    EshkolWgslStatus st = EWGSL_OK;
    if (use_f64) {
        /* Promote constitutive laws (Neo-Hookean & Tait EOS) to native hardware FP64 (double) */
        mbuf_cat(out, "static __device__ __forceinline__ double eshkol_iso_pressure(double J, double k_vol) {\n  return ");
        st = emit_c_style_expr(spec->iso_pressure_expr, NULL, 0, out);
        if (st != EWGSL_OK) return st;
        mbuf_cat(out, ";\n}\nstatic __device__ __forceinline__ double eshkol_tait_pressure(double j_val, double stiffnessPa, double gamma) {\n  return ");
        if (spec->tait_pressure_expr) {
            st = emit_c_style_expr(spec->tait_pressure_expr, NULL, 0, out);
            if (st != EWGSL_OK) return st;
        } else {
            mbuf_cat(out, "stiffnessPa * (pow(1.0 / j_val, gamma) - 1.0)");
        }
        mbuf_cat(out, ";\n}\n#define min(a, b) ulg_minf((a), (b))\n#define max(a, b) ulg_maxf((a), (b))\n");
    } else {
        mbuf_cat(out, "#define min(a, b) ulg_minf((a), (b))\n#define max(a, b) ulg_maxf((a), (b))\n");
        mbuf_cat(out, "static __device__ __forceinline__ float eshkol_iso_pressure(float J, float k_vol) {\n  return ");
        st = emit_c_style_expr(spec->iso_pressure_expr, NULL, 1, out);
        if (st != EWGSL_OK) return st;
        mbuf_cat(out, ";\n}\nstatic __device__ __forceinline__ float eshkol_tait_pressure(float j_val, float stiffnessPa, float gamma) {\n  return ");
        if (spec->tait_pressure_expr) {
            st = emit_c_style_expr(spec->tait_pressure_expr, NULL, 1, out);
            if (st != EWGSL_OK) return st;
        } else {
            mbuf_cat(out, "stiffnessPa * (powf(1.0f / j_val, gamma) - 1.0f)");
        }
        mbuf_cat(out, ";\n}\n");
    }

    mbuf_cat(out, "static __device__ __forceinline__ float eshkol_stefan_melt_fraction(float h_spec, float h_sol, float dh_fus) {\n  return ");
    if (spec->stefan_melt_expr) {
        st = emit_c_style_expr(spec->stefan_melt_expr, NULL, 1, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "ulg_clampf((h_spec - h_sol) / dh_fus, 0.0f, 1.0f)");
    }
    mbuf_cat(out, ";\n}\nstatic __device__ __forceinline__ float eshkol_fourier_cond_alpha(float k_th, float rho0, float cp_mat, float dt, float dx_min) {\n  return ");
    if (spec->fourier_alpha_expr) {
        st = emit_c_style_expr(spec->fourier_alpha_expr, NULL, 1, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "ulg_clampf(2.0f * ((k_th / (rho0 * cp_mat)) * dt) / (dx_min * dx_min), 0.0f, 0.20f)");
    }
    mbuf_cat(out, ";\n}\nstatic __device__ __forceinline__ float eshkol_rep_mass_scale(float mass_phys, float rep_count) {\n  return ");
    if (spec->rep_mass_expr) {
        st = emit_c_style_expr(spec->rep_mass_expr, NULL, 1, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "mass_phys * ulg_maxf(1.0f, rep_count)");
    }
    mbuf_cat(out, ";\n}\n#undef min\n#undef max\n\n");

    mbuf_cat(out,
        "static __device__ __forceinline__ UlgMat3Cuda ulg_svd3x3_polar_rot(UlgMat3Cuda F) {\n"
        "  UlgMat3Cuda eye = { make_float3(1.0f,0.0f,0.0f), make_float3(0.0f,1.0f,0.0f), make_float3(0.0f,0.0f,1.0f) };\n"
        "  float s00 = ulg_dot3(F.c0, F.c0), s11 = ulg_dot3(F.c1, F.c1), s22 = ulg_dot3(F.c2, F.c2);\n"
        "  float s01 = ulg_dot3(F.c0, F.c1), s02 = ulg_dot3(F.c0, F.c2), s12 = ulg_dot3(F.c1, F.c2);\n"
        "  float tr_s = s00 + s11 + s22;\n"
        "  if (!(tr_s > 1.0e-12f)) return eye;\n"
        "  float3 v0 = make_float3(1.0f,0.0f,0.0f), v1 = make_float3(0.0f,1.0f,0.0f), v2 = make_float3(0.0f,0.0f,1.0f);\n"
        "  for (int sw = 0; sw < 6; ++sw) {\n"
        "    if (fabsf(s01) > 1.0e-7f * (s00 + s11)) {\n"
        "      float tau = (s11 - s00) / (2.0f * s01);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau*tau))) : (-1.0f / (-tau + sqrtf(1.0f + tau*tau)));\n"
        "      float c = rsqrtf(1.0f + t*t), s = t * c;\n"
        "      float ns00 = c*c*s00 - 2.0f*s*c*s01 + s*s*s11, ns11 = s*s*s00 + 2.0f*s*c*s01 + c*c*s11;\n"
        "      float ns02 = c*s02 - s*s12, ns12 = s*s02 + c*s12;\n"
        "      s00 = ns00; s11 = ns11; s01 = 0.0f; s02 = ns02; s12 = ns12;\n"
        "      float3 nv0 = ulg_sub3(ulg_mul3(v0, c), ulg_mul3(v1, s)), nv1 = ulg_add3(ulg_mul3(v0, s), ulg_mul3(v1, c));\n"
        "      v0 = nv0; v1 = nv1;\n"
        "    }\n"
        "    if (fabsf(s02) > 1.0e-7f * (s00 + s22)) {\n"
        "      float tau = (s22 - s00) / (2.0f * s02);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau*tau))) : (-1.0f / (-tau + sqrtf(1.0f + tau*tau)));\n"
        "      float c = rsqrtf(1.0f + t*t), s = t * c;\n"
        "      float ns00 = c*c*s00 - 2.0f*s*c*s02 + s*s*s22, ns22 = s*s*s00 + 2.0f*s*c*s02 + c*c*s22;\n"
        "      float ns01 = c*s01 - s*s12, ns12 = s*s01 + c*s12;\n"
        "      s00 = ns00; s22 = ns22; s02 = 0.0f; s01 = ns01; s12 = ns12;\n"
        "      float3 nv0 = ulg_sub3(ulg_mul3(v0, c), ulg_mul3(v2, s)), nv2 = ulg_add3(ulg_mul3(v0, s), ulg_mul3(v2, c));\n"
        "      v0 = nv0; v2 = nv2;\n"
        "    }\n"
        "    if (fabsf(s12) > 1.0e-7f * (s11 + s22)) {\n"
        "      float tau = (s22 - s11) / (2.0f * s12);\n"
        "      float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau*tau))) : (-1.0f / (-tau + sqrtf(1.0f + tau*tau)));\n"
        "      float c = rsqrtf(1.0f + t*t), s = t * c;\n"
        "      float ns11 = c*c*s11 - 2.0f*s*c*s12 + s*s*s22, ns22 = s*s*s11 + 2.0f*s*c*s12 + c*c*s22;\n"
        "      float ns01 = c*s01 - s*s02, ns02 = s*s01 + c*s02;\n"
        "      s11 = ns11; s22 = ns22; s12 = 0.0f; s01 = ns01; s02 = ns02;\n"
        "      float3 nv1 = ulg_sub3(ulg_mul3(v1, c), ulg_mul3(v2, s)), nv2 = ulg_add3(ulg_mul3(v1, s), ulg_mul3(v2, c));\n"
        "      v1 = nv1; v2 = nv2;\n"
        "    }\n"
        "  }\n"
        "  UlgMat3Cuda V = { v0, v1, v2 };\n"
        "  if (ulg_mat3_det(V) < 0.0f) V.c2 = ulg_mul3(V.c2, -1.0f);\n"
        "  float3 b0 = ulg_mat3_mv(F, V.c0), b1 = ulg_mat3_mv(F, V.c1), b2 = ulg_mat3_mv(F, V.c2);\n"
        "  float n0 = ulg_len3(b0), n1 = ulg_len3(b1), n2 = ulg_len3(b2);\n"
        "  float n_ref = ulg_maxf(1.0e-6f, 1.0e-5f * sqrtf(tr_s));\n"
        "  bool g0 = n0 > n_ref, g1 = n1 > n_ref, g2 = n2 > n_ref;\n"
        "  float3 u0 = eye.c0, u1 = eye.c1, u2 = eye.c2;\n"
        "  if (g0 && g1 && g2) {\n"
        "    u0 = ulg_mul3(b0, 1.0f / n0);\n"
        "    float3 o1 = ulg_sub3(b1, ulg_mul3(u0, ulg_dot3(b1, u0))); u1 = ulg_mul3(o1, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(o1)));\n"
        "    float3 o2 = ulg_sub3(ulg_sub3(b2, ulg_mul3(u0, ulg_dot3(b2, u0))), ulg_mul3(u1, ulg_dot3(b2, u1)));\n"
        "    u2 = ulg_mul3(o2, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(o2)));\n"
        "  } else if (g0 && g1) {\n"
        "    u0 = ulg_mul3(b0, 1.0f / n0);\n"
        "    float3 o1 = ulg_sub3(b1, ulg_mul3(u0, ulg_dot3(b1, u0))); u1 = ulg_mul3(o1, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(o1)));\n"
        "    u2 = ulg_cross3(u0, u1);\n"
        "  } else if (g0 && g2) {\n"
        "    u0 = ulg_mul3(b0, 1.0f / n0);\n"
        "    float3 o2 = ulg_sub3(b2, ulg_mul3(u0, ulg_dot3(b2, u0))); u2 = ulg_mul3(o2, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(o2)));\n"
        "    u1 = ulg_cross3(u2, u0);\n"
        "  } else if (g1 && g2) {\n"
        "    u1 = ulg_mul3(b1, 1.0f / n1);\n"
        "    float3 o2 = ulg_sub3(b2, ulg_mul3(u1, ulg_dot3(b2, u1))); u2 = ulg_mul3(o2, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(o2)));\n"
        "    u0 = ulg_cross3(u1, u2);\n"
        "  } else if (g0) {\n"
        "    u0 = ulg_mul3(b0, 1.0f / n0);\n"
        "    float3 rv = (fabsf(u0.x) < 0.9f) ? make_float3(1.0f,0.0f,0.0f) : make_float3(0.0f,1.0f,0.0f);\n"
        "    float3 cr = ulg_cross3(u0, rv); u1 = ulg_mul3(cr, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(cr))); u2 = ulg_cross3(u0, u1);\n"
        "  } else if (g1) {\n"
        "    u1 = ulg_mul3(b1, 1.0f / n1);\n"
        "    float3 rv = (fabsf(u1.x) < 0.9f) ? make_float3(1.0f,0.0f,0.0f) : make_float3(0.0f,0.0f,1.0f);\n"
        "    float3 cr = ulg_cross3(u1, rv); u2 = ulg_mul3(cr, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(cr))); u0 = ulg_cross3(u1, u2);\n"
        "  } else if (g2) {\n"
        "    u2 = ulg_mul3(b2, 1.0f / n2);\n"
        "    float3 rv = (fabsf(u2.x) < 0.9f) ? make_float3(1.0f,0.0f,0.0f) : make_float3(0.0f,1.0f,0.0f);\n"
        "    float3 cr = ulg_cross3(u2, rv); u0 = ulg_mul3(cr, 1.0f / ulg_maxf(1.0e-8f, ulg_len3(cr))); u1 = ulg_cross3(u2, u0);\n"
        "  } else { return eye; }\n"
        "  UlgMat3Cuda U = { u0, u1, u2 };\n"
        "  if (ulg_mat3_det(U) < 0.0f) {\n"
        "    if (n0 <= n1 && n0 <= n2) U.c0 = ulg_mul3(U.c0, -1.0f);\n"
        "    else if (n1 <= n0 && n1 <= n2) U.c1 = ulg_mul3(U.c1, -1.0f);\n"
        "    else U.c2 = ulg_mul3(U.c2, -1.0f);\n"
        "  }\n"
        "  return ulg_mat3_mul(U, ulg_mat3_T(V));\n"
        "}\n\n"
    );

    if (use_f64) {
        mbuf_cat(out,
            "struct __align__(16) UlgCellCornerCuda { double px, py, pz, m; float eth, mcp, pin, pad; };\n\n"
        );
    } else {
        mbuf_cat(out,
            "struct __align__(16) UlgCellCornerCuda { float px, py, pz, m; float eth, mcp, pin, pad; };\n\n"
        );
    }

    /* Stage 1 & 2: AoS <-> Flat SoA Arena */
    mbuf_cat(out,
        "extern \"C\" __global__ void mpm_aos_to_soa_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const UlgUnifiedMpmParticleAoSCuda* __restrict__ aos_in,\n"
        "    float4* __restrict__ p_soa) {\n"
        "  uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x, cap = mp.counts.x;\n"
        "  if (pi >= cap) return;\n"
        "  UlgUnifiedMpmParticleAoSCuda p = aos_in[pi];\n"
        "  float rep_w = ulg_maxf(1.0f, mp.interact0.x);\n"
        "  p_soa[pi] = p.pos_m;\n"
        "  p_soa[cap + pi] = p.vel_v0;\n"
        "  p_soa[2u * cap + pi] = make_float4(p.c0_mf.w, p.c1_dm.w, p.f1_ep.w, p.c2_t.w);\n"
        "  p_soa[3u * cap + pi] = p.f0_j;\n"
        "  p_soa[4u * cap + pi] = make_float4(p.f1_ep.x, p.f1_ep.y, p.f1_ep.z, p.f2_r.w);\n"
        "  p_soa[5u * cap + pi] = make_float4(p.f2_r.x, p.f2_r.y, p.f2_r.z, rep_w);\n"
        "  p_soa[6u * cap + pi] = make_float4(p.c0_mf.x, p.c0_mf.y, p.c0_mf.z, 0.0f);\n"
        "  p_soa[7u * cap + pi] = make_float4(p.c1_dm.x, p.c1_dm.y, p.c1_dm.z, 0.0f);\n"
        "  p_soa[8u * cap + pi] = make_float4(p.c2_t.x, p.c2_t.y, p.c2_t.z, 0.0f);\n"
        "}\n\n"
        "extern \"C\" __global__ void mpm_soa_to_aos_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const float4* __restrict__ p_soa,\n"
        "    UlgUnifiedMpmParticleAoSCuda* __restrict__ aos_out) {\n"
        "  uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x, cap = mp.counts.x;\n"
        "  if (pi >= cap) return;\n"
        "  float4 pos_m = p_soa[pi], vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
        "  float4 f0_j = p_soa[3u * cap + pi], f1_r = p_soa[4u * cap + pi], f2_p = p_soa[5u * cap + pi];\n"
        "  float4 c0 = p_soa[6u * cap + pi], c1 = p_soa[7u * cap + pi], c2 = p_soa[8u * cap + pi];\n"
        "  UlgUnifiedMpmParticleAoSCuda out_p;\n"
        "  out_p.pos_m = pos_m;\n"
        "  out_p.vel_v0 = vel_v0;\n"
        "  out_p.f0_j = f0_j;\n"
        "  out_p.f1_ep = make_float4(f1_r.x, f1_r.y, f1_r.z, sth.z);\n"
        "  out_p.f2_r = make_float4(f2_p.x, f2_p.y, f2_p.z, f1_r.w);\n"
        "  out_p.c0_mf = make_float4(c0.x, c0.y, c0.z, sth.x);\n"
        "  out_p.c1_dm = make_float4(c1.x, c1.y, c1.z, sth.y);\n"
        "  out_p.c2_t = make_float4(c2.x, c2.y, c2.z, sth.w);\n"
        "  aos_out[pi] = out_p;\n"
        "}\n\n"
    );

    /* Stage 3 & 4: Bin Clear & Active-Cell Count */
    mbuf_cat(out,
        "extern \"C\" __global__ void mpm_bin_clear_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    uint32_t* __restrict__ cell_counts,\n"
        "    uint32_t* __restrict__ sorted_pidx,\n"
        "    uint32_t* __restrict__ active_meta,\n"
        "    uint32_t* __restrict__ cell_active_id) {\n"
        "  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (i == 0u) {\n"
        "    active_meta[0u] = 0u;\n"
        "    active_meta[1u] = 1u;\n"
        "    active_meta[2u] = 1u;\n"
        "  }\n"
        "  if (i < mp.grid_dims.w) {\n"
        "    cell_counts[i] = 0u;\n"
        "    cell_active_id[i] = 0xffffffffu;\n"
        "  }\n"
        "  if (i < mp.counts.x) {\n"
        "    sorted_pidx[i] = 0xffffffffu;\n"
        "  }\n"
        "}\n\n"
        "extern \"C\" __global__ void mpm_bin_count_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const float4* __restrict__ p_soa,\n"
        "    uint32_t* __restrict__ cell_counts,\n"
        "    uint32_t* __restrict__ active_meta,\n"
        "    uint32_t* __restrict__ active_cids,\n"
        "    uint32_t active_cids_cap,\n"
        "    uint32_t* __restrict__ cell_active_id) {\n"
        "  uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  float4 pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0f) return;\n"
        "  uint32_t nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  float gx = ulg_clampf((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = ulg_clampf((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = ulg_clampf((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1f, float(nz) - 2.1f);\n"
        "  int ibx = int(floorf(gx - 0.5f)); ibx = (ibx < 0) ? 0 : ((ibx > int(nx) - 3) ? (int(nx) - 3) : ibx);\n"
        "  int iby = int(floorf(gy - 0.5f)); iby = (iby < 0) ? 0 : ((iby > int(ny) - 3) ? (int(ny) - 3) : iby);\n"
        "  int ibz = int(floorf(gz - 0.5f)); ibz = (ibz < 0) ? 0 : ((ibz > int(nz) - 3) ? (int(nz) - 3) : ibz);\n"
        "  uint32_t cid = (uint32_t(ibz) * ny + uint32_t(iby)) * nx + uint32_t(ibx);\n"
        "  uint32_t prev = atomicAdd(&cell_counts[cid], 1u);\n"
        "  if (prev == 0u) {\n"
        "    uint32_t aid = atomicAdd(&active_meta[0u], 1u);\n"
        "    if (aid < active_cids_cap) {\n"
        "      active_cids[aid] = cid;\n"
        "      cell_active_id[cid] = aid;\n"
        "    }\n"
        "  }\n"
        "}\n\n"
    );

    /* Stage 5, 6, 7: Bank-Conflict-Free 2-Level Blelloch Exclusive Prefix Scan */
    mbuf_cat(out,
        "extern \"C\" __global__ void mpm_scan_blocks_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const uint32_t* __restrict__ cell_counts,\n"
        "    uint32_t* __restrict__ cell_offsets,\n"
        "    uint32_t* __restrict__ block_sums) {\n"
        "  __shared__ uint32_t scan_sh[528];\n"
        "  uint32_t tid = threadIdx.x, base = blockIdx.x * 512u, n = mp.grid_dims.w;\n"
        "  uint32_t i0 = base + tid, i1 = base + tid + 256u;\n"
        "  scan_sh[ulg_pad_idx(tid)] = (i0 < n) ? cell_counts[i0] : 0u;\n"
        "  scan_sh[ulg_pad_idx(tid + 256u)] = (i1 < n) ? cell_counts[i1] : 0u;\n"
        "  uint32_t off = 1u;\n"
        "  for (uint32_t d = 256u; d > 0u; d >>= 1u) {\n"
        "    __syncthreads();\n"
        "    if (tid < d) {\n"
        "      uint32_t ai = ulg_pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint32_t bi = ulg_pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] += scan_sh[ai];\n"
        "    }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    block_sums[blockIdx.x] = scan_sh[ulg_pad_idx(511u)];\n"
        "    scan_sh[ulg_pad_idx(511u)] = 0u;\n"
        "  }\n"
        "  for (uint32_t d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u;\n"
        "    __syncthreads();\n"
        "    if (tid < d) {\n"
        "      uint32_t ai = ulg_pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint32_t bi = ulg_pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      uint32_t t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] += t;\n"
        "    }\n"
        "  }\n"
        "  __syncthreads();\n"
        "  if (i0 < n) cell_offsets[i0] = scan_sh[ulg_pad_idx(tid)];\n"
        "  if (i1 < n) cell_offsets[i1] = scan_sh[ulg_pad_idx(tid + 256u)];\n"
        "}\n\n"
        "extern \"C\" __global__ void mpm_scan_block_sums_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    uint32_t* __restrict__ block_sums) {\n"
        "  __shared__ uint32_t scan_sh[528];\n"
        "  uint32_t tid = threadIdx.x, nb = (mp.grid_dims.w + 511u) / 512u;\n"
        "  scan_sh[ulg_pad_idx(tid)] = (tid < nb) ? block_sums[tid] : 0u;\n"
        "  scan_sh[ulg_pad_idx(tid + 256u)] = ((tid + 256u) < nb) ? block_sums[tid + 256u] : 0u;\n"
        "  uint32_t off = 1u;\n"
        "  for (uint32_t d = 256u; d > 0u; d >>= 1u) {\n"
        "    __syncthreads();\n"
        "    if (tid < d) {\n"
        "      uint32_t ai = ulg_pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint32_t bi = ulg_pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] += scan_sh[ai];\n"
        "    }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) scan_sh[ulg_pad_idx(511u)] = 0u;\n"
        "  for (uint32_t d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u;\n"
        "    __syncthreads();\n"
        "    if (tid < d) {\n"
        "      uint32_t ai = ulg_pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint32_t bi = ulg_pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      uint32_t t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] += t;\n"
        "    }\n"
        "  }\n"
        "  __syncthreads();\n"
        "  if (tid < nb) block_sums[tid] = scan_sh[ulg_pad_idx(tid)];\n"
        "  if ((tid + 256u) < nb) block_sums[tid + 256u] = scan_sh[ulg_pad_idx(tid + 256u)];\n"
        "}\n\n"
        "extern \"C\" __global__ void mpm_scan_add_offsets_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const uint32_t* __restrict__ cell_counts,\n"
        "    const uint32_t* __restrict__ block_sums,\n"
        "    uint32_t* __restrict__ cell_offsets,\n"
        "    uint32_t* __restrict__ cell_cursors,\n"
        "    uint2* __restrict__ cell_span) {\n"
        "  uint32_t tid = threadIdx.x, base = blockIdx.x * 512u, n = mp.grid_dims.w;\n"
        "  uint32_t add = block_sums[blockIdx.x];\n"
        "  uint32_t i0 = base + tid, i1 = base + tid + 256u;\n"
        "  if (i0 < n) {\n"
        "    uint32_t v = cell_offsets[i0] + add;\n"
        "    cell_offsets[i0] = v; cell_cursors[i0] = v;\n"
        "    cell_span[i0] = make_uint2(v, cell_counts[i0]);\n"
        "  }\n"
        "  if (i1 < n) {\n"
        "    uint32_t v = cell_offsets[i1] + add;\n"
        "    cell_offsets[i1] = v; cell_cursors[i1] = v;\n"
        "    cell_span[i1] = make_uint2(v, cell_counts[i1]);\n"
        "  }\n"
        "}\n\n"
    );

    /* Stage 8 & 9: Bin Scatter & Deterministic Active-Cell Sort */
    mbuf_cat(out,
        "extern \"C\" __global__ void mpm_bin_scatter_idx_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const float4* __restrict__ p_soa,\n"
        "    uint32_t* __restrict__ cell_cursors,\n"
        "    uint32_t* __restrict__ sorted_pidx) {\n"
        "  uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  float4 pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0f) return;\n"
        "  uint32_t nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  float gx = ulg_clampf((pm.x - mp.origin_dt.x) / mp.spacing_g.x, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = ulg_clampf((pm.y - mp.origin_dt.y) / mp.spacing_g.y, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = ulg_clampf((pm.z - mp.origin_dt.z) / mp.spacing_g.z, 1.1f, float(nz) - 2.1f);\n"
        "  int ibx = int(floorf(gx - 0.5f)); ibx = (ibx < 0) ? 0 : ((ibx > int(nx) - 3) ? (int(nx) - 3) : ibx);\n"
        "  int iby = int(floorf(gy - 0.5f)); iby = (iby < 0) ? 0 : ((iby > int(ny) - 3) ? (int(ny) - 3) : iby);\n"
        "  int ibz = int(floorf(gz - 0.5f)); ibz = (ibz < 0) ? 0 : ((ibz > int(nz) - 3) ? (int(nz) - 3) : ibz);\n"
        "  uint32_t cid = (uint32_t(ibz) * ny + uint32_t(iby)) * nx + uint32_t(ibx);\n"
        "  uint32_t slot = atomicAdd(&cell_cursors[cid], 1u);\n"
        "  if (slot < mp.counts.x) sorted_pidx[slot] = pi;\n"
        "}\n\n"
        "extern \"C\" __global__ void mpm_cell_sort_idx_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const uint32_t* __restrict__ active_meta,\n"
        "    const uint32_t* __restrict__ active_cids,\n"
        "    const uint2* __restrict__ cell_span,\n"
        "    uint32_t* __restrict__ sorted_pidx) {\n"
        "  uint32_t aid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (aid >= active_meta[0u]) return;\n"
        "  uint32_t cid = active_cids[aid];\n"
        "  uint2 sp = cell_span[cid];\n"
        "  uint32_t start = sp.x, cnt = sp.y;\n"
        "  if (cnt <= 1u || start > mp.counts.x || cnt > mp.counts.x - start) return;\n"
    );
    if (do_sort) {
        mbuf_cat(out,
            "  uint32_t gap = 1u;\n"
            "  while (gap < cnt / 3u) gap = gap * 3u + 1u;\n"
            "  while (gap >= 1u) {\n"
            "    for (uint32_t i = gap; i < cnt; ++i) {\n"
            "      uint32_t key = sorted_pidx[start + i];\n"
            "      uint32_t j = i;\n"
            "      while (j >= gap && sorted_pidx[start + j - gap] > key) {\n"
            "        sorted_pidx[start + j] = sorted_pidx[start + j - gap];\n"
            "        j -= gap;\n"
            "      }\n"
            "      sorted_pidx[start + j] = key;\n"
            "    }\n"
            "    gap /= 3u;\n"
            "  }\n"
        );
    } else {
        mbuf_cat(out, "  sorted_pidx[start] = sorted_pidx[start];\n");
    }
    mbuf_cat(out, "}\n\n");

    /* Stage 10: 2.5 KiB Shared-Memory Cell-Reduced P2G */
    mbuf_cat(out,
        "extern \"C\" __global__ void mpm_cell_reduce_p2g_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const UlgUnifiedMatRowCuda* __restrict__ materials,\n"
        "    uint32_t n_mats,\n"
        "    const UlgUnifiedMpmMetaCuda* __restrict__ mpm_meta,\n"
        "    const uint32_t* __restrict__ active_cids,\n"
        "    const uint2* __restrict__ cell_span,\n"
        "    const uint32_t* __restrict__ sorted_pidx,\n"
        "    const float4* __restrict__ p_soa,\n"
        "    UlgCellCornerCuda* __restrict__ cell_corners) {\n"
        "  __shared__ uint32_t sh_cid, sh_start, sh_cnt;\n"
        "  __shared__ float4 sh_fpos_m[32], sh_v_dt[32], sh_a0_mcp[32], sh_a1_pin[32], sh_a2_pad[32];\n"
        "  uint32_t aid = blockIdx.x, tid = threadIdx.x;\n"
        "  if (tid == 0u) {\n"
        "    uint32_t cid0 = active_cids[aid];\n"
        "    uint2 sp0 = cell_span[cid0];\n"
        "    sh_cid = cid0; sh_start = sp0.x; sh_cnt = sp0.y;\n"
        "  }\n"
        "  __syncthreads();\n"
        "  uint32_t cid = sh_cid, start = sh_start, cnt = sh_cnt;\n"
        "  if (cnt == 0u) return;\n"
        "  uint32_t nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z, cap = mp.counts.x;\n"
        "  uint32_t bx = cid % nx, by = (cid / nx) % ny, bz = cid / (nx * ny);\n"
        "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z;\n"
        "  float dx_min = ulg_minf(dx, ulg_minf(dy, dz)), dt = mp.origin_dt.w;\n"
        "  const uint32_t safe_mats = (n_mats > 0u) ? n_mats : 1u;\n"
        "  int a_off = int(tid % 3u), b_off = int((tid / 3u) % 3u), c_off = int(tid / 9u);\n"
    );
    if (use_f64) {
        mbuf_cat(out, "  double m_acc = 0.0, px_acc = 0.0, py_acc = 0.0, pz_acc = 0.0;\n");
    } else {
        mbuf_cat(out, "  float m_acc = 0.0f, px_acc = 0.0f, py_acc = 0.0f, pz_acc = 0.0f;\n");
    }
    mbuf_cat(out,
        "  float eth_acc = 0.0f, mcp_acc = 0.0f, pinned_any = 0.0f;\n"
        "  for (uint32_t base = 0u; base < cnt; base += 32u) {\n"
        "    uint32_t chunk = (cnt - base < 32u) ? (cnt - base) : 32u;\n"
        "    if (tid < chunk) {\n"
        "      uint32_t si = start + base + tid;\n"
        "      uint32_t pi = (si < cap) ? sorted_pidx[si] : cap;\n"
        "      if (pi < cap) {\n"
        "        float4 pos_m = p_soa[pi]; float mass_raw = pos_m.w;\n"
        "        if (mass_raw > 0.0f) {\n"
        "          float4 vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi], f2_rep = p_soa[5u * cap + pi];\n"
        "          float rep_w = ulg_maxf(f2_rep.w, ulg_maxf(1.0f, mp.interact0.x));\n"
        "          float mass = eshkol_rep_mass_scale(mass_raw, rep_w);\n"
        "          float vol0 = ulg_maxf(1.0e-9f, vel_v0.w) * (mass / mass_raw);\n"
        "          UlgUnifiedMpmMetaCuda mt = mpm_meta[pi];\n"
        "          const uint32_t mid = (mt.mat_id < safe_mats) ? mt.mat_id : (safe_mats - 1u);\n"
        "          UlgUnifiedMatRowCuda mat = materials[mid];\n"
        "          float rho0 = ulg_maxf(100.0f, mat.mech.x), k_mat = ulg_maxf(1.0e8f, mat.mech.y), g_mat = ulg_maxf(0.0f, mat.mech.z);\n"
        "          float cp_mat = ulg_maxf(120.0f, mat.thermo.z), k_th = ulg_maxf(0.1f, mat.thermo.w);\n"
        "          float cfl_r = dx_min / ulg_maxf(1.0e-5f, dt);\n"
        "          float stiff_scale = ulg_minf(1.0f, (0.14f * rho0 * cfl_r * cfl_r) / ulg_maxf(1.0e5f, k_mat + 1.3333333f * g_mat));\n"
        "          float k_num = k_mat * stiff_scale, g_num = g_mat * stiff_scale;\n"
        "          float melt_f = ulg_clampf(sth.x, 0.0f, 1.0f), dmg = ulg_clampf(sth.y, 0.0f, 1.0f);\n"
        "          float4 f0 = p_soa[3u * cap + pi], f1 = p_soa[4u * cap + pi];\n"
        "          UlgMat3Cuda F = { make_float3(f0.x,f0.y,f0.z), make_float3(f1.x,f1.y,f1.z), make_float3(f2_rep.x,f2_rep.y,f2_rep.z) };\n"
        "          float4 c0v = p_soa[6u * cap + pi], c1v = p_soa[7u * cap + pi], c2v = p_soa[8u * cap + pi];\n"
        "          float3 C0 = make_float3(c0v.x,c0v.y,c0v.z), C1 = make_float3(c1v.x,c1v.y,c1v.z), C2 = make_float3(c2v.x,c2v.y,c2v.z);\n"
        "          float det_f = ulg_mat3_det(F); float J = (det_f > 0.05f) ? ulg_clampf(det_f, 0.35f, 3.0f) : 0.35f;\n"
        "          float intact_tens = (1.0f - melt_f) * (1.0f - dmg) * (1.0f - dmg);\n"
        "          float k_vol = (J < 1.0f) ? (k_num * ulg_mixf(1.0f, 0.45f, melt_f)) : (k_num * intact_tens);\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "          double p_solid_d = eshkol_iso_pressure(double(J), double(k_vol));\n"
            "          double p_liq_d = -eshkol_tait_pressure(double(ulg_clampf(J, 0.5f, 2.0f)), double(k_num) * 0.08, 7.0);\n"
            "          double p_blend_d = double(ulg_smoothstep(0.45f, 0.85f, melt_f));\n"
            "          float p_iso = float(p_solid_d + (p_liq_d - p_solid_d) * p_blend_d);\n"
        );
    } else {
        mbuf_cat(out,
            "          float p_iso = ulg_mixf(eshkol_iso_pressure(J, k_vol), -eshkol_tait_pressure(ulg_clampf(J, 0.5f, 2.0f), k_num * 0.08f, 7.0f), ulg_smoothstep(0.45f, 0.85f, melt_f));\n"
        );
    }
    mbuf_cat(out,
        "          float g_eff = g_num * intact_tens;\n"
        "          UlgMat3Cuda B = ulg_mat3_mul(F, ulg_mat3_T(F));\n"
        "          float j_m23 = powf(J, -2.0f / 3.0f);\n"
        "          float iso_diag = (B.c0.x + B.c1.y + B.c2.z) * j_m23 * (1.0f / 3.0f);\n"
        "          float mu_visc = melt_f * ulg_minf(k_num * dt * 0.25f, 2.5e3f);\n"
        "          float3 tau0 = make_float3(p_iso + g_eff*(B.c0.x*j_m23 - iso_diag) + mu_visc*2.0f*C0.x, g_eff*B.c0.y*j_m23 + mu_visc*(C0.y+C1.x), g_eff*B.c0.z*j_m23 + mu_visc*(C0.z+C2.x));\n"
        "          float3 tau1 = make_float3(g_eff*B.c1.x*j_m23 + mu_visc*(C1.x+C0.y), p_iso + g_eff*(B.c1.y*j_m23 - iso_diag) + mu_visc*2.0f*C1.y, g_eff*B.c1.z*j_m23 + mu_visc*(C1.z+C2.y));\n"
        "          float3 tau2 = make_float3(g_eff*B.c2.x*j_m23 + mu_visc*(C2.x+C0.z), g_eff*B.c2.y*j_m23 + mu_visc*(C2.y+C1.z), p_iso + g_eff*(B.c2.z*j_m23 - iso_diag) + mu_visc*2.0f*C2.z);\n"
        "          float3 A0 = ulg_add3(ulg_mul3(C0, mass), ulg_mul3(tau0, -(dt * vol0) * (4.0f / (dx * dx))));\n"
        "          float3 A1 = ulg_add3(ulg_mul3(C1, mass), ulg_mul3(tau1, -(dt * vol0) * (4.0f / (dy * dy))));\n"
        "          float3 A2 = ulg_add3(ulg_mul3(C2, mass), ulg_mul3(tau2, -(dt * vol0) * (4.0f / (dz * dz))));\n"
        "          float gx = ulg_clampf((pos_m.x - mp.origin_dt.x) / dx, 1.1f, float(nx) - 2.1f);\n"
        "          float gy = ulg_clampf((pos_m.y - mp.origin_dt.y) / dy, 1.1f, float(ny) - 2.1f);\n"
        "          float gz = ulg_clampf((pos_m.z - mp.origin_dt.z) / dz, 1.1f, float(nz) - 2.1f);\n"
        "          float cond_frac = eshkol_fourier_cond_alpha(k_th, rho0, cp_mat, dt, dx_min);\n"
        "          sh_fpos_m[tid] = make_float4(gx - float(bx), gy - float(by), gz - float(bz), mass);\n"
        "          sh_v_dt[tid] = make_float4(vel_v0.x, vel_v0.y, vel_v0.z, ulg_clampf(sth.w - 300.0f, -299.0f, 9500.0f));\n"
        "          sh_a0_mcp[tid] = make_float4(A0.x, A0.y, A0.z, mass * cp_mat * cond_frac);\n"
        "          sh_a1_pin[tid] = make_float4(A1.x, A1.y, A1.z, (((mt.flags & 1u) != 0u) && (melt_f < 0.55f)) ? 1.0f : 0.0f);\n"
        "          sh_a2_pad[tid] = make_float4(A2.x, A2.y, A2.z, 0.0f);\n"
        "        } else { sh_fpos_m[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); }\n"
        "      } else { sh_fpos_m[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); }\n"
        "    }\n"
        "    __syncthreads();\n"
        "    if (tid < 27u) {\n"
        "      for (uint32_t k = 0u; k < chunk; ++k) {\n"
        "        float4 fm = sh_fpos_m[k]; float mass = fm.w;\n"
        "        if (mass <= 0.0f) continue;\n"
        "        float3 wx = ulg_bspline_w(fm.x), wy = ulg_bspline_w(fm.y), wz = ulg_bspline_w(fm.z);\n"
        "        float wa = (a_off == 0) ? wx.x : ((a_off == 1) ? wx.y : wx.z);\n"
        "        float wb = (b_off == 0) ? wy.x : ((b_off == 1) ? wy.y : wy.z);\n"
        "        float wc = (c_off == 0) ? wz.x : ((c_off == 1) ? wz.y : wz.z);\n"
        "        float w = wa * wb * wc; if (w <= 0.0f) continue;\n"
        "        float4 v_dt = sh_v_dt[k], a0_m = sh_a0_mcp[k], a1_p = sh_a1_pin[k], a2 = sh_a2_pad[k];\n"
        "        float dpx = (float(a_off) - fm.x) * dx, dpy = (float(b_off) - fm.y) * dy, dpz = (float(c_off) - fm.z) * dz;\n"
        "        float affx = mass * v_dt.x + a0_m.x * dpx + a1_p.x * dpy + a2.x * dpz;\n"
        "        float affy = mass * v_dt.y + a0_m.y * dpx + a1_p.y * dpy + a2.y * dpz;\n"
        "        float affz = mass * v_dt.z + a0_m.z * dpx + a1_p.z * dpy + a2.z * dpz;\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "        double wd = double(w);\n"
            "        m_acc += wd * double(mass); px_acc += wd * double(affx); py_acc += wd * double(affy); pz_acc += wd * double(affz);\n"
        );
    } else {
        mbuf_cat(out,
            "        m_acc += w * mass; px_acc += w * affx; py_acc += w * affy; pz_acc += w * affz;\n"
        );
    }
    mbuf_cat(out,
        "        if (a0_m.w > 0.0f) { float wm = w * a0_m.w; eth_acc += wm * v_dt.w; mcp_acc += wm; }\n"
        "        if (tid == 13u && a1_p.w > 0.5f) pinned_any = 1.0f;\n"
        "      }\n"
        "    }\n"
        "    __syncthreads();\n"
        "  }\n"
        "  if (tid < 27u) {\n"
        "    UlgCellCornerCuda out_c = { px_acc, py_acc, pz_acc, m_acc, eth_acc, mcp_acc, pinned_any, 0.0f };\n"
        "    cell_corners[aid * 27u + tid] = out_c;\n"
        "  }\n"
        "}\n\n"
        /* Stage 11: Node Collect + Grid Update */
        "extern \"C\" __global__ void mpm_node_collect_update_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const uint32_t* __restrict__ cell_active_id,\n"
        "    const UlgCellCornerCuda* __restrict__ cell_corners,\n"
        "    float4* __restrict__ grid_out) {\n"
        "  uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;\n"
        "  uint32_t iz = blockIdx.z * blockDim.z + threadIdx.z;\n"
        "  uint32_t nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  if (ix >= nx || iy >= ny || iz >= nz) return;\n"
        "  uint32_t n_idx = (iz * ny + iy) * nx + ix, n_total = mp.grid_dims.w;\n"
        "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z;\n"
    );
    if (use_f64) {
        mbuf_cat(out, "  double m_acc = 0.0, px_acc = 0.0, py_acc = 0.0, pz_acc = 0.0;\n");
    } else {
        mbuf_cat(out, "  float m_acc = 0.0f, px_acc = 0.0f, py_acc = 0.0f, pz_acc = 0.0f;\n");
    }
    mbuf_cat(out,
        "  float eth_acc = 0.0f, mcp_acc = 0.0f; bool is_pinned = false;\n"
        "  int bx0 = (int(ix) > 2) ? (int(ix) - 2) : 0, bx1 = (int(ix) < int(nx) - 3) ? int(ix) : (int(nx) - 3);\n"
        "  int by0 = (int(iy) > 2) ? (int(iy) - 2) : 0, by1 = (int(iy) < int(ny) - 3) ? int(iy) : (int(ny) - 3);\n"
        "  int bz0 = (int(iz) > 2) ? (int(iz) - 2) : 0, bz1 = (int(iz) < int(nz) - 3) ? int(iz) : (int(nz) - 3);\n"
        "  for (int bz = bz0; bz <= bz1; ++bz) {\n"
        "    uint32_t c_off = uint32_t(int(iz) - bz);\n"
        "    for (int by = by0; by <= by1; ++by) {\n"
        "      uint32_t b_off = uint32_t(int(iy) - by);\n"
        "      for (int bx = bx0; bx <= bx1; ++bx) {\n"
        "        uint32_t aid = cell_active_id[(uint32_t(bz) * ny + uint32_t(by)) * nx + uint32_t(bx)];\n"
        "        if (aid == 0xffffffffu) continue;\n"
        "        uint32_t corner = (c_off * 3u + b_off) * 3u + uint32_t(int(ix) - bx);\n"
        "        UlgCellCornerCuda cc = cell_corners[aid * 27u + corner];\n"
        "        m_acc += cc.m; px_acc += cc.px; py_acc += cc.py; pz_acc += cc.pz;\n"
        "        eth_acc += cc.eth; mcp_acc += cc.mcp; if (cc.pin > 0.5f) is_pinned = true;\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  float m = float(m_acc);\n"
        "  if (!(m > 1.0e-12f)) {\n"
        "    grid_out[n_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "    grid_out[n_total + n_idx] = make_float4(mp.fsi1.w, 0.0f, 0.0f, 0.0f);\n"
        "    return;\n"
        "  }\n"
        "  float3 v = make_float3(float(px_acc / m_acc), float(py_acc / m_acc), float(pz_acc / m_acc));\n"
        "  if (!(fabsf(v.x) < 1.0e6f && fabsf(v.y) < 1.0e6f && fabsf(v.z) < 1.0e6f)) v = make_float3(0.0f, 0.0f, 0.0f);\n"
        "  float t_node = mp.fsi1.w, has_t = 0.0f;\n"
        "  if (mcp_acc > 1.0e-30f) { t_node = ulg_clampf(300.0f + (eth_acc / mcp_acc), 1.9f, 10000.0f); has_t = 1.0f; }\n"
        "  if (is_pinned) {\n"
        "    grid_out[n_idx] = make_float4(0.0f, 0.0f, 0.0f, m);\n"
        "    grid_out[n_total + n_idx] = make_float4(t_node, has_t, 1.0f, 0.0f); return;\n"
        "  }\n"
        "  float dt = mp.origin_dt.w;\n"
        "  v.y += mp.spacing_g.w * dt;\n"
        "  v = ulg_mul3(v, expf(-ulg_maxf(0.0f, mp.scale_fric.w) * dt));\n"
        "  float y_world = mp.origin_dt.y + float(iy) * dy, mu = ulg_maxf(0.0f, mp.scale_fric.z);\n"
        "  if ((iy <= 1u || y_world <= mp.scale_fric.y) && v.y < 0.0f) {\n"
        "    float dv_n = -v.y; v.y = 0.0f;\n"
        "    float vt_len = sqrtf(v.x * v.x + v.z * v.z);\n"
        "    if (vt_len > 1.0e-5f) { float sc = ulg_maxf(0.0f, 1.0f - mu * dv_n / vt_len); v.x *= sc; v.z *= sc; }\n"
        "  }\n"
        "  if (iy >= ny - 2u && v.y > 0.0f) v.y = 0.0f;\n"
        "  if (ix <= 1u && v.x < 0.0f) v.x = 0.0f; if (ix >= nx - 2u && v.x > 0.0f) v.x = 0.0f;\n"
        "  if (iz <= 1u && v.z < 0.0f) v.z = 0.0f; if (iz >= nz - 2u && v.z > 0.0f) v.z = 0.0f;\n"
        "  float dx_min = ulg_minf(dx, ulg_minf(dy, dz));\n"
        "  float v_cap = ulg_minf(65.0f, 0.45f * dx_min / ulg_maxf(1.0e-6f, dt)), spd = ulg_len3(v);\n"
        "  if (spd > v_cap) v = ulg_mul3(v, v_cap / spd);\n"
        "  grid_out[n_idx] = make_float4(v.x, v.y, v.z, m);\n"
        "  grid_out[n_total + n_idx] = make_float4(t_node, has_t, 0.0f, 0.0f);\n"
        "}\n\n"
        /* Stage 12: Cache-Coherent G2P + Stefan Phase Change + Jacobi SVD */
        "extern \"C\" __global__ void mpm_g2p_svd_cuda(\n"
        "    UlgMpmParamsCuda mp,\n"
        "    const UlgUnifiedMatRowCuda* __restrict__ materials,\n"
        "    uint32_t n_mats,\n"
        "    const UlgUnifiedMpmMetaCuda* __restrict__ mpm_meta,\n"
        "    const uint32_t* __restrict__ sorted_pidx,\n"
        "    const float4* __restrict__ grid_out,\n"
        "    float4* __restrict__ p_soa) {\n"
        "  uint32_t si = blockIdx.x * blockDim.x + threadIdx.x, cap = mp.counts.x;\n"
        "  if (si >= cap) return;\n"
        "  uint32_t pi = sorted_pidx[si]; if (pi >= cap) return;\n"
        "  float4 pos_m = p_soa[pi]; float mass = pos_m.w; if (mass <= 0.0f) return;\n"
        "  float4 vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
        "  UlgUnifiedMpmMetaCuda mt = mpm_meta[pi];\n"
        "  const uint32_t safe_mats = (n_mats > 0u) ? n_mats : 1u;\n"
        "  const uint32_t mid = (mt.mat_id < safe_mats) ? mt.mat_id : (safe_mats - 1u);\n"
        "  UlgUnifiedMatRowCuda mat = materials[mid];\n"
        "  float rho0 = ulg_maxf(100.0f, mat.mech.x), k_mat = ulg_maxf(1.0e8f, mat.mech.y), g_mat = ulg_maxf(0.0f, mat.mech.z), sig_y0 = ulg_maxf(1.0e5f, mat.mech.w);\n"
        "  float t_melt = ulg_maxf(250.0f, mat.thermo.x), t_boil = ulg_maxf(t_melt + 50.0f, mat.thermo.y);\n"
        "  float cp_mat = ulg_maxf(120.0f, mat.thermo.z), k_th = ulg_maxf(0.1f, mat.thermo.w);\n"
        "  float dh_fus = ulg_maxf(2.0e4f, mat.phase.x), dh_vap = ulg_maxf(0.0f, mat.phase.y);\n"
        "  float dt = mp.origin_dt.w, dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z, dx_min = ulg_minf(dx, ulg_minf(dy, dz));\n"
        "  uint32_t nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z, n_total = mp.grid_dims.w;\n"
        "  float gx = ulg_clampf((pos_m.x - mp.origin_dt.x) / dx, 1.1f, float(nx) - 2.1f);\n"
        "  float gy = ulg_clampf((pos_m.y - mp.origin_dt.y) / dy, 1.1f, float(ny) - 2.1f);\n"
        "  float gz = ulg_clampf((pos_m.z - mp.origin_dt.z) / dz, 1.1f, float(nz) - 2.1f);\n"
        "  int bx = int(floorf(gx - 0.5f)); bx = (bx < 0) ? 0 : ((bx > int(nx) - 3) ? (int(nx) - 3) : bx);\n"
        "  int by = int(floorf(gy - 0.5f)); by = (by < 0) ? 0 : ((by > int(ny) - 3) ? (int(ny) - 3) : by);\n"
        "  int bz = int(floorf(gz - 0.5f)); bz = (bz < 0) ? 0 : ((bz > int(nz) - 3) ? (int(nz) - 3) : bz);\n"
        "  float fx = gx - float(bx), fy = gy - float(by), fz = gz - float(bz);\n"
        "  float3 wx = ulg_bspline_w(fx), wy = ulg_bspline_w(fy), wz = ulg_bspline_w(fz);\n"
        "  float3 v_new = make_float3(0.0f,0.0f,0.0f), c0 = make_float3(0.0f,0.0f,0.0f), c1 = make_float3(0.0f,0.0f,0.0f), c2 = make_float3(0.0f,0.0f,0.0f);\n"
        "  float t_grid_sum = 0.0f, t_w_sum = 0.0f;\n"
        "  for (int a = 0; a < 3; ++a) {\n"
        "    float wa = (a==0)?wx.x:((a==1)?wx.y:wx.z);\n"
        "    for (int b = 0; b < 3; ++b) {\n"
        "      float wab = wa * ((b==0)?wy.x:((b==1)?wy.y:wy.z));\n"
        "      for (int c = 0; c < 3; ++c) {\n"
        "        float w = wab * ((c==0)?wz.x:((c==1)?wz.y:wz.z)); if (w <= 0.0f) continue;\n"
        "        uint32_t n_idx = (uint32_t(bz + c) * ny + uint32_t(by + b)) * nx + uint32_t(bx + a);\n"
        "        float4 gv = grid_out[n_idx], gth = grid_out[n_total + n_idx];\n"
        "        float3 vn = make_float3(gv.x, gv.y, gv.z);\n"
        "        v_new = ulg_add3(v_new, ulg_mul3(vn, w));\n"
        "        c0 = ulg_add3(c0, ulg_mul3(vn, (float(a)-fx)*dx*(4.0f/(dx*dx))*w));\n"
        "        c1 = ulg_add3(c1, ulg_mul3(vn, (float(b)-fy)*dy*(4.0f/(dy*dy))*w));\n"
        "        c2 = ulg_add3(c2, ulg_mul3(vn, (float(c)-fz)*dz*(4.0f/(dz*dz))*w));\n"
        "        if (gth.y > 0.5f) { t_grid_sum += w * gth.x; t_w_sum += w; }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  float melt_f = ulg_clampf(sth.x, 0.0f, 1.0f), dmg = ulg_clampf(sth.y, 0.0f, 1.0f), eq_pl = ulg_maxf(0.0f, sth.z), t_p = ulg_maxf(1.9f, sth.w);\n"
        "  float vap_f = ulg_clampf(p_soa[6u * cap + pi].w, 0.0f, 1.0f);\n"
        "  float h_sol = cp_mat * t_melt, h_boil = cp_mat * t_boil + dh_fus;\n"
        "  float h_cur = cp_mat * t_p + melt_f * dh_fus + vap_f * dh_vap;\n"
        "  if (t_w_sum > 1.0e-4f) {\n"
        "    float cond_frac = eshkol_fourier_cond_alpha(k_th, rho0, cp_mat, dt, dx_min);\n"
        "    h_cur = ulg_maxf(cp_mat * 1.9f, h_cur + cp_mat * ((t_grid_sum / t_w_sum) - t_p) * cond_frac);\n"
        "  }\n"
        "  melt_f = ulg_clampf(eshkol_stefan_melt_fraction(h_cur, h_sol, dh_fus), 0.0f, 1.0f);\n"
        "  vap_f = (dh_vap > 0.0f && h_cur > h_boil) ? ulg_clampf((h_cur - h_boil) / dh_vap, 0.0f, 1.0f) : 0.0f;\n"
        "  t_p = ulg_clampf((h_cur - melt_f * dh_fus - vap_f * dh_vap) / cp_mat, 1.9f, 10000.0f);\n"
        "  float rep_w = ulg_maxf(p_soa[5u * cap + pi].w, ulg_maxf(1.0f, mp.interact0.x));\n"
        "  if (((mt.flags & 1u) != 0u) && (melt_f < 0.55f)) {\n"
        "    p_soa[cap + pi] = make_float4(0.0f, 0.0f, 0.0f, vel_v0.w);\n"
        "    p_soa[2u * cap + pi] = make_float4(melt_f, dmg, eq_pl, t_p);\n"
        "    p_soa[3u * cap + pi] = make_float4(1.0f, 0.0f, 0.0f, 1.0f);\n"
        "    p_soa[4u * cap + pi] = make_float4(0.0f, 1.0f, 0.0f, p_soa[4u * cap + pi].w);\n"
        "    p_soa[5u * cap + pi] = make_float4(0.0f, 0.0f, 1.0f, rep_w);\n"
        "    p_soa[6u * cap + pi] = make_float4(0.0f, 0.0f, 0.0f, vap_f);\n"
        "    p_soa[7u * cap + pi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); p_soa[8u * cap + pi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "    return;\n"
        "  }\n"
        "  float3 pos_new = ulg_add3(make_float3(pos_m.x, pos_m.y, pos_m.z), ulg_mul3(v_new, dt));\n"
        "  float xmin = mp.origin_dt.x + 1.15f*dx, xmax = mp.origin_dt.x + (float(nx)-2.15f)*dx;\n"
        "  float ymin = ulg_maxf(mp.scale_fric.y, mp.origin_dt.y + 1.15f*dy), ymax = mp.origin_dt.y + (float(ny)-2.15f)*dy;\n"
        "  float zmin = mp.origin_dt.z + 1.15f*dz, zmax = mp.origin_dt.z + (float(nz)-2.15f)*dz;\n"
        "  if (pos_new.x < xmin) { pos_new.x = xmin; v_new.x = ulg_maxf(0.0f, v_new.x); } else if (pos_new.x > xmax) { pos_new.x = xmax; v_new.x = ulg_minf(0.0f, v_new.x); }\n"
        "  if (pos_new.y < ymin) { pos_new.y = ymin; v_new.y = ulg_maxf(0.0f, v_new.y); } else if (pos_new.y > ymax) { pos_new.y = ymax; v_new.y = ulg_minf(0.0f, v_new.y); }\n"
        "  if (pos_new.z < zmin) { pos_new.z = zmin; v_new.z = ulg_maxf(0.0f, v_new.z); } else if (pos_new.z > zmax) { pos_new.z = zmax; v_new.z = ulg_minf(0.0f, v_new.z); }\n"
        "  float4 f0o = p_soa[3u*cap+pi], f1o = p_soa[4u*cap+pi], f2o = p_soa[5u*cap+pi];\n"
        "  UlgMat3Cuda F_old = { make_float3(f0o.x,f0o.y,f0o.z), make_float3(f1o.x,f1o.y,f1o.z), make_float3(f2o.x,f2o.y,f2o.z) };\n"
        "  UlgMat3Cuda I_dtC = { make_float3(1.0f+dt*c0.x, dt*c0.y, dt*c0.z), make_float3(dt*c1.x, 1.0f+dt*c1.y, dt*c1.z), make_float3(dt*c2.x, dt*c2.y, 1.0f+dt*c2.z) };\n"
        "  UlgMat3Cuda F_new = ulg_mat3_mul(I_dtC, F_old);\n"
        "  float det_trial = ulg_mat3_det(F_new), J_new = (det_trial > 0.05f) ? ulg_clampf(det_trial, 0.35f, 3.0f) : 0.35f;\n"
        "  if (melt_f >= 0.65f || !(det_trial > 0.05f)) {\n"
        "    float s_iso = powf(J_new, 1.0f / 3.0f);\n"
        "    F_new.c0 = make_float3(s_iso,0.0f,0.0f); F_new.c1 = make_float3(0.0f,s_iso,0.0f); F_new.c2 = make_float3(0.0f,0.0f,s_iso);\n"
        "  } else if (g_mat > 0.0f) {\n"
        "    float cfl_r = dx_min / ulg_maxf(1.0e-5f, dt);\n"
        "    float g_num = g_mat * ulg_minf(1.0f, (0.14f * rho0 * cfl_r * cfl_r) / ulg_maxf(1.0e5f, k_mat + 1.3333333f * g_mat));\n"
        "    UlgMat3Cuda R = ulg_svd3x3_polar_rot(F_new), U_sym = ulg_mat3_mul(ulg_mat3_T(R), F_new);\n"
        "    float tr_e = (U_sym.c0.x + U_sym.c1.y + U_sym.c2.z - 3.0f) * (1.0f / 3.0f);\n"
        "    float3 d0 = make_float3(U_sym.c0.x-1.0f-tr_e, U_sym.c0.y, U_sym.c0.z);\n"
        "    float3 d1 = make_float3(U_sym.c1.x, U_sym.c1.y-1.0f-tr_e, U_sym.c1.z);\n"
        "    float3 d2 = make_float3(U_sym.c2.x, U_sym.c2.y, U_sym.c2.z-1.0f-tr_e);\n"
        "    float dev_norm = sqrtf(ulg_maxf(0.0f, ulg_dot3(d0,d0) + ulg_dot3(d1,d1) + ulg_dot3(d2,d2)));\n"
        "    float eps_y = sig_y0 / ulg_maxf(1.0e5f, 2.0f * ulg_maxf(1.0e5f, g_num));\n"
        "    if (dev_norm > eps_y && dev_norm > 1.0e-6f) {\n"
        "      float sk = eps_y / dev_norm; eq_pl += (dev_norm - eps_y);\n"
        "      UlgMat3Cuda U_ret = {\n"
        "        make_float3(1.0f+tr_e+d0.x*sk, d0.y*sk, d0.z*sk),\n"
        "        make_float3(d1.x*sk, 1.0f+tr_e+d1.y*sk, d1.z*sk),\n"
        "        make_float3(d2.x*sk, d2.y*sk, 1.0f+tr_e+d2.z*sk)\n"
        "      };\n"
        "      F_new = ulg_mat3_mul(R, U_ret);\n"
        "    }\n"
        "  }\n"
        "  p_soa[pi] = make_float4(pos_new.x, pos_new.y, pos_new.z, mass);\n"
        "  p_soa[cap + pi] = make_float4(v_new.x, v_new.y, v_new.z, vel_v0.w);\n"
        "  p_soa[2u * cap + pi] = make_float4(melt_f, dmg, eq_pl, t_p);\n"
        "  p_soa[3u * cap + pi] = make_float4(F_new.c0.x, F_new.c0.y, F_new.c0.z, J_new);\n"
        "  p_soa[4u * cap + pi] = make_float4(F_new.c1.x, F_new.c1.y, F_new.c1.z, f1o.w);\n"
        "  p_soa[5u * cap + pi] = make_float4(F_new.c2.x, F_new.c2.y, F_new.c2.z, rep_w);\n"
        "  p_soa[6u * cap + pi] = make_float4(c0.x, c0.y, c0.z, vap_f);\n"
        "  p_soa[7u * cap + pi] = make_float4(c1.x, c1.y, c1.z, 0.0f); p_soa[8u * cap + pi] = make_float4(c2.x, c2.y, c2.z, 0.0f);\n"
        "}\n\n"
    );

    /* Stage 13 & 14: Two-Stage Parallel Telemetry & Conservation Reduction (128 threads/block) */
    if (use_f64) {
        mbuf_cat(out,
            "extern \"C\" __global__ void mpm_reduce_metrics_stage1_cuda(\n"
            "    UlgMpmParamsCuda mp,\n"
            "    const float4* __restrict__ p_soa,\n"
            "    float4* __restrict__ partials) {\n"
            "  __shared__ double r_act[128], r_m[128], r_ke[128], r_px[128], r_py[128], r_pz[128], r_mm[128];\n"
            "  __shared__ float r_maxt[128];\n"
            "  __shared__ float4 r_c[128];\n"
            "  uint32_t tid = threadIdx.x, pi = blockIdx.x * 128u + tid, cap = mp.counts.x;\n"
            "  double act = 0.0, m_eff = 0.0, ke = 0.0, px = 0.0, py = 0.0, pz = 0.0, mm = 0.0;\n"
            "  float max_t = 0.0f;\n"
            "  float4 vc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  if (pi < cap) {\n"
            "    float4 pm = p_soa[pi];\n"
            "    if (pm.w > 0.0f) {\n"
            "      float4 vv = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
            "      float rep_w = ulg_maxf(p_soa[5u * cap + pi].w, ulg_maxf(1.0f, mp.interact0.x));\n"
            "      double md = double(eshkol_rep_mass_scale(pm.w, rep_w));\n"
            "      double vx = double(vv.x), vy = double(vv.y), vz = double(vv.z);\n"
            "      float mf = ulg_clampf(sth.x, 0.0f, 1.0f), dm = ulg_clampf(sth.y, 0.0f, 1.0f);\n"
            "      act = 1.0; m_eff = md; ke = 0.5 * md * (vx*vx + vy*vy + vz*vz); max_t = sth.w;\n"
            "      px = md * vx; py = md * vy; pz = md * vz; mm = md * double(mf);\n"
            "      vc = make_float4((mf >= 0.5f) ? 1.0f : 0.0f, rep_w, dm, sth.z);\n"
            "    }\n"
            "  }\n"
            "  r_act[tid] = act; r_m[tid] = m_eff; r_ke[tid] = ke; r_maxt[tid] = max_t;\n"
            "  r_px[tid] = px; r_py[tid] = py; r_pz[tid] = pz; r_mm[tid] = mm; r_c[tid] = vc;\n"
            "  for (uint32_t s = 64u; s > 0u; s >>= 1u) {\n"
            "    __syncthreads();\n"
            "    if (tid < s) {\n"
            "      r_act[tid] += r_act[tid + s]; r_m[tid] += r_m[tid + s]; r_ke[tid] += r_ke[tid + s];\n"
            "      r_maxt[tid] = ulg_maxf(r_maxt[tid], r_maxt[tid + s]);\n"
            "      r_px[tid] += r_px[tid + s]; r_py[tid] += r_py[tid + s]; r_pz[tid] += r_pz[tid + s]; r_mm[tid] += r_mm[tid + s];\n"
            "      float4 oc = r_c[tid + s];\n"
            "      r_c[tid] = make_float4(r_c[tid].x + oc.x, r_c[tid].y + oc.y, ulg_maxf(r_c[tid].z, oc.z), ulg_maxf(r_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    partials[blockIdx.x * 3u] = make_float4(float(r_act[0]), float(r_m[0]), float(r_ke[0]), r_maxt[0]);\n"
            "    partials[blockIdx.x * 3u + 1u] = make_float4(float(r_px[0]), float(r_py[0]), float(r_pz[0]), float(r_mm[0]));\n"
            "    partials[blockIdx.x * 3u + 2u] = r_c[0];\n"
            "  }\n"
            "}\n\n"
            "extern \"C\" __global__ void mpm_reduce_metrics_stage2_cuda(\n"
            "    UlgMpmParamsCuda mp,\n"
            "    const float4* __restrict__ partials,\n"
            "    float4* __restrict__ metrics_out) {\n"
            "  __shared__ double r_act[128], r_m[128], r_ke[128], r_px[128], r_py[128], r_pz[128], r_mm[128];\n"
            "  __shared__ float r_maxt[128];\n"
            "  __shared__ float4 r_c[128];\n"
            "  uint32_t tid = threadIdx.x, n_wg = (mp.counts.x + 127u) / 128u;\n"
            "  double act = 0.0, m_eff = 0.0, ke = 0.0, px = 0.0, py = 0.0, pz = 0.0, mm = 0.0;\n"
            "  float max_t = 0.0f;\n"
            "  float4 vc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  for (uint32_t i = tid; i < n_wg; i += 128u) {\n"
            "    float4 pa = partials[i * 3u], pb = partials[i * 3u + 1u], pc = partials[i * 3u + 2u];\n"
            "    act += double(pa.x); m_eff += double(pa.y); ke += double(pa.z); max_t = ulg_maxf(max_t, pa.w);\n"
            "    px += double(pb.x); py += double(pb.y); pz += double(pb.z); mm += double(pb.w);\n"
            "    vc = make_float4(vc.x + pc.x, vc.y + pc.y, ulg_maxf(vc.z, pc.z), ulg_maxf(vc.w, pc.w));\n"
            "  }\n"
            "  r_act[tid] = act; r_m[tid] = m_eff; r_ke[tid] = ke; r_maxt[tid] = max_t;\n"
            "  r_px[tid] = px; r_py[tid] = py; r_pz[tid] = pz; r_mm[tid] = mm; r_c[tid] = vc;\n"
            "  for (uint32_t s = 64u; s > 0u; s >>= 1u) {\n"
            "    __syncthreads();\n"
            "    if (tid < s) {\n"
            "      r_act[tid] += r_act[tid + s]; r_m[tid] += r_m[tid + s]; r_ke[tid] += r_ke[tid + s];\n"
            "      r_maxt[tid] = ulg_maxf(r_maxt[tid], r_maxt[tid + s]);\n"
            "      r_px[tid] += r_px[tid + s]; r_py[tid] += r_py[tid + s]; r_pz[tid] += r_pz[tid + s]; r_mm[tid] += r_mm[tid + s];\n"
            "      float4 oc = r_c[tid + s];\n"
            "      r_c[tid] = make_float4(r_c[tid].x + oc.x, r_c[tid].y + oc.y, ulg_maxf(r_c[tid].z, oc.z), ulg_maxf(r_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    metrics_out[0u] = make_float4(float(r_act[0]), float(r_m[0]), float(r_ke[0]), r_maxt[0]);\n"
            "    metrics_out[1u] = make_float4(float(r_px[0]), float(r_py[0]), float(r_pz[0]), float(r_mm[0]));\n"
            "    metrics_out[2u] = r_c[0];\n"
            "  }\n"
            "}\n"
        );
    } else {
        mbuf_cat(out,
            "extern \"C\" __global__ void mpm_reduce_metrics_stage1_cuda(\n"
            "    UlgMpmParamsCuda mp,\n"
            "    const float4* __restrict__ p_soa,\n"
            "    float4* __restrict__ partials) {\n"
            "  __shared__ float4 red_a[128], red_b[128], red_c[128];\n"
            "  uint32_t tid = threadIdx.x, pi = blockIdx.x * 128u + tid, cap = mp.counts.x;\n"
            "  float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  float4 vc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  if (pi < cap) {\n"
            "    float4 pm = p_soa[pi];\n"
            "    if (pm.w > 0.0f) {\n"
            "      float4 vv = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
            "      float rep_w = ulg_maxf(p_soa[5u * cap + pi].w, ulg_maxf(1.0f, mp.interact0.x));\n"
            "      float m_eff = eshkol_rep_mass_scale(pm.w, rep_w);\n"
            "      float mf = ulg_clampf(sth.x, 0.0f, 1.0f), dm = ulg_clampf(sth.y, 0.0f, 1.0f);\n"
            "      va = make_float4(1.0f, m_eff, 0.5f * m_eff * (vv.x*vv.x + vv.y*vv.y + vv.z*vv.z), sth.w);\n"
            "      vb = make_float4(m_eff * vv.x, m_eff * vv.y, m_eff * vv.z, m_eff * mf);\n"
            "      vc = make_float4((mf >= 0.5f) ? 1.0f : 0.0f, rep_w, dm, sth.z);\n"
            "    }\n"
            "  }\n"
            "  red_a[tid] = va; red_b[tid] = vb; red_c[tid] = vc;\n"
            "  for (uint32_t s = 64u; s > 0u; s >>= 1u) {\n"
            "    __syncthreads();\n"
            "    if (tid < s) {\n"
            "      float4 oa = red_a[tid + s], ob = red_b[tid + s], oc = red_c[tid + s];\n"
            "      red_a[tid] = make_float4(red_a[tid].x + oa.x, red_a[tid].y + oa.y, red_a[tid].z + oa.z, ulg_maxf(red_a[tid].w, oa.w));\n"
            "      red_b[tid] = make_float4(red_b[tid].x + ob.x, red_b[tid].y + ob.y, red_b[tid].z + ob.z, red_b[tid].w + ob.w);\n"
            "      red_c[tid] = make_float4(red_c[tid].x + oc.x, red_c[tid].y + oc.y, ulg_maxf(red_c[tid].z, oc.z), ulg_maxf(red_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    partials[blockIdx.x * 3u] = red_a[0];\n"
            "    partials[blockIdx.x * 3u + 1u] = red_b[0];\n"
            "    partials[blockIdx.x * 3u + 2u] = red_c[0];\n"
            "  }\n"
            "}\n\n"
            "extern \"C\" __global__ void mpm_reduce_metrics_stage2_cuda(\n"
            "    UlgMpmParamsCuda mp,\n"
            "    const float4* __restrict__ partials,\n"
            "    float4* __restrict__ metrics_out) {\n"
            "  __shared__ float4 r2_a[128], r2_b[128], r2_c[128];\n"
            "  uint32_t tid = threadIdx.x, n_wg = (mp.counts.x + 127u) / 128u;\n"
            "  float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  float4 vc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            "  for (uint32_t i = tid; i < n_wg; i += 128u) {\n"
            "    float4 pa = partials[i * 3u], pb = partials[i * 3u + 1u], pc = partials[i * 3u + 2u];\n"
            "    va = make_float4(va.x + pa.x, va.y + pa.y, va.z + pa.z, ulg_maxf(va.w, pa.w));\n"
            "    vb = make_float4(vb.x + pb.x, vb.y + pb.y, vb.z + pb.z, vb.w + pb.w);\n"
            "    vc = make_float4(vc.x + pc.x, vc.y + pc.y, ulg_maxf(vc.z, pc.z), ulg_maxf(vc.w, pc.w));\n"
            "  }\n"
            "  r2_a[tid] = va; r2_b[tid] = vb; r2_c[tid] = vc;\n"
            "  for (uint32_t s = 64u; s > 0u; s >>= 1u) {\n"
            "    __syncthreads();\n"
            "    if (tid < s) {\n"
            "      float4 oa = r2_a[tid + s], ob = r2_b[tid + s], oc = r2_c[tid + s];\n"
            "      r2_a[tid] = make_float4(r2_a[tid].x + oa.x, r2_a[tid].y + oa.y, r2_a[tid].z + oa.z, ulg_maxf(r2_a[tid].w, oa.w));\n"
            "      r2_b[tid] = make_float4(r2_b[tid].x + ob.x, r2_b[tid].y + ob.y, r2_b[tid].z + ob.z, r2_b[tid].w + ob.w);\n"
            "      r2_c[tid] = make_float4(r2_c[tid].x + oc.x, r2_c[tid].y + oc.y, ulg_maxf(r2_c[tid].z, oc.z), ulg_maxf(r2_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    metrics_out[0u] = r2_a[0];\n"
            "    metrics_out[1u] = r2_b[0];\n"
            "    metrics_out[2u] = r2_c[0];\n"
            "  }\n"
            "}\n"
        );
    }
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Target 5: Vulkan GLSL 450 (SPIR-V) — Complete 14-Stage Self-Contained Pipeline
 *           f32 fast + native GL_ARB_gpu_shader_fp64 (48 B std430 Corner + FP64 laws)
 * ========================================================================== */

static void emit_glsl_module_preamble(EshkolWgslBuf* out, int use_f64) {
    mbuf_cat(out, "#version 450\n");
    if (use_f64) mbuf_cat(out, "#extension GL_ARB_gpu_shader_fp64 : enable\n");
    mbuf_cat(out,
        "layout(std140, set = 0, binding = 0) uniform MpmParams {\n"
        "  uvec4 grid_dims; uvec4 counts;\n"
        "  vec4 origin_dt; vec4 spacing_g; vec4 scale_fric;\n"
        "  vec4 fsi0; vec4 fsi1; vec4 heat0; vec4 heat1;\n"
        "  uvec4 spawn_cfg; vec4 obs0; uvec4 melt_cfg; vec4 interact0; vec4 interact1;\n"
        "} mp;\n"
    );
}

static void emit_glsl_fp64_math(EshkolWgslBuf* out) {
    mbuf_cat(out,
        "double ulg_exp_f64(double x) {\n"
        "  double xc = clamp(x, -700.0lf, 700.0lf);\n"
        "  double kf = floor(xc * 1.4426950408889634lf + 0.5lf);\n"
        "  double r = (xc - kf * 0.6931471805599453lf) - kf * 2.3190468138462996e-17lf;\n"
        "  double p = 1.0lf + r * (1.0lf + r * (0.5lf + r * (0.16666666666666666lf +\n"
        "             r * (0.041666666666666664lf + r * (0.008333333333333333lf +\n"
        "             r * (0.001388888888888889lf + r * (0.0001984126984126984lf +\n"
        "             r * (2.48015873015873e-5lf + r * (2.7557319223985893e-6lf +\n"
        "             r * (2.755731922398589e-7lf + r * 2.505210838544172e-8lf))))))))));\n"
        "  int ki = int(kf);\n"
        "  double sc = packDouble2x32(uvec2(0u, uint(clamp(ki + 1023, 1, 2046)) << 20u));\n"
        "  return p * sc;\n"
        "}\n"
        "double ulg_log_f64(double x) {\n"
        "  if (!(x > 0.0lf)) return -1.0e300lf;\n"
        "  uvec2 bits = unpackDouble2x32(x);\n"
        "  int e = int((bits.y >> 20u) & 0x7FFu) - 1023;\n"
        "  double m = packDouble2x32(uvec2(bits.x, (bits.y & 0x000FFFFFu) | 0x3FF00000u));\n"
        "  if (m > 1.4142135623730951lf) { m *= 0.5lf; e += 1; }\n"
        "  double t = (m - 1.0lf) / (m + 1.0lf); double t2 = t * t;\n"
        "  double poly = 2.0lf * t * (1.0lf + t2 * (0.3333333333333333lf + t2 * (0.2lf +\n"
        "                t2 * (0.14285714285714285lf + t2 * (0.1111111111111111lf +\n"
        "                t2 * (0.09090909090909091lf + t2 * 0.07692307692307693lf))))));\n"
        "  return poly + double(e) * 0.6931471805599453lf;\n"
        "}\n"
        "double ulg_pow_f64(double x, double y) {\n"
        "  if (y == 0.0lf) return 1.0lf;\n"
        "  if (y == trunc(y) && abs(y) <= 64.0lf) {\n"
        "    int n = int(abs(y)); double b = (y < 0.0lf) ? (1.0lf / x) : x; double r = 1.0lf;\n"
        "    for (int i = 0; i < 7; ++i) { if ((n & 1) != 0) r *= b; n >>= 1; if (n == 0) break; b *= b; }\n"
        "    return r;\n"
        "  }\n"
        "  return ulg_exp_f64(y * ulg_log_f64(x));\n"
        "}\n"
        "double ulg_sin_f64(double x) {\n"
        "  double k = floor(x * 0.15915494309189535lf + 0.5lf);\n"
        "  double r = x - k * 6.283185307179586lf; double r2 = r * r;\n"
        "  return r * (1.0lf - r2 * (0.16666666666666666lf - r2 * (0.008333333333333333lf -\n"
        "         r2 * (0.0001984126984126984lf - r2 * (2.7557319223985893e-6lf - r2 * 2.505210838544172e-8lf)))));\n"
        "}\n"
        "double ulg_cos_f64(double x) {\n"
        "  double k = floor(x * 0.15915494309189535lf + 0.5lf);\n"
        "  double r = x - k * 6.283185307179586lf; double r2 = r * r;\n"
        "  return 1.0lf - r2 * (0.5lf - r2 * (0.041666666666666664lf -\n"
        "         r2 * (0.001388888888888889lf - r2 * (2.48015873015873e-5lf - r2 * 2.755731922398589e-7lf))));\n"
        "}\n"
    );
}

static EshkolWgslStatus emit_glsl_law_funcs(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out, int use_f64) {
    EshkolWgslStatus st = EWGSL_OK;
    if (use_f64) {
        emit_glsl_fp64_math(out);
        mbuf_cat(out, "double eshkol_iso_pressure(double J, double k_vol) { return ");
        st = emit_glsl_expr(spec->iso_pressure_expr, 1, out);
        if (st != EWGSL_OK) return st;
        mbuf_cat(out, "; }\ndouble eshkol_tait_pressure(double j_val, double stiffnessPa, double gamma) { return ");
        if (spec->tait_pressure_expr) {
            st = emit_glsl_expr(spec->tait_pressure_expr, 1, out);
            if (st != EWGSL_OK) return st;
        } else {
            mbuf_cat(out, "stiffnessPa * (ulg_pow_f64(1.0lf / j_val, gamma) - 1.0lf)");
        }
        mbuf_cat(out, "; }\n");
    } else {
        mbuf_cat(out, "float eshkol_iso_pressure(float J, float k_vol) { return ");
        st = emit_glsl_expr(spec->iso_pressure_expr, 0, out);
        if (st != EWGSL_OK) return st;
        mbuf_cat(out, "; }\nfloat eshkol_tait_pressure(float j_val, float stiffnessPa, float gamma) { return ");
        if (spec->tait_pressure_expr) {
            st = emit_glsl_expr(spec->tait_pressure_expr, 0, out);
            if (st != EWGSL_OK) return st;
        } else {
            mbuf_cat(out, "stiffnessPa * (pow(1.0 / j_val, gamma) - 1.0)");
        }
        mbuf_cat(out, "; }\n");
    }
    mbuf_cat(out, "float eshkol_stefan_melt_fraction(float h_spec, float h_sol, float dh_fus) { return ");
    if (spec->stefan_melt_expr) {
        st = emit_glsl_expr(spec->stefan_melt_expr, 0, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "clamp((h_spec - h_sol) / dh_fus, 0.0, 1.0)");
    }
    mbuf_cat(out, "; }\nfloat eshkol_fourier_cond_alpha(float k_th, float rho0, float cp_mat, float dt, float dx_min) { return ");
    if (spec->fourier_alpha_expr) {
        st = emit_glsl_expr(spec->fourier_alpha_expr, 0, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "clamp(2.0 * ((k_th / (rho0 * cp_mat)) * dt) / (dx_min * dx_min), 0.0, 0.20)");
    }
    mbuf_cat(out, "; }\nfloat eshkol_rep_mass_scale(float mass_phys, float rep_count) { return ");
    if (spec->rep_mass_expr) {
        st = emit_glsl_expr(spec->rep_mass_expr, 0, out);
        if (st != EWGSL_OK) return st;
    } else {
        mbuf_cat(out, "mass_phys * max(1.0, rep_count)");
    }
    mbuf_cat(out, "; }\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

static void emit_glsl_corner_struct(EshkolWgslBuf* out, int use_f64) {
    /* Scalar fields keep exact 48 B std430 stride in SF64 (matching CUDA & WebGPU) and 32 B in F32 */
    if (use_f64) {
        mbuf_cat(out, "struct Corner { double px; double py; double pz; double m; float t_num; float t_den; float p2; float p3; };\n");
    } else {
        mbuf_cat(out, "struct Corner { float px; float py; float pz; float m; float t_num; float t_den; float p2; float p3; };\n");
    }
}

EshkolWgslStatus eshkol_emit_mpm_vulkan_glsl(const EshkolMpmKernelSpec* spec, EshkolWgslBuf* out) {
    if (!spec || !spec->iso_pressure_expr || !out) return EWGSL_ERR_INVALID_ARG;
    const int use_f64 = (spec->precision == EMPM_PREC_SF64);
    const int do_sort = spec->enable_cell_sort ? 1 : 0;
    EshkolWgslStatus st = EWGSL_OK;

    /* Module 1: AoS -> SoA */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_aos_to_soa ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "struct UnifiedMpmParticleAoS { vec4 pos_m, vel_v0, f0_j, f1_ep, f2_r, c0_mf, c1_dm, c2_t; };\n"
        "layout(std430, set = 0, binding = 1) readonly buffer AosInBuf { UnifiedMpmParticleAoS aos_in[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer SoaOutBuf { vec4 p_soa[]; };\n"
        "void main() {\n"
        "  uint pi = gl_GlobalInvocationID.x, cap = mp.counts.x;\n"
        "  if (pi >= cap) return;\n"
        "  UnifiedMpmParticleAoS p = aos_in[pi];\n"
        "  float rep_w = max(1.0, mp.interact0.x);\n"
        "  p_soa[pi] = p.pos_m;\n"
        "  p_soa[cap + pi] = p.vel_v0;\n"
        "  p_soa[2u * cap + pi] = vec4(p.c0_mf.w, p.c1_dm.w, p.f1_ep.w, p.c2_t.w);\n"
        "  p_soa[3u * cap + pi] = p.f0_j;\n"
        "  p_soa[4u * cap + pi] = vec4(p.f1_ep.xyz, p.f2_r.w);\n"
        "  p_soa[5u * cap + pi] = vec4(p.f2_r.xyz, rep_w);\n"
        "  p_soa[6u * cap + pi] = vec4(p.c0_mf.xyz, 0.0);\n"
        "  p_soa[7u * cap + pi] = vec4(p.c1_dm.xyz, 0.0);\n"
        "  p_soa[8u * cap + pi] = vec4(p.c2_t.xyz, 0.0);\n"
        "}\n\n"
    );

    /* Module 2: SoA -> AoS */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_soa_to_aos ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "struct UnifiedMpmParticleAoS { vec4 pos_m, vel_v0, f0_j, f1_ep, f2_r, c0_mf, c1_dm, c2_t; };\n"
        "layout(std430, set = 0, binding = 1) readonly buffer SoaInBuf { vec4 p_soa[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer AosOutBuf { UnifiedMpmParticleAoS aos_out[]; };\n"
        "void main() {\n"
        "  uint pi = gl_GlobalInvocationID.x, cap = mp.counts.x;\n"
        "  if (pi >= cap) return;\n"
        "  vec4 pos_m = p_soa[pi], vel_v0 = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
        "  vec4 f0_j = p_soa[3u * cap + pi], f1_r = p_soa[4u * cap + pi], f2_p = p_soa[5u * cap + pi];\n"
        "  vec4 c0 = p_soa[6u * cap + pi], c1 = p_soa[7u * cap + pi], c2 = p_soa[8u * cap + pi];\n"
        "  aos_out[pi] = UnifiedMpmParticleAoS(\n"
        "    pos_m, vel_v0, f0_j,\n"
        "    vec4(f1_r.xyz, sth.z), vec4(f2_p.xyz, f1_r.w),\n"
        "    vec4(c0.xyz, sth.x), vec4(c1.xyz, sth.y), vec4(c2.xyz, sth.w)\n"
        "  );\n"
        "}\n\n"
    );

    /* Module 3: Bin Clear */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_bin_clear ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) writeonly buffer CountBuf { uint cell_counts[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer PidxBuf { uint sorted_pidx[]; };\n"
        "layout(std430, set = 0, binding = 3) writeonly buffer MetaBuf { uint active_meta[]; };\n"
        "layout(std430, set = 0, binding = 4) writeonly buffer AidBuf { uint cell_active_id[]; };\n"
        "void main() {\n"
        "  uint i = gl_GlobalInvocationID.x;\n"
        "  if (i == 0u) {\n"
        "    active_meta[0u] = 0u;\n"
        "    active_meta[1u] = 1u;\n"
        "    active_meta[2u] = 1u;\n"
        "  }\n"
        "  if (i < mp.grid_dims.w) {\n"
        "    cell_counts[i] = 0u;\n"
        "    cell_active_id[i] = 0xffffffffu;\n"
        "  }\n"
        "  if (i < mp.counts.x) {\n"
        "    sorted_pidx[i] = 0xffffffffu;\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 4: Bin Count + Active-Cell Compaction */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_bin_count ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer SoaBuf { vec4 p_soa[]; };\n"
        "layout(std430, set = 0, binding = 2) buffer CountBuf { uint cell_counts[]; };\n"
        "layout(std430, set = 0, binding = 3) buffer MetaBuf { uint active_meta[]; };\n"
        "layout(std430, set = 0, binding = 4) writeonly buffer ActiveBuf { uint active_cids[]; };\n"
        "layout(std430, set = 0, binding = 5) writeonly buffer AidBuf { uint cell_active_id[]; };\n"
        "void main() {\n"
        "  uint pi = gl_GlobalInvocationID.x;\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  vec4 pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  vec3 gp = clamp((pm.xyz - mp.origin_dt.xyz) / mp.spacing_g.xyz, vec3(1.1), vec3(nx, ny, nz) - vec3(2.1));\n"
        "  uvec3 b = uvec3(clamp(ivec3(floor(gp - vec3(0.5))), ivec3(0), ivec3(nx, ny, nz) - ivec3(3)));\n"
        "  uint cid = (b.z * ny + b.y) * nx + b.x;\n"
        "  uint prev = atomicAdd(cell_counts[cid], 1u);\n"
        "  if (prev == 0u) {\n"
        "    uint aid = atomicAdd(active_meta[0u], 1u);\n"
        "    if (aid < uint(active_cids.length())) {\n"
        "      active_cids[aid] = cid;\n"
        "      cell_active_id[cid] = aid;\n"
        "    }\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 5: Blelloch Scan Blocks (Level 1) */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_scan_blocks ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer CountBuf { uint cell_counts[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer OffsetBuf { uint cell_offsets[]; };\n"
        "layout(std430, set = 0, binding = 3) writeonly buffer SumBuf { uint block_sums[]; };\n"
        "shared uint scan_sh[528];\n"
        "uint pad_idx(uint i) { return i + (i >> 5u); }\n"
        "void main() {\n"
        "  uint tid = gl_LocalInvocationID.x, base = gl_WorkGroupID.x * 512u, n = mp.grid_dims.w;\n"
        "  uint i0 = base + tid, i1 = base + tid + 256u;\n"
        "  scan_sh[pad_idx(tid)] = (i0 < n) ? cell_counts[i0] : 0u;\n"
        "  scan_sh[pad_idx(tid + 256u)] = (i1 < n) ? cell_counts[i1] : 0u;\n"
        "  uint off = 1u;\n"
        "  for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "    memoryBarrierShared(); barrier();\n"
        "    if (tid < d) {\n"
        "      uint ai = pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] += scan_sh[ai];\n"
        "    }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    block_sums[gl_WorkGroupID.x] = scan_sh[pad_idx(511u)];\n"
        "    scan_sh[pad_idx(511u)] = 0u;\n"
        "  }\n"
        "  for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u;\n"
        "    memoryBarrierShared(); barrier();\n"
        "    if (tid < d) {\n"
        "      uint ai = pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      uint t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] += t;\n"
        "    }\n"
        "  }\n"
        "  memoryBarrierShared(); barrier();\n"
        "  if (i0 < n) cell_offsets[i0] = scan_sh[pad_idx(tid)];\n"
        "  if (i1 < n) cell_offsets[i1] = scan_sh[pad_idx(tid + 256u)];\n"
        "}\n\n"
    );

    /* Module 6: Blelloch Scan Block Sums (Level 2) */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_scan_block_sums ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) buffer SumBuf { uint block_sums[]; };\n"
        "shared uint scan_sh[528];\n"
        "uint pad_idx(uint i) { return i + (i >> 5u); }\n"
        "void main() {\n"
        "  uint tid = gl_LocalInvocationID.x, nb = (mp.grid_dims.w + 511u) / 512u;\n"
        "  scan_sh[pad_idx(tid)] = (tid < nb) ? block_sums[tid] : 0u;\n"
        "  scan_sh[pad_idx(tid + 256u)] = ((tid + 256u) < nb) ? block_sums[tid + 256u] : 0u;\n"
        "  uint off = 1u;\n"
        "  for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "    memoryBarrierShared(); barrier();\n"
        "    if (tid < d) {\n"
        "      uint ai = pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      scan_sh[bi] += scan_sh[ai];\n"
        "    }\n"
        "    off <<= 1u;\n"
        "  }\n"
        "  if (tid == 0u) scan_sh[pad_idx(511u)] = 0u;\n"
        "  for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "    off >>= 1u;\n"
        "    memoryBarrierShared(); barrier();\n"
        "    if (tid < d) {\n"
        "      uint ai = pad_idx(off * (2u * tid + 1u) - 1u);\n"
        "      uint bi = pad_idx(off * (2u * tid + 2u) - 1u);\n"
        "      uint t = scan_sh[ai]; scan_sh[ai] = scan_sh[bi]; scan_sh[bi] += t;\n"
        "    }\n"
        "  }\n"
        "  memoryBarrierShared(); barrier();\n"
        "  if (tid < nb) block_sums[tid] = scan_sh[pad_idx(tid)];\n"
        "  if ((tid + 256u) < nb) block_sums[tid + 256u] = scan_sh[pad_idx(tid + 256u)];\n"
        "}\n\n"
    );

    /* Module 7: Blelloch Scan Add Block Offsets */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_scan_add_offsets ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer CountBuf { uint cell_counts[]; };\n"
        "layout(std430, set = 0, binding = 2) readonly buffer SumBuf { uint block_sums[]; };\n"
        "layout(std430, set = 0, binding = 3) buffer OffsetBuf { uint cell_offsets[]; };\n"
        "layout(std430, set = 0, binding = 4) writeonly buffer CursorBuf { uint cell_cursors[]; };\n"
        "layout(std430, set = 0, binding = 5) writeonly buffer SpanBuf { uvec2 cell_span[]; };\n"
        "void main() {\n"
        "  uint tid = gl_LocalInvocationID.x, base = gl_WorkGroupID.x * 512u, n = mp.grid_dims.w;\n"
        "  uint add = block_sums[gl_WorkGroupID.x];\n"
        "  uint i0 = base + tid, i1 = base + tid + 256u;\n"
        "  if (i0 < n) { uint v = cell_offsets[i0] + add; cell_offsets[i0] = v; cell_cursors[i0] = v; cell_span[i0] = uvec2(v, cell_counts[i0]); }\n"
        "  if (i1 < n) { uint v = cell_offsets[i1] + add; cell_offsets[i1] = v; cell_cursors[i1] = v; cell_span[i1] = uvec2(v, cell_counts[i1]); }\n"
        "}\n\n"
    );

    /* Module 8: Bin Scatter Particle Indices */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_bin_scatter_idx ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer SoaBuf { vec4 p_soa[]; };\n"
        "layout(std430, set = 0, binding = 2) buffer CursorBuf { uint cell_cursors[]; };\n"
        "layout(std430, set = 0, binding = 3) writeonly buffer PidxBuf { uint sorted_pidx[]; };\n"
        "void main() {\n"
        "  uint pi = gl_GlobalInvocationID.x;\n"
        "  if (pi >= mp.counts.x) return;\n"
        "  vec4 pm = p_soa[pi];\n"
        "  if (pm.w <= 0.0) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  vec3 gp = clamp((pm.xyz - mp.origin_dt.xyz) / mp.spacing_g.xyz, vec3(1.1), vec3(nx, ny, nz) - vec3(2.1));\n"
        "  uvec3 b = uvec3(clamp(ivec3(floor(gp - vec3(0.5))), ivec3(0), ivec3(nx, ny, nz) - ivec3(3)));\n"
        "  uint cid = (b.z * ny + b.y) * nx + b.x;\n"
        "  uint slot = atomicAdd(cell_cursors[cid], 1u);\n"
        "  if (slot < mp.counts.x) sorted_pidx[slot] = pi;\n"
        "}\n\n"
    );

    /* Module 9: Deterministic Active-Cell Sort */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_cell_sort_idx ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer MetaBuf { uint active_meta[]; };\n"
        "layout(std430, set = 0, binding = 2) readonly buffer ActiveBuf { uint active_cids[]; };\n"
        "layout(std430, set = 0, binding = 3) readonly buffer SpanBuf { uvec2 cell_span[]; };\n"
        "layout(std430, set = 0, binding = 4) buffer PidxBuf { uint sorted_pidx[]; };\n"
        "void main() {\n"
        "  uint aid = gl_GlobalInvocationID.x;\n"
        "  if (aid >= active_meta[0u]) return;\n"
        "  uint cid = active_cids[aid];\n"
        "  uvec2 sp = cell_span[cid];\n"
        "  uint start = sp.x, cnt = sp.y;\n"
        "  if (cnt <= 1u || start > mp.counts.x || cnt > mp.counts.x - start) return;\n"
    );
    if (do_sort) {
        mbuf_cat(out,
            "  uint gap = 1u;\n"
            "  while (gap < cnt / 3u) gap = gap * 3u + 1u;\n"
            "  while (gap >= 1u) {\n"
            "    for (uint i = gap; i < cnt; ++i) {\n"
            "      uint key = sorted_pidx[start + i];\n"
            "      uint j = i;\n"
            "      while (j >= gap && sorted_pidx[start + j - gap] > key) {\n"
            "        sorted_pidx[start + j] = sorted_pidx[start + j - gap];\n"
            "        j -= gap;\n"
            "      }\n"
            "      sorted_pidx[start + j] = key;\n"
            "    }\n"
            "    gap /= 3u;\n"
            "  }\n"
        );
    } else {
        mbuf_cat(out, "  sorted_pidx[start] = sorted_pidx[start];\n");
    }
    mbuf_cat(out, "}\n\n");

    /* Module 10: 2.5 KiB Workgroup-SRAM Cell-Reduced P2G */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_cell_reduce_p2g ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "struct UnifiedMatRow { vec4 mech, thermo, phase, em, nuc, nuc2, pbr0, pbr1; };\n"
        "struct UnifiedMpmMeta { uint mat_id, body_id, flags, source_elem_idx; };\n"
        "vec3 bspline_w(float f) { float a = 1.5 - f; float b = f - 1.0; float c = f - 0.5; return vec3(0.5*a*a, 0.75-b*b, 0.5*c*c); }\n"
        "float mat3_det(mat3 m) { return dot(m[0], cross(m[1], m[2])); }\n"
    );
    st = emit_glsl_law_funcs(spec, out, use_f64);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out,
        "layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer MatBuf { UnifiedMatRow materials[]; };\n"
        "layout(std430, set = 0, binding = 2) readonly buffer MetaBuf { UnifiedMpmMeta mpm_meta[]; };\n"
        "layout(std430, set = 0, binding = 3) readonly buffer ActiveBuf { uint active_cids[]; };\n"
        "layout(std430, set = 0, binding = 4) readonly buffer SpanBuf { uvec2 cell_span[]; };\n"
        "layout(std430, set = 0, binding = 5) readonly buffer PidxBuf { uint sorted_pidx[]; };\n"
        "layout(std430, set = 0, binding = 6) readonly buffer SoaBuf { vec4 p_soa[]; };\n"
    );
    emit_glsl_corner_struct(out, use_f64);
    mbuf_cat(out,
        "layout(std430, set = 0, binding = 7) writeonly buffer CornerBuf { Corner cell_corners[]; };\n"
        "shared uvec3 sh_info;\n"
        "shared vec4 sh_fpos_m[32], sh_v_dt[32], sh_a0_mcp[32], sh_a1_pin[32], sh_a2_pad[32];\n"
        "void main() {\n"
        "  uint aid = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;\n"
        "  if (tid == 0u) { uint cid0 = active_cids[aid]; uvec2 sp0 = cell_span[cid0]; sh_info = uvec3(cid0, sp0.x, sp0.y); }\n"
        "  memoryBarrierShared(); barrier();\n"
        "  uint cid = sh_info.x, start = sh_info.y, cnt = sh_info.z; if (cnt == 0u) return;\n"
        "  uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z, cap = mp.counts.x;\n"
        "  uint bx = cid % nx, by = (cid / nx) % ny, bz = cid / (nx * ny);\n"
        "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z, dx_min = min(dx, min(dy, dz)), dt = mp.origin_dt.w;\n"
        "  uint n_mats = max(1u, uint(materials.length()));\n"
        "  int a_off = int(tid % 3u), b_off = int((tid / 3u) % 3u), c_off = int(tid / 9u);\n"
    );
    if (use_f64) mbuf_cat(out, "  double px_acc = 0.0lf, py_acc = 0.0lf, pz_acc = 0.0lf, m_acc = 0.0lf;\n");
    else         mbuf_cat(out, "  float px_acc = 0.0, py_acc = 0.0, pz_acc = 0.0, m_acc = 0.0;\n");
    mbuf_cat(out,
        "  float eth_acc = 0.0, mcp_acc = 0.0, pinned_any = 0.0;\n"
        "  for (uint base = 0u; base < cnt; base += 32u) {\n"
        "    uint chunk = min(32u, cnt - base);\n"
        "    if (tid < chunk) {\n"
        "      uint si = start + base + tid; uint pi = (si < cap) ? sorted_pidx[si] : cap;\n"
        "      if (pi < cap && p_soa[pi].w > 0.0) {\n"
        "        vec4 pos_m = p_soa[pi], vel_v0 = p_soa[cap+pi], sth = p_soa[2u*cap+pi], f2_rep = p_soa[5u*cap+pi];\n"
        "        float mass_raw = pos_m.w, rep_w = max(f2_rep.w, max(1.0, mp.interact0.x));\n"
        "        float mass = eshkol_rep_mass_scale(mass_raw, rep_w), vol0 = max(1.0e-9, vel_v0.w) * (mass / mass_raw);\n"
        "        UnifiedMpmMeta mt = mpm_meta[pi]; UnifiedMatRow mat = materials[min(mt.mat_id, n_mats - 1u)];\n"
        "        float rho0 = max(100.0, mat.mech.x), k_mat = max(1.0e8, mat.mech.y), g_mat = max(0.0, mat.mech.z);\n"
        "        float cp_mat = max(120.0, mat.thermo.z), k_th = max(0.1, mat.thermo.w);\n"
        "        float cfl_r = dx_min / max(1.0e-5, dt), ss = min(1.0, (0.14*rho0*cfl_r*cfl_r) / max(1.0e5, k_mat + 1.3333333*g_mat));\n"
        "        float k_num = k_mat * ss, g_num = g_mat * ss, melt_f = clamp(sth.x, 0.0, 1.0), dmg = clamp(sth.y, 0.0, 1.0);\n"
        "        mat3 F = mat3(p_soa[3u*cap+pi].xyz, p_soa[4u*cap+pi].xyz, f2_rep.xyz);\n"
        "        mat3 C = mat3(p_soa[6u*cap+pi].xyz, p_soa[7u*cap+pi].xyz, p_soa[8u*cap+pi].xyz);\n"
        "        float det_f = mat3_det(F); float J = (det_f > 0.05) ? clamp(det_f, 0.35, 3.0) : 0.35;\n"
        "        float intact_tens = (1.0 - melt_f) * (1.0 - dmg) * (1.0 - dmg);\n"
        "        float k_vol = (J < 1.0) ? (k_num * mix(1.0, 0.45, melt_f)) : (k_num * intact_tens);\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "        double p_solid_d = eshkol_iso_pressure(double(J), double(k_vol));\n"
            "        double p_liq_d = -eshkol_tait_pressure(double(clamp(J, 0.5, 2.0)), double(k_num) * 0.08lf, 7.0lf);\n"
            "        float p_iso = float(mix(p_solid_d, p_liq_d, double(smoothstep(0.45, 0.85, melt_f))));\n"
        );
    } else {
        mbuf_cat(out,
            "        float p_iso = mix(eshkol_iso_pressure(J, k_vol), -eshkol_tait_pressure(clamp(J, 0.5, 2.0), k_num * 0.08, 7.0), smoothstep(0.45, 0.85, melt_f));\n"
        );
    }
    mbuf_cat(out,
        "        float g_eff = g_num * intact_tens; mat3 B = F * transpose(F); float jm = pow(J, -2.0/3.0);\n"
        "        float id = (B[0].x + B[1].y + B[2].z) * jm * (1.0/3.0); float mv = melt_f * min(k_num * dt * 0.25, 2.5e3);\n"
        "        vec3 tau0 = vec3(p_iso + g_eff*(B[0].x*jm - id) + mv*2.0*C[0].x, g_eff*B[0].y*jm + mv*(C[0].y+C[1].x), g_eff*B[0].z*jm + mv*(C[0].z+C[2].x));\n"
        "        vec3 tau1 = vec3(g_eff*B[1].x*jm + mv*(C[1].x+C[0].y), p_iso + g_eff*(B[1].y*jm - id) + mv*2.0*C[1].y, g_eff*B[1].z*jm + mv*(C[1].z+C[2].y));\n"
        "        vec3 tau2 = vec3(g_eff*B[2].x*jm + mv*(C[2].x+C[0].z), g_eff*B[2].y*jm + mv*(C[2].y+C[1].z), p_iso + g_eff*(B[2].z*jm - id) + mv*2.0*C[2].z);\n"
        "        vec3 A0 = mass*C[0] + tau0*(-(dt*vol0)*(4.0/(dx*dx)));\n"
        "        vec3 A1 = mass*C[1] + tau1*(-(dt*vol0)*(4.0/(dy*dy)));\n"
        "        vec3 A2 = mass*C[2] + tau2*(-(dt*vol0)*(4.0/(dz*dz)));\n"
        "        vec3 gp = clamp((pos_m.xyz - mp.origin_dt.xyz) / vec3(dx,dy,dz), vec3(1.1), vec3(nx,ny,nz) - vec3(2.1));\n"
        "        float cf = eshkol_fourier_cond_alpha(k_th, rho0, cp_mat, dt, dx_min);\n"
        "        sh_fpos_m[tid] = vec4(gp - vec3(bx,by,bz), mass);\n"
        "        sh_v_dt[tid] = vec4(vel_v0.xyz, clamp(sth.w - 300.0, -299.0, 9500.0));\n"
        "        sh_a0_mcp[tid] = vec4(A0, mass * cp_mat * cf);\n"
        "        sh_a1_pin[tid] = vec4(A1, (((mt.flags & 1u) != 0u) && (melt_f < 0.55)) ? 1.0 : 0.0);\n"
        "        sh_a2_pad[tid] = vec4(A2, 0.0);\n"
        "      } else { sh_fpos_m[tid] = vec4(0.0); }\n"
        "    }\n"
        "    memoryBarrierShared(); barrier();\n"
        "    if (tid < 27u) {\n"
        "      for (uint k = 0u; k < chunk; ++k) {\n"
        "        vec4 fm = sh_fpos_m[k]; if (fm.w <= 0.0) continue;\n"
        "        vec3 wx = bspline_w(fm.x), wy = bspline_w(fm.y), wz = bspline_w(fm.z);\n"
        "        float w = wx[a_off] * wy[b_off] * wz[c_off]; if (w <= 0.0) continue;\n"
        "        vec4 vd = sh_v_dt[k], a0m = sh_a0_mcp[k], a1p = sh_a1_pin[k], a2 = sh_a2_pad[k];\n"
        "        vec3 dpos = (vec3(a_off, b_off, c_off) - fm.xyz) * vec3(dx, dy, dz);\n"
        "        vec3 aff = fm.w * vd.xyz + a0m.xyz * dpos.x + a1p.xyz * dpos.y + a2.xyz * dpos.z;\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "        double wd = double(w);\n"
            "        px_acc += wd * double(aff.x); py_acc += wd * double(aff.y); pz_acc += wd * double(aff.z); m_acc += wd * double(fm.w);\n"
        );
    } else {
        mbuf_cat(out,
            "        px_acc += w * aff.x; py_acc += w * aff.y; pz_acc += w * aff.z; m_acc += w * fm.w;\n"
        );
    }
    mbuf_cat(out,
        "        if (a0m.w > 0.0) { float wm = w * a0m.w; eth_acc += wm * vd.w; mcp_acc += wm; }\n"
        "        if (tid == 13u && a1p.w > 0.5) pinned_any = 1.0;\n"
        "      }\n"
        "    }\n"
        "    memoryBarrierShared(); barrier();\n"
        "  }\n"
        "  if (tid < 27u) { cell_corners[aid * 27u + tid] = Corner(px_acc, py_acc, pz_acc, m_acc, eth_acc, mcp_acc, pinned_any, 0.0); }\n"
        "}\n\n"
    );

    /* Module 11: Node Collect + Grid Update */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_node_collect_update ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer AidBuf { uint cell_active_id[]; };\n"
    );
    emit_glsl_corner_struct(out, use_f64);
    mbuf_cat(out,
        "layout(std430, set = 0, binding = 2) readonly buffer CornerBuf { Corner cell_corners[]; };\n"
        "layout(std430, set = 0, binding = 3) writeonly buffer GridBuf { vec4 grid_out[]; };\n"
        "void main() {\n"
        "  uvec3 gid = gl_GlobalInvocationID; uint nx = mp.grid_dims.x, ny = mp.grid_dims.y, nz = mp.grid_dims.z;\n"
        "  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "  uint n_idx = (gid.z * ny + gid.y) * nx + gid.x, n_total = mp.grid_dims.w;\n"
        "  float dx = mp.spacing_g.x, dy = mp.spacing_g.y, dz = mp.spacing_g.z;\n"
    );
    if (use_f64) mbuf_cat(out, "  double px_acc = 0.0lf, py_acc = 0.0lf, pz_acc = 0.0lf, m_acc = 0.0lf;\n");
    else         mbuf_cat(out, "  float px_acc = 0.0, py_acc = 0.0, pz_acc = 0.0, m_acc = 0.0;\n");
    mbuf_cat(out,
        "  float eth_acc = 0.0, mcp_acc = 0.0; bool is_pinned = false;\n"
        "  ivec3 b0 = max(ivec3(0), ivec3(gid) - ivec3(2)), b1 = min(ivec3(nx,ny,nz) - ivec3(3), ivec3(gid));\n"
        "  for (int bz = b0.z; bz <= b1.z; ++bz)\n"
        "    for (int by = b0.y; by <= b1.y; ++by)\n"
        "      for (int bx = b0.x; bx <= b1.x; ++bx) {\n"
        "        uint aid = cell_active_id[(uint(bz)*ny + uint(by))*nx + uint(bx)];\n"
        "        if (aid == 0xffffffffu) continue;\n"
        "        uint corner = (uint(int(gid.z)-bz)*3u + uint(int(gid.y)-by))*3u + uint(int(gid.x)-bx);\n"
        "        Corner cc = cell_corners[aid * 27u + corner];\n"
        "        px_acc += cc.px; py_acc += cc.py; pz_acc += cc.pz; m_acc += cc.m;\n"
        "        eth_acc += cc.t_num; mcp_acc += cc.t_den; if (cc.p2 > 0.5) is_pinned = true;\n"
        "      }\n"
        "  float m = float(m_acc);\n"
        "  if (!(m > 1.0e-12)) { grid_out[n_idx] = vec4(0.0); grid_out[n_total+n_idx] = vec4(mp.fsi1.w,0.0,0.0,0.0); return; }\n"
        "  vec3 v = vec3(float(px_acc / m_acc), float(py_acc / m_acc), float(pz_acc / m_acc));\n"
        "  if (!(abs(v.x) < 1.0e6 && abs(v.y) < 1.0e6 && abs(v.z) < 1.0e6)) v = vec3(0.0);\n"
        "  float t_node = mp.fsi1.w, has_t = 0.0;\n"
        "  if (mcp_acc > 1.0e-30) { t_node = clamp(300.0 + eth_acc / mcp_acc, 1.9, 10000.0); has_t = 1.0; }\n"
        "  if (is_pinned) { grid_out[n_idx] = vec4(0.0,0.0,0.0,m); grid_out[n_total+n_idx] = vec4(t_node,has_t,1.0,0.0); return; }\n"
        "  float dt = mp.origin_dt.w; v.y += mp.spacing_g.w * dt; v *= exp(-max(0.0, mp.scale_fric.w) * dt);\n"
        "  float y_world = mp.origin_dt.y + float(gid.y)*dy, mu = max(0.0, mp.scale_fric.z);\n"
        "  if ((gid.y <= 1u || y_world <= mp.scale_fric.y) && v.y < 0.0) {\n"
        "    float dvn = -v.y; v.y = 0.0; float vtl = length(v.xz);\n"
        "    if (vtl > 1.0e-5) { float sc = max(0.0, 1.0 - mu*dvn/vtl); v.xz *= sc; }\n"
        "  }\n"
        "  if (gid.y >= ny - 2u && v.y > 0.0) v.y = 0.0;\n"
        "  if (gid.x <= 1u && v.x < 0.0) v.x = 0.0; if (gid.x >= nx - 2u && v.x > 0.0) v.x = 0.0;\n"
        "  if (gid.z <= 1u && v.z < 0.0) v.z = 0.0; if (gid.z >= nz - 2u && v.z > 0.0) v.z = 0.0;\n"
        "  float vcap = min(65.0, 0.45 * min(dx, min(dy, dz)) / max(1.0e-6, dt)), spd = length(v);\n"
        "  if (spd > vcap) v *= (vcap / spd);\n"
        "  grid_out[n_idx] = vec4(v, m); grid_out[n_total + n_idx] = vec4(t_node, has_t, 0.0, 0.0);\n"
        "}\n\n"
    );

    /* Module 12: Cache-Coherent G2P + Stefan Phase Change + Jacobi SVD */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_g2p_svd ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "struct UnifiedMatRow { vec4 mech, thermo, phase, em, nuc, nuc2, pbr0, pbr1; };\n"
        "struct UnifiedMpmMeta { uint mat_id, body_id, flags, source_elem_idx; };\n"
        "vec3 bspline_w(float f) { float a = 1.5 - f; float b = f - 1.0; float c = f - 0.5; return vec3(0.5*a*a, 0.75-b*b, 0.5*c*c); }\n"
        "float mat3_det(mat3 m) { return dot(m[0], cross(m[1], m[2])); }\n"
    );
    st = emit_glsl_law_funcs(spec, out, use_f64);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out,
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer MatBuf { UnifiedMatRow materials[]; };\n"
        "layout(std430, set = 0, binding = 2) readonly buffer MetaBuf { UnifiedMpmMeta mpm_meta[]; };\n"
        "layout(std430, set = 0, binding = 3) readonly buffer PidxBuf { uint sorted_pidx[]; };\n"
        "layout(std430, set = 0, binding = 4) readonly buffer GridBuf { vec4 grid_out[]; };\n"
        "layout(std430, set = 0, binding = 5) buffer SoaBuf { vec4 p_soa[]; };\n"
        "mat3 svd3x3_polar_rot(mat3 F) {\n"
        "  mat3 eye = mat3(1.0);\n"
        "  float s00=dot(F[0],F[0]), s11=dot(F[1],F[1]), s22=dot(F[2],F[2]);\n"
        "  float s01=dot(F[0],F[1]), s02=dot(F[0],F[2]), s12=dot(F[1],F[2]), trs=s00+s11+s22;\n"
        "  if (!(trs > 1.0e-12)) return eye;\n"
        "  vec3 v0=vec3(1,0,0), v1=vec3(0,1,0), v2=vec3(0,0,1);\n"
        "  for (int sw = 0; sw < 6; ++sw) {\n"
        "    if (abs(s01) > 1.0e-7*(s00+s11)) { float tau=(s11-s00)/(2.0*s01); float t=(tau>=0.0)?1.0/(tau+sqrt(1.0+tau*tau)):-1.0/(-tau+sqrt(1.0+tau*tau)); float c=inversesqrt(1.0+t*t), s=t*c; float ns00=c*c*s00-2.0*s*c*s01+s*s*s11, ns11=s*s*s00+2.0*s*c*s01+c*c*s11, ns02=c*s02-s*s12, ns12=s*s02+c*s12; s00=ns00; s11=ns11; s01=0.0; s02=ns02; s12=ns12; vec3 nv0=c*v0-s*v1, nv1=s*v0+c*v1; v0=nv0; v1=nv1; }\n"
        "    if (abs(s02) > 1.0e-7*(s00+s22)) { float tau=(s22-s00)/(2.0*s02); float t=(tau>=0.0)?1.0/(tau+sqrt(1.0+tau*tau)):-1.0/(-tau+sqrt(1.0+tau*tau)); float c=inversesqrt(1.0+t*t), s=t*c; float ns00=c*c*s00-2.0*s*c*s02+s*s*s22, ns22=s*s*s00+2.0*s*c*s02+c*c*s22, ns01=c*s01-s*s12, ns12=s*s01+c*s12; s00=ns00; s22=ns22; s02=0.0; s01=ns01; s12=ns12; vec3 nv0=c*v0-s*v2, nv2=s*v0+c*v2; v0=nv0; v2=nv2; }\n"
        "    if (abs(s12) > 1.0e-7*(s11+s22)) { float tau=(s22-s11)/(2.0*s12); float t=(tau>=0.0)?1.0/(tau+sqrt(1.0+tau*tau)):-1.0/(-tau+sqrt(1.0+tau*tau)); float c=inversesqrt(1.0+t*t), s=t*c; float ns11=c*c*s11-2.0*s*c*s12+s*s*s22, ns22=s*s*s11+2.0*s*c*s12+c*c*s22, ns01=c*s01-s*s02, ns02=s*s01+c*s02; s11=ns11; s22=ns22; s12=0.0; s01=ns01; s02=ns02; vec3 nv1=c*v1-s*v2, nv2=s*v1+c*v2; v1=nv1; v2=nv2; }\n"
        "  }\n"
        "  mat3 V = mat3(v0, v1, v2); if (mat3_det(V) < 0.0) V[2] = -V[2];\n"
        "  vec3 b0 = F*V[0], b1 = F*V[1], b2 = F*V[2]; float n0=length(b0), n1=length(b1), n2=length(b2), nref=max(1.0e-6, 1.0e-5*sqrt(trs));\n"
        "  bool g0=n0>nref, g1=n1>nref, g2=n2>nref; vec3 u0=vec3(1,0,0), u1=vec3(0,1,0), u2=vec3(0,0,1);\n"
        "  if (g0&&g1&&g2) { u0=b0/n0; vec3 o1=b1-dot(b1,u0)*u0; u1=o1/max(1.0e-8,length(o1)); vec3 o2=b2-dot(b2,u0)*u0-dot(b2,u1)*u1; u2=o2/max(1.0e-8,length(o2)); }\n"
        "  else if (g0&&g1) { u0=b0/n0; vec3 o1=b1-dot(b1,u0)*u0; u1=o1/max(1.0e-8,length(o1)); u2=cross(u0,u1); }\n"
        "  else if (g0&&g2) { u0=b0/n0; vec3 o2=b2-dot(b2,u0)*u0; u2=o2/max(1.0e-8,length(o2)); u1=cross(u2,u0); }\n"
        "  else if (g1&&g2) { u1=b1/n1; vec3 o2=b2-dot(b2,u1)*u1; u2=o2/max(1.0e-8,length(o2)); u0=cross(u1,u2); }\n"
        "  else if (g0) { u0=b0/n0; vec3 rv=(abs(u0.x)<0.9)?vec3(1,0,0):vec3(0,1,0); u1=normalize(cross(u0,rv)); u2=cross(u0,u1); }\n"
        "  else if (g1) { u1=b1/n1; vec3 rv=(abs(u1.x)<0.9)?vec3(1,0,0):vec3(0,0,1); u2=normalize(cross(u1,rv)); u0=cross(u1,u2); }\n"
        "  else if (g2) { u2=b2/n2; vec3 rv=(abs(u2.x)<0.9)?vec3(1,0,0):vec3(0,1,0); u0=normalize(cross(u2,rv)); u1=cross(u2,u0); }\n"
        "  else return eye;\n"
        "  mat3 U = mat3(u0, u1, u2);\n"
        "  if (mat3_det(U) < 0.0) { if (n0<=n1&&n0<=n2) U[0]=-U[0]; else if (n1<=n0&&n1<=n2) U[1]=-U[1]; else U[2]=-U[2]; }\n"
        "  return U * transpose(V);\n"
        "}\n"
        "void main() {\n"
        "  uint si = gl_GlobalInvocationID.x, cap = mp.counts.x; if (si >= cap) return;\n"
        "  uint pi = sorted_pidx[si]; if (pi >= cap) return;\n"
        "  vec4 pos_m = p_soa[pi]; float mass = pos_m.w; if (mass <= 0.0) return;\n"
        "  vec4 vel_v0 = p_soa[cap+pi], sth = p_soa[2u*cap+pi];\n"
        "  UnifiedMpmMeta mt = mpm_meta[pi]; UnifiedMatRow mat = materials[min(mt.mat_id, max(1u, uint(materials.length())) - 1u)];\n"
        "  float rho0=max(100.0,mat.mech.x), k_mat=max(1.0e8,mat.mech.y), g_mat=max(0.0,mat.mech.z), sig_y0=max(1.0e5,mat.mech.w);\n"
        "  float t_melt=max(250.0,mat.thermo.x), t_boil=max(t_melt+50.0,mat.thermo.y), cp_mat=max(120.0,mat.thermo.z), k_th=max(0.1,mat.thermo.w);\n"
        "  float dh_fus=max(2.0e4,mat.phase.x), dh_vap=max(0.0,mat.phase.y), dt=mp.origin_dt.w;\n"
        "  float dx=mp.spacing_g.x, dy=mp.spacing_g.y, dz=mp.spacing_g.z, dx_min=min(dx,min(dy,dz));\n"
        "  uint nx=mp.grid_dims.x, ny=mp.grid_dims.y, nz=mp.grid_dims.z, n_total=mp.grid_dims.w;\n"
        "  vec3 gp = clamp((pos_m.xyz - mp.origin_dt.xyz)/vec3(dx,dy,dz), vec3(1.1), vec3(nx,ny,nz)-vec3(2.1));\n"
        "  ivec3 b = clamp(ivec3(floor(gp - vec3(0.5))), ivec3(0), ivec3(nx,ny,nz)-ivec3(3));\n"
        "  vec3 f = gp - vec3(b); vec3 wx=bspline_w(f.x), wy=bspline_w(f.y), wz=bspline_w(f.z);\n"
        "  vec3 inv_ds = vec3(4.0/(dx*dx), 4.0/(dy*dy), 4.0/(dz*dz));\n"
        "  vec3 v_new=vec3(0.0), c0=vec3(0.0), c1=vec3(0.0), c2=vec3(0.0); float tgs=0.0, tws=0.0;\n"
        "  for (int a=0; a<3; ++a) for (int bi=0; bi<3; ++bi) for (int c=0; c<3; ++c) {\n"
        "    float w = wx[a]*wy[bi]*wz[c]; if (w <= 0.0) continue;\n"
        "    uint ni = (uint(b.z+c)*ny + uint(b.y+bi))*nx + uint(b.x+a);\n"
        "    vec3 vn = grid_out[ni].xyz; vec4 gth = grid_out[n_total+ni];\n"
        "    v_new += w * vn; vec3 dd = (vec3(a,bi,c) - f)*vec3(dx,dy,dz)*inv_ds*w;\n"
        "    c0 += vn*dd.x; c1 += vn*dd.y; c2 += vn*dd.z;\n"
        "    if (gth.y > 0.5) { tgs += w*gth.x; tws += w; }\n"
        "  }\n"
        "  float melt_f=clamp(sth.x,0.0,1.0), dmg=clamp(sth.y,0.0,1.0), eq_pl=max(0.0,sth.z), t_p=max(1.9,sth.w);\n"
        "  float vap_f = clamp(p_soa[6u*cap+pi].w, 0.0, 1.0);\n"
        "  float h_sol=cp_mat*t_melt, h_boil=cp_mat*t_boil+dh_fus, h_cur=cp_mat*t_p + melt_f*dh_fus + vap_f*dh_vap;\n"
        "  if (tws > 1.0e-4) { h_cur = max(cp_mat*1.9, h_cur + cp_mat*((tgs/tws)-t_p)*eshkol_fourier_cond_alpha(k_th,rho0,cp_mat,dt,dx_min)); }\n"
        "  melt_f = clamp(eshkol_stefan_melt_fraction(h_cur, h_sol, dh_fus), 0.0, 1.0);\n"
        "  vap_f = (dh_vap > 0.0 && h_cur > h_boil) ? clamp((h_cur - h_boil)/dh_vap, 0.0, 1.0) : 0.0;\n"
        "  t_p = clamp((h_cur - melt_f*dh_fus - vap_f*dh_vap)/cp_mat, 1.9, 10000.0);\n"
        "  float rep_w = max(p_soa[5u*cap+pi].w, max(1.0, mp.interact0.x));\n"
        "  if (((mt.flags & 1u) != 0u) && (melt_f < 0.55)) {\n"
        "    p_soa[cap+pi]=vec4(0,0,0,vel_v0.w); p_soa[2u*cap+pi]=vec4(melt_f,dmg,eq_pl,t_p);\n"
        "    p_soa[3u*cap+pi]=vec4(1,0,0,1); p_soa[4u*cap+pi]=vec4(0,1,0,p_soa[4u*cap+pi].w); p_soa[5u*cap+pi]=vec4(0,0,1,rep_w);\n"
        "    p_soa[6u*cap+pi]=vec4(0,0,0,vap_f); p_soa[7u*cap+pi]=vec4(0); p_soa[8u*cap+pi]=vec4(0); return;\n"
        "  }\n"
        "  vec3 pn = pos_m.xyz + v_new * dt;\n"
        "  vec3 lo = vec3(mp.origin_dt.x+1.15*dx, max(mp.scale_fric.y, mp.origin_dt.y+1.15*dy), mp.origin_dt.z+1.15*dz);\n"
        "  vec3 hi = mp.origin_dt.xyz + (vec3(nx,ny,nz)-vec3(2.15))*vec3(dx,dy,dz);\n"
        "  if (pn.x < lo.x) { pn.x=lo.x; v_new.x=max(0.0,v_new.x); } else if (pn.x > hi.x) { pn.x=hi.x; v_new.x=min(0.0,v_new.x); }\n"
        "  if (pn.y < lo.y) { pn.y=lo.y; v_new.y=max(0.0,v_new.y); } else if (pn.y > hi.y) { pn.y=hi.y; v_new.y=min(0.0,v_new.y); }\n"
        "  if (pn.z < lo.z) { pn.z=lo.z; v_new.z=max(0.0,v_new.z); } else if (pn.z > hi.z) { pn.z=hi.z; v_new.z=min(0.0,v_new.z); }\n"
        "  mat3 F_old = mat3(p_soa[3u*cap+pi].xyz, p_soa[4u*cap+pi].xyz, p_soa[5u*cap+pi].xyz);\n"
        "  mat3 F_new = (mat3(1.0) + dt * mat3(c0, c1, c2)) * F_old;\n"
        "  float dtrial = mat3_det(F_new); float J_new = (dtrial > 0.05) ? clamp(dtrial, 0.35, 3.0) : 0.35;\n"
        "  if (melt_f >= 0.65 || !(dtrial > 0.05)) { float si3 = pow(J_new, 1.0/3.0); F_new = mat3(si3); }\n"
        "  else if (g_mat > 0.0) {\n"
        "    float cfl_r = dx_min/max(1.0e-5,dt), g_num = g_mat * min(1.0, (0.14*rho0*cfl_r*cfl_r)/max(1.0e5, k_mat+1.3333333*g_mat));\n"
        "    mat3 R = svd3x3_polar_rot(F_new), Us = transpose(R) * F_new;\n"
        "    float te = (Us[0].x+Us[1].y+Us[2].z-3.0)*(1.0/3.0);\n"
        "    vec3 d0=vec3(Us[0].x-1.0-te,Us[0].y,Us[0].z), d1=vec3(Us[1].x,Us[1].y-1.0-te,Us[1].z), d2=vec3(Us[2].x,Us[2].y,Us[2].z-1.0-te);\n"
        "    float dn = sqrt(max(0.0, dot(d0,d0)+dot(d1,d1)+dot(d2,d2))), ey = sig_y0/max(1.0e5, 2.0*max(1.0e5,g_num));\n"
        "    if (dn > ey && dn > 1.0e-6) { float sk = ey/dn; eq_pl += (dn-ey); F_new = R * mat3(vec3(1.0+te+d0.x*sk,d0.y*sk,d0.z*sk), vec3(d1.x*sk,1.0+te+d1.y*sk,d1.z*sk), vec3(d2.x*sk,d2.y*sk,1.0+te+d2.z*sk)); }\n"
        "  }\n"
        "  p_soa[pi]=vec4(pn,mass); p_soa[cap+pi]=vec4(v_new,vel_v0.w); p_soa[2u*cap+pi]=vec4(melt_f,dmg,eq_pl,t_p);\n"
        "  p_soa[3u*cap+pi]=vec4(F_new[0],J_new); p_soa[4u*cap+pi]=vec4(F_new[1],p_soa[4u*cap+pi].w); p_soa[5u*cap+pi]=vec4(F_new[2],rep_w);\n"
        "  p_soa[6u*cap+pi]=vec4(c0,vap_f); p_soa[7u*cap+pi]=vec4(c1,0.0); p_soa[8u*cap+pi]=vec4(c2,0.0);\n"
        "}\n\n"
    );

    /* Module 13: Parallel Metrics Reduction Stage 1 (local_size_x=128 -> <= 10 KiB SRAM even in FP64) */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_reduce_metrics_stage1 ===\n");
    emit_glsl_module_preamble(out, use_f64);
    st = emit_glsl_law_funcs(spec, out, use_f64);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out,
        "layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer SoaBuf { vec4 p_soa[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer PartialBuf { vec4 partials[]; };\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "shared double r_act[128], r_m[128], r_ke[128], r_px[128], r_py[128], r_pz[128], r_mm[128];\n"
            "shared float r_maxt[128];\n"
            "shared vec4 r_c[128];\n"
            "void main() {\n"
            "  uint tid = gl_LocalInvocationID.x, pi = gl_WorkGroupID.x * 128u + tid, cap = mp.counts.x;\n"
            "  double act = 0.0lf, m_eff = 0.0lf, ke = 0.0lf, px = 0.0lf, py = 0.0lf, pz = 0.0lf, mm = 0.0lf;\n"
            "  float max_t = 0.0; vec4 vc = vec4(0.0);\n"
            "  if (pi < cap) {\n"
            "    vec4 pm = p_soa[pi];\n"
            "    if (pm.w > 0.0) {\n"
            "      vec4 vv = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
            "      float rep_w = max(p_soa[5u * cap + pi].w, max(1.0, mp.interact0.x));\n"
            "      double md = double(eshkol_rep_mass_scale(pm.w, rep_w));\n"
            "      dvec3 vd = dvec3(vv.xyz);\n"
            "      float mf = clamp(sth.x, 0.0, 1.0), dm = clamp(sth.y, 0.0, 1.0);\n"
            "      act = 1.0lf; m_eff = md; ke = 0.5lf * md * dot(vd, vd); max_t = sth.w;\n"
            "      px = md * vd.x; py = md * vd.y; pz = md * vd.z; mm = md * double(mf);\n"
            "      vc = vec4((mf >= 0.5) ? 1.0 : 0.0, rep_w, dm, sth.z);\n"
            "    }\n"
            "  }\n"
            "  r_act[tid] = act; r_m[tid] = m_eff; r_ke[tid] = ke; r_maxt[tid] = max_t;\n"
            "  r_px[tid] = px; r_py[tid] = py; r_pz[tid] = pz; r_mm[tid] = mm; r_c[tid] = vc;\n"
            "  for (uint s = 64u; s > 0u; s >>= 1u) {\n"
            "    memoryBarrierShared(); barrier();\n"
            "    if (tid < s) {\n"
            "      r_act[tid] += r_act[tid + s]; r_m[tid] += r_m[tid + s]; r_ke[tid] += r_ke[tid + s];\n"
            "      r_maxt[tid] = max(r_maxt[tid], r_maxt[tid + s]);\n"
            "      r_px[tid] += r_px[tid + s]; r_py[tid] += r_py[tid + s]; r_pz[tid] += r_pz[tid + s]; r_mm[tid] += r_mm[tid + s];\n"
            "      vec4 oc = r_c[tid + s];\n"
            "      r_c[tid] = vec4(r_c[tid].x + oc.x, r_c[tid].y + oc.y, max(r_c[tid].z, oc.z), max(r_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    partials[gl_WorkGroupID.x * 3u] = vec4(float(r_act[0]), float(r_m[0]), float(r_ke[0]), r_maxt[0]);\n"
            "    partials[gl_WorkGroupID.x * 3u + 1u] = vec4(float(r_px[0]), float(r_py[0]), float(r_pz[0]), float(r_mm[0]));\n"
            "    partials[gl_WorkGroupID.x * 3u + 2u] = r_c[0];\n"
            "  }\n"
            "}\n\n"
        );
    } else {
        mbuf_cat(out,
            "shared vec4 red_a[128], red_b[128], red_c[128];\n"
            "void main() {\n"
            "  uint tid = gl_LocalInvocationID.x, pi = gl_WorkGroupID.x * 128u + tid, cap = mp.counts.x;\n"
            "  vec4 va = vec4(0.0), vb = vec4(0.0), vc = vec4(0.0);\n"
            "  if (pi < cap) {\n"
            "    vec4 pm = p_soa[pi];\n"
            "    if (pm.w > 0.0) {\n"
            "      vec4 vv = p_soa[cap + pi], sth = p_soa[2u * cap + pi];\n"
            "      float rep_w = max(p_soa[5u * cap + pi].w, max(1.0, mp.interact0.x));\n"
            "      float m_eff = eshkol_rep_mass_scale(pm.w, rep_w);\n"
            "      float mf = clamp(sth.x, 0.0, 1.0), dm = clamp(sth.y, 0.0, 1.0);\n"
            "      va = vec4(1.0, m_eff, 0.5 * m_eff * dot(vv.xyz, vv.xyz), sth.w);\n"
            "      vb = vec4(m_eff * vv.x, m_eff * vv.y, m_eff * vv.z, m_eff * mf);\n"
            "      vc = vec4((mf >= 0.5) ? 1.0 : 0.0, rep_w, dm, sth.z);\n"
            "    }\n"
            "  }\n"
            "  red_a[tid] = va; red_b[tid] = vb; red_c[tid] = vc;\n"
            "  for (uint s = 64u; s > 0u; s >>= 1u) {\n"
            "    memoryBarrierShared(); barrier();\n"
            "    if (tid < s) {\n"
            "      vec4 oa = red_a[tid + s], oc = red_c[tid + s];\n"
            "      red_a[tid] = vec4(red_a[tid].x + oa.x, red_a[tid].y + oa.y, red_a[tid].z + oa.z, max(red_a[tid].w, oa.w));\n"
            "      red_b[tid] = red_b[tid] + red_b[tid + s];\n"
            "      red_c[tid] = vec4(red_c[tid].x + oc.x, red_c[tid].y + oc.y, max(red_c[tid].z, oc.z), max(red_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    partials[gl_WorkGroupID.x * 3u] = red_a[0];\n"
            "    partials[gl_WorkGroupID.x * 3u + 1u] = red_b[0];\n"
            "    partials[gl_WorkGroupID.x * 3u + 2u] = red_c[0];\n"
            "  }\n"
            "}\n\n"
        );
    }

    /* Module 14: Parallel Metrics Reduction Stage 2 */
    mbuf_cat(out, "// === MODULE: vulkan_mpm_reduce_metrics_stage2 ===\n");
    emit_glsl_module_preamble(out, use_f64);
    mbuf_cat(out,
        "layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, set = 0, binding = 1) readonly buffer PartialBuf { vec4 partials[]; };\n"
        "layout(std430, set = 0, binding = 2) writeonly buffer MetricBuf { vec4 metrics_out[]; };\n"
    );
    if (use_f64) {
        mbuf_cat(out,
            "shared double r_act[128], r_m[128], r_ke[128], r_px[128], r_py[128], r_pz[128], r_mm[128];\n"
            "shared float r_maxt[128];\n"
            "shared vec4 r_c[128];\n"
            "void main() {\n"
            "  uint tid = gl_LocalInvocationID.x, n_wg = (mp.counts.x + 127u) / 128u;\n"
            "  double act = 0.0lf, m_eff = 0.0lf, ke = 0.0lf, px = 0.0lf, py = 0.0lf, pz = 0.0lf, mm = 0.0lf;\n"
            "  float max_t = 0.0; vec4 vc = vec4(0.0);\n"
            "  for (uint i = tid; i < n_wg; i += 128u) {\n"
            "    vec4 pa = partials[i * 3u], pb = partials[i * 3u + 1u], pc = partials[i * 3u + 2u];\n"
            "    act += double(pa.x); m_eff += double(pa.y); ke += double(pa.z); max_t = max(max_t, pa.w);\n"
            "    px += double(pb.x); py += double(pb.y); pz += double(pb.z); mm += double(pb.w);\n"
            "    vc = vec4(vc.x + pc.x, vc.y + pc.y, max(vc.z, pc.z), max(vc.w, pc.w));\n"
            "  }\n"
            "  r_act[tid] = act; r_m[tid] = m_eff; r_ke[tid] = ke; r_maxt[tid] = max_t;\n"
            "  r_px[tid] = px; r_py[tid] = py; r_pz[tid] = pz; r_mm[tid] = mm; r_c[tid] = vc;\n"
            "  for (uint s = 64u; s > 0u; s >>= 1u) {\n"
            "    memoryBarrierShared(); barrier();\n"
            "    if (tid < s) {\n"
            "      r_act[tid] += r_act[tid + s]; r_m[tid] += r_m[tid + s]; r_ke[tid] += r_ke[tid + s];\n"
            "      r_maxt[tid] = max(r_maxt[tid], r_maxt[tid + s]);\n"
            "      r_px[tid] += r_px[tid + s]; r_py[tid] += r_py[tid + s]; r_pz[tid] += r_pz[tid + s]; r_mm[tid] += r_mm[tid + s];\n"
            "      vec4 oc = r_c[tid + s];\n"
            "      r_c[tid] = vec4(r_c[tid].x + oc.x, r_c[tid].y + oc.y, max(r_c[tid].z, oc.z), max(r_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    metrics_out[0u] = vec4(float(r_act[0]), float(r_m[0]), float(r_ke[0]), r_maxt[0]);\n"
            "    metrics_out[1u] = vec4(float(r_px[0]), float(r_py[0]), float(r_pz[0]), float(r_mm[0]));\n"
            "    metrics_out[2u] = r_c[0];\n"
            "  }\n"
            "}\n"
        );
    } else {
        mbuf_cat(out,
            "shared vec4 r2_a[128], r2_b[128], r2_c[128];\n"
            "void main() {\n"
            "  uint tid = gl_LocalInvocationID.x, n_wg = (mp.counts.x + 127u) / 128u;\n"
            "  vec4 va = vec4(0.0), vb = vec4(0.0), vc = vec4(0.0);\n"
            "  for (uint i = tid; i < n_wg; i += 128u) {\n"
            "    vec4 pa = partials[i * 3u], pb = partials[i * 3u + 1u], pc = partials[i * 3u + 2u];\n"
            "    va = vec4(va.x + pa.x, va.y + pa.y, va.z + pa.z, max(va.w, pa.w));\n"
            "    vb = vb + pb;\n"
            "    vc = vec4(vc.x + pc.x, vc.y + pc.y, max(vc.z, pc.z), max(vc.w, pc.w));\n"
            "  }\n"
            "  r2_a[tid] = va; r2_b[tid] = vb; r2_c[tid] = vc;\n"
            "  for (uint s = 64u; s > 0u; s >>= 1u) {\n"
            "    memoryBarrierShared(); barrier();\n"
            "    if (tid < s) {\n"
            "      vec4 oa = r2_a[tid + s], oc = r2_c[tid + s];\n"
            "      r2_a[tid] = vec4(r2_a[tid].x + oa.x, r2_a[tid].y + oa.y, r2_a[tid].z + oa.z, max(r2_a[tid].w, oa.w));\n"
            "      r2_b[tid] = r2_b[tid] + r2_b[tid + s];\n"
            "      r2_c[tid] = vec4(r2_c[tid].x + oc.x, r2_c[tid].y + oc.y, max(r2_c[tid].z, oc.z), max(r2_c[tid].w, oc.w));\n"
            "    }\n"
            "  }\n"
            "  if (tid == 0u) { metrics_out[0u] = r2_a[0]; metrics_out[1u] = r2_b[0]; metrics_out[2u] = r2_c[0]; }\n"
            "}\n"
        );
    }
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

char* eshkol_mpm_compile_esk_to_wgsl_alloc(const char* esk_source, int use_sf64) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, esk_source, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    if (st != EWGSL_OK) { eshkol_sym_arena_free(&arena); return NULL; }
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    st = eshkol_emit_mpm_wgsl(&spec, &out);
    eshkol_sym_arena_free(&arena);
    if (st != EWGSL_OK) { eshkol_wgsl_buf_free(&out); return NULL; }
    return out.data;
}

char* eshkol_mpm_compile_esk_to_sse1_wgsl_alloc(const char* esk_source, int use_sf64) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, esk_source, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    if (st != EWGSL_OK) { eshkol_sym_arena_free(&arena); return NULL; }
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    st = eshkol_emit_mpm_sse1_wgsl(&spec, &out);
    eshkol_sym_arena_free(&arena);
    if (st != EWGSL_OK) { eshkol_wgsl_buf_free(&out); return NULL; }
    return out.data;
}

char* eshkol_mpm_compile_esk_to_metal_alloc(const char* esk_source, int use_sf64) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, esk_source, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    if (st != EWGSL_OK) { eshkol_sym_arena_free(&arena); return NULL; }
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    st = eshkol_emit_mpm_metal(&spec, &out);
    eshkol_sym_arena_free(&arena);
    if (st != EWGSL_OK) { eshkol_wgsl_buf_free(&out); return NULL; }
    return out.data;
}

char* eshkol_mpm_compile_esk_to_cuda_alloc(const char* esk_source, int use_sf64) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, esk_source, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    if (st != EWGSL_OK) { eshkol_sym_arena_free(&arena); return NULL; }
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    st = eshkol_emit_mpm_cuda(&spec, &out);
    eshkol_sym_arena_free(&arena);
    if (st != EWGSL_OK) { eshkol_wgsl_buf_free(&out); return NULL; }
    return out.data;
}

char* eshkol_mpm_compile_esk_to_vulkan_glsl_alloc(const char* esk_source, int use_sf64) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, esk_source, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    if (st != EWGSL_OK) { eshkol_sym_arena_free(&arena); return NULL; }
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    st = eshkol_emit_mpm_vulkan_glsl(&spec, &out);
    eshkol_sym_arena_free(&arena);
    if (st != EWGSL_OK) { eshkol_wgsl_buf_free(&out); return NULL; }
    return out.data;
}

/* ============================================================================
 * Pure-Eshkol Visual Studio Full WGSL Module Emitter
 * ========================================================================== */

static EshkolWgslStatus emit_esk_wgsl_fn(
    EshkolSymArena* arena,
    const char* esk_source,
    const char* esk_name,
    const char* wgsl_name,
    const char* const* params,
    size_t param_count,
    const char* diff_wrt,
    EshkolWgslBuf* out
) {
    EshkolSymNode* expr = NULL;
    EshkolWgslStatus st = eshkol_sym_parse_esk_define(
        arena, esk_source, esk_name, params, param_count, &expr
    );
    if (st != EWGSL_OK || !expr) return st != EWGSL_OK ? st : EWGSL_ERR_INVALID_ARG;

    const EshkolSymNode* target = expr;
    if (diff_wrt && diff_wrt[0] != '\0') {
        EshkolWgslStatus dst = EWGSL_OK;
        EshkolSymNode* d = eshkol_sym_diff(arena, expr, diff_wrt, &dst);
        if (dst != EWGSL_OK || !d) return dst != EWGSL_OK ? dst : EWGSL_ERR_UNSUPPORTED_DIFF;
        target = d;
    }

    mbuf_fmt(out, "fn %s(", wgsl_name);
    for (size_t i = 0; i < param_count; ++i) {
        if (i > 0) mbuf_cat(out, ", ");
        mbuf_fmt(out, "%s: f32", params[i]);
    }
    mbuf_cat(out, ") -> f32 {\n    return ");
    st = eshkol_wgsl_emit_expr(target, "u", out);
    if (st != EWGSL_OK) return st;
    mbuf_cat(out, ";\n}\n\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

static void emit_visual_provenance(
    EshkolWgslBuf* out,
    const char* esk_rel_path,
    const char* esk_sha256,
    const char* symbols
) {
    mbuf_fmt(
        out,
        "// Generated by Eshkol C99 WGSL Module Emitter (lib/backend/gpu_law_emitter.c + vm_wgsl_emitter.c)\n"
        "// Source: %s (SHA-256: %s)\n"
        "// Emitted Eshkol symbols: %s\n"
        "// Do not edit by hand; regenerate from .esk source.\n\n",
        esk_rel_path ? esk_rel_path : "<memory>",
        esk_sha256 ? esk_sha256 : "none",
        symbols ? symbols : ""
    );
}

static void emit_visual_pack_rgba(EshkolWgslBuf* out) {
    mbuf_cat(
        out,
        "fn pack_rgba(r: f32, g: f32, b: f32) -> u32 {\n"
        "    let ri = u32(clamp(r, 0.0, 1.0) * 255.0);\n"
        "    let gi = u32(clamp(g, 0.0, 1.0) * 255.0);\n"
        "    let bi = u32(clamp(b, 0.0, 1.0) * 255.0);\n"
        "    return ri | (gi << 8u) | (bi << 16u) | (255u << 24u);\n"
        "}\n\n"
    );
}

static void emit_visual_fullscreen_blit(EshkolWgslBuf* out) {
    mbuf_cat(
        out,
        "@group(0) @binding(4) var<storage, read> display_pixels: array<u32>;\n\n"
        "struct VsOut {\n"
        "    @builtin(position) pos: vec4<f32>,\n"
        "    @location(0) uv: vec2<f32>,\n"
        "};\n\n"
        "@vertex\n"
        "fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {\n"
        "    var positions = array<vec2<f32>, 3>(\n"
        "        vec2<f32>(-1.0, -3.0),\n"
        "        vec2<f32>(-1.0,  1.0),\n"
        "        vec2<f32>( 3.0,  1.0),\n"
        "    );\n"
        "    let p = positions[vid];\n"
        "    var out: VsOut;\n"
        "    out.pos = vec4<f32>(p, 0.0, 1.0);\n"
        "    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);\n"
        "    return out;\n"
        "}\n\n"
        "@fragment\n"
        "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
        "    let w = u32(u.width);\n"
        "    let h = u32(u.height);\n"
        "    let px = min(w - 1u, u32(clamp(in.uv.x, 0.0, 0.999999) * f32(w)));\n"
        "    let py = min(h - 1u, u32(clamp(in.uv.y, 0.0, 0.999999) * f32(h)));\n"
        "    let packed = display_pixels[py * w + px];\n"
        "    let r = f32(packed & 0xFFu) / 255.0;\n"
        "    let g = f32((packed >> 8u) & 0xFFu) / 255.0;\n"
        "    let b = f32((packed >> 16u) & 0xFFu) / 255.0;\n"
        "    return vec4<f32>(r, g, b, 1.0);\n"
        "}\n"
    );
}

EshkolWgslStatus eshkol_emit_visual_wgsl_from_esk(
    const char* visual_id,
    const char* esk_source,
    const char* esk_rel_path,
    const char* esk_sha256,
    EshkolWgslBuf* out
) {
    if (!visual_id || !esk_source || !out) return EWGSL_ERR_INVALID_ARG;

    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolWgslStatus st = EWGSL_OK;

    if (strcmp(visual_id, "ad_gradient_landscape") == 0) {
        static const char* const field_vars[] = { "x", "y", "t", "beta", "ax", "ay" };
        static const char* const shade_vars[] = { "d", "gx", "gy", "contours" };
        emit_visual_provenance(
            out, esk_rel_path, esk_sha256,
            "ad-field, d(ad-field)/dx, d(ad-field)/dy, ad-shade-r, ad-shade-g, ad-shade-b"
        );
        mbuf_cat(
            out,
            "struct Uniforms {\n"
            "    width: f32,\n"
            "    height: f32,\n"
            "    time: f32,\n"
            "    p0: f32, // beta (smoothness)\n"
            "    p1: f32, // speed\n"
            "    p2: f32, // isoline freq\n"
            "    px: f32, // pointer x\n"
            "    py: f32, // pointer y\n"
            "    cam_x: f32, // camera pan x\n"
            "    cam_y: f32, // camera pan y\n"
            "    cam_zoom: f32, // camera zoom\n"
            "    cam_flags: f32, // reserved\n"
            "};\n\n"
            "@group(0) @binding(0) var<uniform> u: Uniforms;\n"
            "@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;\n\n"
            "// Verbatim Eshkol-emitted primal field, exact symbolic AD normals, and pure-Eshkol shading:\n"
        );
        st = emit_esk_wgsl_fn(&arena, esk_source, "ad-field", "eshkol_ad_field", field_vars, 6, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "ad-field", "eshkol_ad_df_dx", field_vars, 6, "x", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "ad-field", "eshkol_ad_df_dy", field_vars, 6, "y", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "ad-shade-r", "eshkol_ad_shade_r", shade_vars, 4, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "ad-shade-g", "eshkol_ad_shade_g", shade_vars, 4, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "ad-shade-b", "eshkol_ad_shade_b", shade_vars, 4, NULL, out);
        if (st == EWGSL_OK) {
            emit_visual_pack_rgba(out);
            mbuf_cat(
                out,
                "@compute @workgroup_size(8, 8)\n"
                "fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    let w = u32(u.width);\n"
                "    let h = u32(u.height);\n"
                "    if (gid.x >= w || gid.y >= h) { return; }\n\n"
                "    let aspect = u.width / u.height;\n"
                "    let zoom = max(0.2, u.cam_zoom);\n"
                "    let x = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect / zoom + u.cam_x;\n"
                "    let y = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0) / zoom + u.cam_y;\n"
                "    let d = eshkol_ad_field(x, y, u.time, u.p0, u.px, u.py);\n"
                "    let gx = eshkol_ad_df_dx(x, y, u.time, u.p0, u.px, u.py);\n"
                "    let gy = eshkol_ad_df_dy(x, y, u.time, u.p0, u.px, u.py);\n"
                "    let r = eshkol_ad_shade_r(d, gx, gy, u.p2);\n"
                "    let g = eshkol_ad_shade_g(d, gx, gy, u.p2);\n"
                "    let b = eshkol_ad_shade_b(d, gx, gy, u.p2);\n"
                "    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);\n"
                "}\n\n"
            );
            emit_visual_fullscreen_blit(out);
        }
    } else if (strcmp(visual_id, "wave_interference") == 0) {
        static const char* const field_vars[] = { "x", "y", "t", "freq", "damp", "sx", "sy" };
        static const char* const shade_vars[] = { "v_raw", "gx", "gy" };
        emit_visual_provenance(
            out, esk_rel_path, esk_sha256,
            "wave-field, d(wave-field)/dx, d(wave-field)/dy, wave-shade-r, wave-shade-g, wave-shade-b"
        );
        mbuf_cat(
            out,
            "struct Uniforms {\n"
            "    width: f32,\n"
            "    height: f32,\n"
            "    time: f32,\n"
            "    p0: f32, // frequency\n"
            "    p1: f32, // damping\n"
            "    p2: f32, // speed\n"
            "    px: f32, // source 3 x\n"
            "    py: f32, // source 3 y\n"
            "    cam_x: f32, // camera pan x\n"
            "    cam_y: f32, // camera pan y\n"
            "    cam_zoom: f32, // camera zoom\n"
            "    cam_flags: f32, // reserved\n"
            "};\n\n"
            "@group(0) @binding(0) var<uniform> u: Uniforms;\n"
            "@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;\n\n"
            "// Verbatim Eshkol-emitted 2D wave interference field, exact symbolic AD gradient, and pure-Eshkol shading:\n"
        );
        st = emit_esk_wgsl_fn(&arena, esk_source, "wave-field", "eshkol_wave_field", field_vars, 7, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "wave-field", "eshkol_wave_du_dx", field_vars, 7, "x", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "wave-field", "eshkol_wave_du_dy", field_vars, 7, "y", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "wave-shade-r", "eshkol_wave_shade_r", shade_vars, 3, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "wave-shade-g", "eshkol_wave_shade_g", shade_vars, 3, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "wave-shade-b", "eshkol_wave_shade_b", shade_vars, 3, NULL, out);
        if (st == EWGSL_OK) {
            emit_visual_pack_rgba(out);
            mbuf_cat(
                out,
                "@compute @workgroup_size(8, 8)\n"
                "fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    let w = u32(u.width);\n"
                "    let h = u32(u.height);\n"
                "    if (gid.x >= w || gid.y >= h) { return; }\n\n"
                "    let aspect = u.width / u.height;\n"
                "    let zoom = max(0.2, u.cam_zoom);\n"
                "    let x = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect / zoom + u.cam_x;\n"
                "    let y = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0) / zoom + u.cam_y;\n"
                "    let v_raw = eshkol_wave_field(x, y, u.time, u.p0, u.p1, u.px, u.py);\n"
                "    let gx = eshkol_wave_du_dx(x, y, u.time, u.p0, u.p1, u.px, u.py);\n"
                "    let gy = eshkol_wave_du_dy(x, y, u.time, u.p0, u.p1, u.px, u.py);\n"
                "    let r = eshkol_wave_shade_r(v_raw, gx, gy);\n"
                "    let g = eshkol_wave_shade_g(v_raw, gx, gy);\n"
                "    let b = eshkol_wave_shade_b(v_raw, gx, gy);\n"
                "    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);\n"
                "}\n\n"
            );
            emit_visual_fullscreen_blit(out);
        }
    } else if (strcmp(visual_id, "orbital_nbody") == 0) {
        static const char* const pot_vars[] = { "x", "y", "mu", "sep" };
        static const char* const bg_vars[] = { "pot", "wx", "wy", "mu", "sep" };
        static const char* const body_vars[] = { "energy" };
        emit_visual_provenance(
            out, esk_rel_path, esk_sha256,
            "orbital-potential, d(orbital-potential)/dx, d(orbital-potential)/dy, orbital-bg-r/g/b, orbital-body-r/g/b"
        );
        mbuf_cat(
            out,
            "struct Uniforms {\n"
            "    width: f32,\n"
            "    height: f32,\n"
            "    time: f32,\n"
            "    p0: f32, // mass ratio mu\n"
            "    p1: f32, // step size dt\n"
            "    p2: f32, // binary separation sep\n"
            "    px: f32, // pointer x\n"
            "    py: f32, // pointer y\n"
            "    cam_x: f32, // camera pan x\n"
            "    cam_y: f32, // camera pan y\n"
            "    cam_zoom: f32, // camera zoom\n"
            "    cam_flags: f32, // reserved\n"
            "};\n\n"
            "const NUM_BODIES: u32 = 24u;\n"
            "const TRAIL_LEN: u32 = 32u;\n\n"
            "@group(0) @binding(0) var<uniform> u: Uniforms;\n"
            "@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;\n"
            "@group(0) @binding(2) var<storage, read_write> bodies: array<vec4<f32>>;\n"
            "@group(0) @binding(3) var<storage, read_write> trails: array<vec2<f32>>;\n\n"
            "// Verbatim Eshkol-emitted potential, exact symbolic AD conservative forces, and pure-Eshkol shading:\n"
        );
        st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-potential", "eshkol_orbital_potential", pot_vars, 4, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-potential", "eshkol_orbital_dv_dx", pot_vars, 4, "x", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-potential", "eshkol_orbital_dv_dy", pot_vars, 4, "y", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-bg-r", "eshkol_orbital_bg_r", bg_vars, 5, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-bg-g", "eshkol_orbital_bg_g", bg_vars, 5, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-bg-b", "eshkol_orbital_bg_b", bg_vars, 5, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-body-r", "eshkol_orbital_body_r", body_vars, 1, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-body-g", "eshkol_orbital_body_g", body_vars, 1, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "orbital-body-b", "eshkol_orbital_body_b", body_vars, 1, NULL, out);
        if (st == EWGSL_OK) {
            emit_visual_pack_rgba(out);
            mbuf_cat(
                out,
                "@compute @workgroup_size(24)\n"
                "fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    let idx = gid.x;\n"
                "    if (idx >= NUM_BODIES) { return; }\n"
                "    var st = bodies[idx];\n"
                "    let mu = u.p0;\n"
                "    let dt = u.p1;\n"
                "    let sep = u.p2;\n"
                "    for (var s = 0u; s < 2u; s = s + 1u) {\n"
                "        let ax0 = -eshkol_orbital_dv_dx(st.x, st.y, mu, sep);\n"
                "        let ay0 = -eshkol_orbital_dv_dy(st.x, st.y, mu, sep);\n"
                "        let vxh = st.z + 0.5 * dt * ax0;\n"
                "        let vyh = st.w + 0.5 * dt * ay0;\n"
                "        let xn = st.x + dt * vxh;\n"
                "        let yn = st.y + dt * vyh;\n"
                "        let ax1 = -eshkol_orbital_dv_dx(xn, yn, mu, sep);\n"
                "        let ay1 = -eshkol_orbital_dv_dy(xn, yn, mu, sep);\n"
                "        st = vec4<f32>(xn, yn, vxh + 0.5 * dt * ax1, vyh + 0.5 * dt * ay1);\n"
                "    }\n"
                "    if (st.x * st.x + st.y * st.y > 16.0) {\n"
                "        let a = f32(idx) * 0.261799 + u.time * 0.3;\n"
                "        let r = 0.72 + 0.38 * fract(f32(idx) * 0.37);\n"
                "        st = vec4<f32>(r * cos(a), r * sin(a), -0.92 * sin(a), 0.92 * cos(a));\n"
                "    }\n"
                "    bodies[idx] = st;\n"
                "    let base = idx * TRAIL_LEN;\n"
                "    for (var k = TRAIL_LEN - 1u; k > 0u; k = k - 1u) {\n"
                "        trails[base + k] = trails[base + k - 1u];\n"
                "    }\n"
                "    trails[base] = st.xy;\n"
                "}\n\n"
                "@compute @workgroup_size(8, 8)\n"
                "fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    let w = u32(u.width);\n"
                "    let h = u32(u.height);\n"
                "    if (gid.x >= w || gid.y >= h) { return; }\n"
                "    let aspect = u.width / u.height;\n"
                "    let zoom = max(0.2, u.cam_zoom);\n"
                "    let wx = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect * 1.45 / zoom + u.cam_x;\n"
                "    let wy = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0) * 1.45 / zoom + u.cam_y;\n"
                "    let mu = u.p0;\n"
                "    let sep = u.p2;\n"
                "    let pot = eshkol_orbital_potential(wx, wy, mu, sep);\n"
                "    var r = eshkol_orbital_bg_r(pot, wx, wy, mu, sep);\n"
                "    var g = eshkol_orbital_bg_g(pot, wx, wy, mu, sep);\n"
                "    var b = eshkol_orbital_bg_b(pot, wx, wy, mu, sep);\n"
                "    let p = vec2<f32>(wx, wy);\n"
                "    for (var bi = 0u; bi < NUM_BODIES; bi = bi + 1u) {\n"
                "        let base = bi * TRAIL_LEN;\n"
                "        let head = bodies[bi];\n"
                "        let energy = 0.5 * (head.z * head.z + head.w * head.w) + eshkol_orbital_potential(head.x, head.y, mu, sep);\n"
                "        let cr = eshkol_orbital_body_r(energy);\n"
                "        let cg = eshkol_orbital_body_g(energy);\n"
                "        let cb = eshkol_orbital_body_b(energy);\n"
                "        let hd = length(p - head.xy);\n"
                "        let hglow = exp(-hd * 34.0) * 0.85;\n"
                "        r += hglow * cr;\n"
                "        g += hglow * cg;\n"
                "        b += hglow * cb;\n"
                "        for (var k = 0u; k < TRAIL_LEN; k = k + 2u) {\n"
                "            let tp = trails[base + k];\n"
                "            let td = length(p - tp);\n"
                "            if (td < 0.055) {\n"
                "                let fade = 1.0 - f32(k) / f32(TRAIL_LEN);\n"
                "                let tg = exp(-td * 58.0) * fade * 0.36;\n"
                "                r += tg * cr;\n"
                "                g += tg * cg;\n"
                "                b += tg * cb;\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);\n"
                "}\n\n"
            );
            emit_visual_fullscreen_blit(out);
        }
    } else if (strcmp(visual_id, "lorenz_attractor") == 0) {
        static const char* const lor_vars[] = { "x", "y", "z", "rho", "sigma", "beta" };
        static const char* const trail_vars[] = { "sens" };
        emit_visual_provenance(
            out, esk_rel_path, esk_sha256,
            "lorenz-dx, lorenz-dy, lorenz-dz, d(lorenz-dy)/drho, lorenz-trail-r/g/b"
        );
        mbuf_cat(
            out,
            "struct Uniforms {\n"
            "    width: f32,\n"
            "    height: f32,\n"
            "    time: f32,\n"
            "    p0: f32, // rho\n"
            "    p1: f32, // sigma\n"
            "    p2: f32, // beta\n"
            "    px: f32, // pointer x\n"
            "    py: f32, // pointer y\n"
            "    cam_x: f32, // camera yaw (rad)\n"
            "    cam_y: f32, // camera pitch (rad)\n"
            "    cam_zoom: f32, // camera zoom\n"
            "    cam_flags: f32, // > 0.5 when manual orbit active\n"
            "};\n\n"
            "const TRAIL_PTS: u32 = 384u;\n\n"
            "@group(0) @binding(0) var<uniform> u: Uniforms;\n"
            "@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;\n"
            "@group(0) @binding(2) var<storage, read_write> trail: array<vec4<f32>>;\n\n"
            "// Verbatim Eshkol-emitted Lorenz vector field, symbolic AD sensitivity, and pure-Eshkol color ramp:\n"
        );
        st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-dx", "eshkol_lorenz_dx", lor_vars, 6, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-dy", "eshkol_lorenz_dy", lor_vars, 6, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-dz", "eshkol_lorenz_dz", lor_vars, 6, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-dy", "eshkol_lorenz_ddy_drho", lor_vars, 6, "rho", out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-trail-r", "eshkol_lorenz_trail_r", trail_vars, 1, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-trail-g", "eshkol_lorenz_trail_g", trail_vars, 1, NULL, out);
        if (st == EWGSL_OK) st = emit_esk_wgsl_fn(&arena, esk_source, "lorenz-trail-b", "eshkol_lorenz_trail_b", trail_vars, 1, NULL, out);
        if (st == EWGSL_OK) {
            emit_visual_pack_rgba(out);
            mbuf_cat(
                out,
                "fn lorenz_rhs(p: vec3<f32>, rho: f32, sigma: f32, beta: f32) -> vec3<f32> {\n"
                "    return vec3<f32>(\n"
                "        eshkol_lorenz_dx(p.x, p.y, p.z, rho, sigma, beta),\n"
                "        eshkol_lorenz_dy(p.x, p.y, p.z, rho, sigma, beta),\n"
                "        eshkol_lorenz_dz(p.x, p.y, p.z, rho, sigma, beta)\n"
                "    );\n"
                "}\n\n"
                "@compute @workgroup_size(1)\n"
                "fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    if (gid.x > 0u) { return; }\n"
                "    let rho = u.p0;\n"
                "    let sigma = u.p1;\n"
                "    let beta = u.p2;\n"
                "    let dt = 0.008;\n"
                "    var cur = trail[0].xyz;\n"
                "    for (var s = 0u; s < 4u; s = s + 1u) {\n"
                "        let k1 = lorenz_rhs(cur, rho, sigma, beta);\n"
                "        let k2 = lorenz_rhs(cur + 0.5 * dt * k1, rho, sigma, beta);\n"
                "        let k3 = lorenz_rhs(cur + 0.5 * dt * k2, rho, sigma, beta);\n"
                "        let k4 = lorenz_rhs(cur + dt * k3, rho, sigma, beta);\n"
                "        cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);\n"
                "        if (abs(cur.x) > 500.0 || abs(cur.y) > 500.0 || abs(cur.z) > 500.0) {\n"
                "            cur = vec3<f32>(0.1, 0.0, 0.0);\n"
                "        }\n"
                "        for (var i = TRAIL_PTS - 1u; i > 0u; i = i - 1u) {\n"
                "            trail[i] = trail[i - 1u];\n"
                "        }\n"
                "        let sens = eshkol_lorenz_ddy_drho(cur.x, cur.y, cur.z, rho, sigma, beta);\n"
                "        trail[0] = vec4<f32>(cur, sens);\n"
                "    }\n"
                "}\n\n"
                "fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {\n"
                "    let ab = b - a;\n"
                "    let denom = dot(ab, ab) + 1e-6;\n"
                "    let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);\n"
                "    return length(p - (a + ab * t));\n"
                "}\n\n"
                "@compute @workgroup_size(8, 8)\n"
                "fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                "    let w = u32(u.width);\n"
                "    let h = u32(u.height);\n"
                "    if (gid.x >= w || gid.y >= h) { return; }\n"
                "    let aspect = u.width / u.height;\n"
                "    let zoom = max(0.2, u.cam_zoom);\n"
                "    let p = vec2<f32>(\n"
                "        ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect * 28.0 / zoom,\n"
                "        (0.54 - (f32(gid.y) + 0.5) / u.height) * 52.0 / zoom\n"
                "    );\n"
                "    let yaw = select(0.55 + u.time * 0.28, u.cam_x, u.cam_flags > 0.5);\n"
                "    let pitch = select(0.18, u.cam_y, u.cam_flags > 0.5);\n"
                "    let cy = cos(yaw);\n"
                "    let sy = sin(yaw);\n"
                "    let cp = cos(pitch);\n"
                "    let sp = sin(pitch);\n"
                "    var r = 0.027;\n"
                "    var g = 0.035;\n"
                "    var b = 0.051;\n"
                "    let rx0 = trail[0].x * cy - trail[0].y * sy;\n"
                "    let ry0 = trail[0].x * sy + trail[0].y * cy;\n"
                "    var prev_proj = vec2<f32>(rx0, (trail[0].z - 25.0) * cp - ry0 * sp);\n"
                "    let hd = length(p - prev_proj);\n"
                "    let hglow = exp(-hd * 1.15);\n"
                "    r += hglow * 0.95;\n"
                "    g += hglow * 0.93;\n"
                "    b += hglow * 0.88;\n"
                "    for (var i = 1u; i < TRAIL_PTS; i = i + 1u) {\n"
                "        let cur = trail[i];\n"
                "        let rx = cur.x * cy - cur.y * sy;\n"
                "        let ry = cur.x * sy + cur.y * cy;\n"
                "        let proj = vec2<f32>(rx, (cur.z - 25.0) * cp - ry * sp);\n"
                "        let d = dist_to_segment(p, prev_proj, proj);\n"
                "        if (d < 1.8) {\n"
                "            let age = 1.0 - f32(i) / f32(TRAIL_PTS);\n"
                "            let glow = exp(-d * 2.3) * (0.14 + age * 0.86) * 0.42;\n"
                "            r += glow * eshkol_lorenz_trail_r(cur.w);\n"
                "            g += glow * eshkol_lorenz_trail_g(cur.w);\n"
                "            b += glow * eshkol_lorenz_trail_b(cur.w);\n"
                "        }\n"
                "        prev_proj = proj;\n"
                "    }\n"
                "    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);\n"
                "}\n\n"
            );
            emit_visual_fullscreen_blit(out);
        }
    } else {
        st = EWGSL_ERR_INVALID_ARG;
    }

    eshkol_sym_arena_free(&arena);
    if (out->oom) return EWGSL_ERR_ALLOC;
    return st;
}

char* eshkol_visual_compile_esk_to_wgsl_alloc(
    const char* visual_id,
    const char* esk_source
) {
    if (!visual_id || !esk_source) return NULL;
    EshkolWgslBuf out;
    eshkol_wgsl_buf_init(&out);
    EshkolWgslStatus st = eshkol_emit_visual_wgsl_from_esk(
        visual_id, esk_source, "<live-editor>", "live-edit", &out
    );
    if (st != EWGSL_OK || out.oom || !out.data) {
        eshkol_wgsl_buf_free(&out);
        return NULL;
    }
    return out.data;
}
