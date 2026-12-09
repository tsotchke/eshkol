/**
 * @file eshkol_multiphysics_emitter.c
 * @brief Zero-LLVM C99 Multiphysics Law-Kernel Emitter built on `vm_wgsl_emitter.c`.
 *
 * Emits verified WebGPU WGSL compute modules and portable `-ffp-contract=off`
 * C99 FP64 reference functions directly from pure Eshkol `.esk` law specs:
 *   1. Scalar Pressure-Space Geometric Multigrid PCG (Red-Black GS +
 *      Full-Weighting Restriction + Trilinear Prolongation + MAC Projection)
 *   2. Unified IPC-PPF Contact Solver (C^2 log-barrier + symbolic AD 1st/2nd
 *      derivatives + deterministic O(1) edge-colored GS + CSR gather, ZERO CAS
 *      spin loops, explicit fail-closed ERR_CAPACITY reporting)
 *   3. DEC Maxwell / MHD on Yee dual complex (structural d_2(d_1 E) == 0,
 *      unbounded ferromagnetic mu_r + Stockham 3D FFT Coulomb-gauge Biot-Savart,
 *      ZERO @workgroup_size(1) kernels)
 *   4. 9-Limb 288-Bit Exact Ledger Workgroup Tree-Reduction (2^-149 quantum,
 *      64-wide 2-level SRAM tree reduction, >100k writers zero u32 wrap,
 *      statically read-only peek + epoch-fenced commit_clear)
 *   5. Dirac-KS & SCF Plane-Wave DFT XC / Pseudopotential C99 law emission
 */

#if defined(__has_include)
#  if __has_include("eshkol/backend/eshkol_multiphysics_emitter.h")
#    include "eshkol/backend/eshkol_multiphysics_emitter.h"
#  else
#    include "eshkol_multiphysics_emitter.h"
#  endif
#else
#  include "eshkol_multiphysics_emitter.h"
#endif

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

static int mp_buf_reserve(EshkolWgslBuf* buf, size_t extra) {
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

static void mp_cat(EshkolWgslBuf* buf, const char* s) {
    if (!s) return;
    size_t n = strlen(s);
    if (!mp_buf_reserve(buf, n)) return;
    memcpy(buf->data + buf->len, s, n);
    buf->len += n;
    buf->data[buf->len] = '\0';
}

static void mp_fmt(EshkolWgslBuf* buf, const char* fmt, ...) {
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
    if (!mp_buf_reserve(buf, (size_t)needed)) {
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
 * ========================================================================== */

#define MP_ESK_MAX_DEPTH    64
#define MP_ESK_MAX_PARAMS   16
#define MP_ESK_MAX_BINDINGS 64

typedef struct {
    const char* src;
    size_t pos;
    size_t len;
    int err;
} MpEskLexer;

typedef struct {
    char name[64];
    EshkolSymNode* node;
} MpEskBinding;

typedef struct {
    EshkolSymArena* arena;
    char sig_params[MP_ESK_MAX_PARAMS][64];
    size_t sig_param_count;
    const char* const* var_names;
    size_t var_count;
    MpEskBinding env[MP_ESK_MAX_BINDINGS];
    size_t env_count;
    int depth;
    EshkolWgslStatus err;
} MpEskParseCtx;

static const char MP_STR_SLAB_TAG[] = "__mp_str_slab__";

typedef struct {
    EshkolSymSlab slab;
    size_t used;
    char buf[2048];
} MpStrSlab;

static const char* mp_intern_ident(EshkolSymArena* arena, const char* tok) {
    if (!arena || !tok) return NULL;
    size_t len = strlen(tok);
    if (len + 1u > sizeof(((MpStrSlab*)0)->buf)) return NULL;

    MpStrSlab* avail = NULL;
    for (EshkolSymSlab* s = arena->head; s; s = s->next) {
        if (s->len == ESHKOL_SYM_SLAB_CAP && s->nodes[0].name == MP_STR_SLAB_TAG) {
            MpStrSlab* ss = (MpStrSlab*)s;
            size_t pos = 0;
            while (pos < ss->used) {
                const char* entry = ss->buf + pos;
                if (strcmp(entry, tok) == 0) return entry;
                pos += strlen(entry) + 1u;
            }
            if (!avail && ss->used + len + 1u <= sizeof(ss->buf)) {
                avail = ss;
            }
        }
    }
    if (!avail) {
        avail = (MpStrSlab*)malloc(sizeof(MpStrSlab));
        if (!avail) return NULL;
        avail->slab.len = ESHKOL_SYM_SLAB_CAP;
        avail->slab.nodes[0].op = ESYM_CONST;
        avail->slab.nodes[0].name = MP_STR_SLAB_TAG;
        avail->used = 0u;
        if (arena->head) {
            avail->slab.next = arena->head->next;
            arena->head->next = &avail->slab;
        } else {
            avail->slab.next = NULL;
            arena->head = &avail->slab;
        }
    }
    char* dst = avail->buf + avail->used;
    memcpy(dst, tok, len + 1u);
    avail->used += len + 1u;
    return dst;
}

static void mp_lex_skip_ws(MpEskLexer* lx) {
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

static int mp_lex_peek(MpEskLexer* lx) {
    mp_lex_skip_ws(lx);
    if (lx->pos >= lx->len) return 0;
    return (unsigned char)lx->src[lx->pos];
}

static int mp_lex_next_tok(MpEskLexer* lx, char* out, size_t out_cap) {
    if (!out || out_cap < 2u) {
        lx->err = 1;
        return 0;
    }
    mp_lex_skip_ws(lx);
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
            lx->err = 1;
            return 0;
        }
        out[n++] = ch;
        lx->pos++;
    }
    out[n] = '\0';
    return n > 0 ? 1 : 0;
}

static void mp_lex_skip_form(MpEskLexer* lx) {
    char tok[128];
    int kind = mp_lex_next_tok(lx, tok, sizeof(tok));
    if (kind != 1 || strcmp(tok, "(") != 0) return;
    int depth = 1;
    while (depth > 0 && (kind = mp_lex_next_tok(lx, tok, sizeof(tok))) != 0) {
        if (kind == 1 && strcmp(tok, "(") == 0) depth++;
        else if (kind == 1 && strcmp(tok, ")") == 0) depth--;
    }
}

static int mp_parse_number(const char* s, double* out) {
    if (!s || !s[0]) return 0;
    char* end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0') return 0;
    *out = v;
    return 1;
}

static EshkolSymNode* mp_sym_deep_clone(EshkolSymArena* arena, const EshkolSymNode* n, int depth) {
    if (!n || depth > MP_ESK_MAX_DEPTH) return NULL;
    switch (n->op) {
    case ESYM_CONST: return eshkol_sym_const(arena, n->const_val);
    case ESYM_VAR:   return eshkol_sym_var(arena, n->name);
    case ESYM_PARAM: return eshkol_sym_param(arena, n->name);
    default: break;
    }
    if (n->right) {
        EshkolSymNode* l = mp_sym_deep_clone(arena, n->left, depth + 1);
        EshkolSymNode* r = mp_sym_deep_clone(arena, n->right, depth + 1);
        if (!l || !r) return NULL;
        return eshkol_sym_binop(arena, n->op, l, r);
    }
    EshkolSymNode* l = mp_sym_deep_clone(arena, n->left, depth + 1);
    if (!l) return NULL;
    return eshkol_sym_unop(arena, n->op, l);
}

static EshkolSymNode* mp_parse_expr(MpEskParseCtx* ctx, MpEskLexer* lx);

static EshkolSymNode* mp_parse_list_expr(MpEskParseCtx* ctx, MpEskLexer* lx) {
    if (++ctx->depth > MP_ESK_MAX_DEPTH) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    char op[128];
    int kind = mp_lex_next_tok(lx, op, sizeof(op));
    if (kind != 1) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        ctx->depth--;
        return NULL;
    }
    if (strcmp(op, "lambda") == 0 || strcmp(op, "closure") == 0 ||
        strcmp(op, "make-vector") == 0 || strcmp(op, "cons") == 0 ||
        strcmp(op, "list") == 0 || strcmp(op, "set!") == 0) {
        ctx->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
        ctx->depth--;
        return NULL;
    }
    if (strcmp(op, "let*") == 0 || strcmp(op, "let") == 0) {
        int is_let_star = (strcmp(op, "let*") == 0);
        char tok[128];
        if (mp_lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, "(") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG;
            ctx->depth--;
            return NULL;
        }
        size_t saved_env = ctx->env_count;
        MpEskBinding staged[MP_ESK_MAX_BINDINGS];
        size_t staged_count = 0;
        while (mp_lex_peek(lx) == '(') {
            mp_lex_next_tok(lx, tok, sizeof(tok));
            char bname[64];
            if (mp_lex_next_tok(lx, bname, sizeof(bname)) != 1) {
                ctx->err = EWGSL_ERR_INVALID_ARG;
                ctx->depth--;
                return NULL;
            }
            EshkolSymNode* val = mp_parse_expr(ctx, lx);
            if (!val || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
            if (mp_lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
                ctx->err = EWGSL_ERR_INVALID_ARG;
                ctx->depth--;
                return NULL;
            }
            if (is_let_star) {
                if (ctx->env_count >= MP_ESK_MAX_BINDINGS) {
                    ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL;
                }
                snprintf(ctx->env[ctx->env_count].name, sizeof(ctx->env[0].name), "%s", bname);
                ctx->env[ctx->env_count].node = val;
                ctx->env_count++;
            } else {
                if (staged_count >= MP_ESK_MAX_BINDINGS) {
                    ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL;
                }
                snprintf(staged[staged_count].name, sizeof(staged[0].name), "%s", bname);
                staged[staged_count].node = val;
                staged_count++;
            }
        }
        if (mp_lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG;
            ctx->depth--;
            return NULL;
        }
        if (!is_let_star) {
            for (size_t i = 0; i < staged_count; ++i) {
                if (ctx->env_count >= MP_ESK_MAX_BINDINGS) {
                    ctx->err = EWGSL_ERR_ALLOC; ctx->depth--; return NULL;
                }
                ctx->env[ctx->env_count++] = staged[i];
            }
        }
        EshkolSymNode* body = mp_parse_expr(ctx, lx);
        ctx->env_count = saved_env;
        if (!body || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
        if (mp_lex_next_tok(lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            ctx->err = EWGSL_ERR_INVALID_ARG;
            ctx->depth--;
            return NULL;
        }
        ctx->depth--;
        return body;
    }

    EshkolSymNode* args[16];
    size_t argc = 0;
    while (mp_lex_peek(lx) != ')' && mp_lex_peek(lx) != 0) {
        if (argc >= 16) { ctx->err = EWGSL_ERR_INVALID_ARG; ctx->depth--; return NULL; }
        EshkolSymNode* a = mp_parse_expr(ctx, lx);
        if (!a || ctx->err != EWGSL_OK) { ctx->depth--; return NULL; }
        args[argc++] = a;
    }
    char close_tok[8];
    if (mp_lex_next_tok(lx, close_tok, sizeof(close_tok)) != 1 || strcmp(close_tok, ")") != 0) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        ctx->depth--;
        return NULL;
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

    ctx->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
    return NULL;
}

static EshkolSymNode* mp_parse_expr(MpEskParseCtx* ctx, MpEskLexer* lx) {
    char tok[128];
    int kind = mp_lex_next_tok(lx, tok, sizeof(tok));
    if (kind != 1 || lx->err) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    if (strcmp(tok, "(") == 0) return mp_parse_list_expr(ctx, lx);
    double num = 0.0;
    if (mp_parse_number(tok, &num)) {
        if (!isfinite(num)) { ctx->err = EWGSL_ERR_NON_FINITE_CONST; return NULL; }
        return eshkol_sym_const(ctx->arena, num);
    }
    for (size_t i = ctx->env_count; i > 0; --i) {
        if (strcmp(ctx->env[i - 1].name, tok) == 0) {
            EshkolSymNode* cloned = mp_sym_deep_clone(ctx->arena, ctx->env[i - 1].node, 0);
            if (!cloned) ctx->err = EWGSL_ERR_ALLOC;
            return cloned;
        }
    }
    int declared = 0;
    for (size_t i = 0; i < ctx->sig_param_count; ++i) {
        if (strcmp(ctx->sig_params[i], tok) == 0) { declared = 1; break; }
    }
    if (!declared) {
        ctx->err = EWGSL_ERR_INVALID_ARG;
        return NULL;
    }
    const char* interned = mp_intern_ident(ctx->arena, tok);
    if (!interned) { ctx->err = EWGSL_ERR_ALLOC; return NULL; }
    for (size_t i = 0; i < ctx->var_count; ++i) {
        if (strcmp(ctx->var_names[i], tok) == 0) {
            return eshkol_sym_var(ctx->arena, interned);
        }
    }
    return eshkol_sym_param(ctx->arena, interned);
}

EshkolWgslStatus eshkol_mp_parse_esk_define(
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

    MpEskLexer lx = { esk_source, 0, strlen(esk_source), 0 };
    char tok[128];
    while (mp_lex_peek(&lx) != 0 && !lx.err) {
        if (mp_lex_peek(&lx) != '(') {
            mp_lex_next_tok(&lx, tok, sizeof(tok));
            continue;
        }
        size_t form_start = lx.pos;
        mp_lex_next_tok(&lx, tok, sizeof(tok));
        if (mp_lex_next_tok(&lx, tok, sizeof(tok)) != 1) break;
        if (strcmp(tok, "define") != 0 || mp_lex_peek(&lx) != '(') {
            lx.pos = form_start;
            mp_lex_skip_form(&lx);
            continue;
        }
        mp_lex_next_tok(&lx, tok, sizeof(tok));
        char fn_name[128];
        if (mp_lex_next_tok(&lx, fn_name, sizeof(fn_name)) != 1) return EWGSL_ERR_INVALID_ARG;
        if (strcmp(fn_name, define_name) != 0) {
            lx.pos = form_start;
            mp_lex_skip_form(&lx);
            continue;
        }

        MpEskParseCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.arena = arena;
        ctx.var_names = var_names;
        ctx.var_count = var_count;
        ctx.err = EWGSL_OK;

        while (mp_lex_peek(&lx) != ')' && mp_lex_peek(&lx) != 0) {
            if (mp_lex_peek(&lx) == '(') {
                mp_lex_next_tok(&lx, tok, sizeof(tok));
                char pname[64];
                if (mp_lex_next_tok(&lx, pname, sizeof(pname)) != 1) return EWGSL_ERR_INVALID_ARG;
                if (ctx.sig_param_count >= MP_ESK_MAX_PARAMS) return EWGSL_ERR_INVALID_ARG;
                snprintf(ctx.sig_params[ctx.sig_param_count++], 64, "%s", pname);
                int d = 1;
                while (d > 0 && mp_lex_next_tok(&lx, tok, sizeof(tok))) {
                    if (strcmp(tok, "(") == 0) d++;
                    else if (strcmp(tok, ")") == 0) d--;
                }
            } else {
                char pname[64];
                if (mp_lex_next_tok(&lx, pname, sizeof(pname)) != 1) return EWGSL_ERR_INVALID_ARG;
                if (ctx.sig_param_count >= MP_ESK_MAX_PARAMS) return EWGSL_ERR_INVALID_ARG;
                snprintf(ctx.sig_params[ctx.sig_param_count++], 64, "%s", pname);
            }
        }
        if (mp_lex_next_tok(&lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            return EWGSL_ERR_INVALID_ARG;
        }
        if (ctx.sig_param_count != var_count) return EWGSL_ERR_INVALID_ARG;
        for (size_t i = 0; i < var_count; ++i) {
            if (strcmp(ctx.sig_params[i], var_names[i]) != 0) return EWGSL_ERR_INVALID_ARG;
        }

        size_t before_ret = lx.pos;
        if (mp_lex_next_tok(&lx, tok, sizeof(tok)) == 1 && strcmp(tok, ":") == 0) {
            if (mp_lex_next_tok(&lx, tok, sizeof(tok)) != 1) return EWGSL_ERR_INVALID_ARG;
        } else {
            lx.pos = before_ret;
        }

        EshkolSymNode* body = mp_parse_expr(&ctx, &lx);
        if (!body || ctx.err != EWGSL_OK || lx.err) {
            return ctx.err != EWGSL_OK ? ctx.err : EWGSL_ERR_INVALID_ARG;
        }
        if (mp_lex_next_tok(&lx, tok, sizeof(tok)) != 1 || strcmp(tok, ")") != 0) {
            return EWGSL_ERR_INVALID_ARG;
        }
        EshkolSymNode* simp = eshkol_sym_simplify(arena, body);
        if (!simp) return EWGSL_ERR_ALLOC;
        *out_expr = simp;
        return EWGSL_OK;
    }
    return EWGSL_ERR_INVALID_ARG;
}

static int mp_esk_has_define(const char* esk_source, const char* define_name) {
    if (!esk_source || !define_name) return 0;
    MpEskLexer lx = { esk_source, 0, strlen(esk_source), 0 };
    char tok[128];
    while (mp_lex_peek(&lx) != 0 && !lx.err) {
        if (mp_lex_peek(&lx) != '(') {
            mp_lex_next_tok(&lx, tok, sizeof(tok));
            continue;
        }
        size_t start = lx.pos;
        mp_lex_next_tok(&lx, tok, sizeof(tok));
        if (mp_lex_next_tok(&lx, tok, sizeof(tok)) == 1 &&
            strcmp(tok, "define") == 0 && mp_lex_peek(&lx) == '(') {
            mp_lex_next_tok(&lx, tok, sizeof(tok));
            char fn_name[128];
            if (mp_lex_next_tok(&lx, fn_name, sizeof(fn_name)) == 1 &&
                strcmp(fn_name, define_name) == 0) {
                return 1;
            }
        }
        lx.pos = start;
        mp_lex_skip_form(&lx);
    }
    return lx.err ? -1 : 0;
}

/* ============================================================================
 * Spec Parsers for All 5 Step-5 Multiphysics Solvers
 * ========================================================================== */

static const char* DEFAULT_PRESSURE_ESK =
    "(define (face-mobility inv_rho_a inv_rho_b) (/ (* 2.0 (* inv_rho_a inv_rho_b)) (+ inv_rho_a inv_rho_b)))\n"
    "(define (helmholtz-diag inv_h2 mob_sum sigma) (+ (* inv_h2 mob_sum) sigma))\n"
    "(define (pressure-flux-step inv_rho_face dp dt inv_h) (* (* dt inv_rho_face) (* dp inv_h)))\n"
    "(define (mms-analytic-pressure x y z) (* (sin (* 6.283185307179586 x)) (* (sin (* 6.283185307179586 y)) (sin (* 6.283185307179586 z)))))\n"
    "(define (mms-analytic-rhs x y z) (* 118.4352528130723 (* (sin (* 6.283185307179586 x)) (* (sin (* 6.283185307179586 y)) (sin (* 6.283185307179586 z))))))\n";

static const char* DEFAULT_IPC_ESK =
    "(define (ipc-log-barrier d d_hat) (- (* (* (- d d_hat) (- d d_hat)) (log (/ d d_hat)))))\n"
    "(define (ipc-implicit-step-denom dt kappa hess w_nn) (+ 1.0 (* (* dt dt) (* kappa (* hess w_nn)))))\n"
    "(define (delassus-restitution-impulse vn restitution w_nn) (max 0.0 (/ (* (- (+ 1.0 restitution)) vn) w_nn)))\n";

static const char* DEFAULT_DEC_ESK =
    "(define (hodge-dual-h b_val inv_mu0 mu_r) (/ (* b_val inv_mu0) mu_r))\n"
    "(define (faraday-edge-update b_old dt curl_e) (- b_old (* dt curl_e)))\n"
    "(define (ampere-face-update e_old dt inv_eps curl_h j_curr) (+ e_old (* (* dt inv_eps) (- curl_h j_curr))))\n"
    "(define (biot-savart-greens mu0 k2) (/ mu0 k2))\n"
    "(define (maxwell-magnetic-pressure b2 inv_mu0) (* 0.5 (* inv_mu0 b2)))\n"
    "(define (harmonic-face-sigma sigma_a sigma_b) (/ (* 2.0 (* sigma_a sigma_b)) (+ sigma_a sigma_b)))\n";

static const char* DEFAULT_LEDGER_ESK =
    "(define (ledger-limb-count unit_one) (* 9.0 unit_one))\n"
    "(define (ledger-quantum-exponent unit_one) (* -149.0 unit_one))\n"
    "(define (ledger-workgroup-width unit_one) (* 64.0 unit_one))\n"
    "(define (ledger-conservation-drift total_after total_before) (abs (- total_after total_before)))\n";

static const char* DEFAULT_DIRAC_DFT_ESK =
    "(define (slater-exchange-eps rs) (/ -0.4581652932831429 rs))\n"
    "(define (pz81-corr-high-rs rs) (/ -0.1423 (+ 1.0 (+ (* 1.0529 (sqrt rs)) (* 0.3334 rs)))))\n"
    "(define (pz81-corr-low-rs rs) (+ (* 0.0311 (log rs)) (+ -0.048 (+ (* 0.0020 (* rs (log rs))) (* -0.0116 rs)))))\n"
    "(define (dirac-hydrogen-1s Z c_light) (* (* c_light c_light) (- (sqrt (- 1.0 (/ (* Z Z) (* c_light c_light)))) 1.0)))\n"
    "(define (local-pseudopotential-g Zv omega g2 rc) (* (/ (* -12.566370614359172 Zv) (* omega g2)) (cos (* (sqrt g2) rc))))\n";

EshkolWgslStatus eshkol_mp_pressure_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolPressureMgSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->workgroup_size_1d = 64u;
    out_spec->workgroup_dim_3d = 4u;
    const char* src = esk_source ? esk_source : DEFAULT_PRESSURE_ESK;

    const char* v_mob[2]  = { "inv_rho_a", "inv_rho_b" };
    const char* v_diag[3] = { "inv_h2", "mob_sum", "sigma" };
    const char* v_flux[4] = { "inv_rho_face", "dp", "dt", "inv_h" };
    const char* v_xyz[3]  = { "x", "y", "z" };

    EshkolSymNode* n = NULL;
    EshkolWgslStatus st;
    st = eshkol_mp_parse_esk_define(arena, src, "face-mobility", v_mob, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->face_mobility_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "helmholtz-diag", v_diag, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->helmholtz_diag_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "pressure-flux-step", v_flux, 4, &n);
    if (st != EWGSL_OK) return st;
    out_spec->flux_step_expr = n;

    {
        int has_p = mp_esk_has_define(src, "mms-analytic-pressure");
        if (has_p < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_p > 0) {
            st = eshkol_mp_parse_esk_define(arena, src, "mms-analytic-pressure", v_xyz, 3, &n);
            if (st != EWGSL_OK) return st;
            out_spec->mms_pressure_expr = n;
        } else {
            st = eshkol_mp_parse_esk_define(arena, DEFAULT_PRESSURE_ESK, "mms-analytic-pressure", v_xyz, 3, &n);
            if (st != EWGSL_OK) return st;
            out_spec->mms_pressure_expr = n;
        }
    }
    {
        int has_rhs = mp_esk_has_define(src, "mms-analytic-rhs");
        if (has_rhs < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_rhs > 0) {
            st = eshkol_mp_parse_esk_define(arena, src, "mms-analytic-rhs", v_xyz, 3, &n);
            if (st != EWGSL_OK) return st;
            out_spec->mms_rhs_expr = n;
        } else {
            st = eshkol_mp_parse_esk_define(arena, DEFAULT_PRESSURE_ESK, "mms-analytic-rhs", v_xyz, 3, &n);
            if (st != EWGSL_OK) return st;
            out_spec->mms_rhs_expr = n;
        }
    }
    return EWGSL_OK;
}

EshkolWgslStatus eshkol_mp_ipc_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolIpcContactSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->workgroup_size_1d = 64u;
    const char* src = esk_source ? esk_source : DEFAULT_IPC_ESK;

    const char* v_bar[2]  = { "d", "d_hat" };
    const char* v_den[4]  = { "dt", "kappa", "hess", "w_nn" };
    const char* v_rest[3] = { "vn", "restitution", "w_nn" };

    EshkolSymNode* n = NULL;
    EshkolWgslStatus st;
    st = eshkol_mp_parse_esk_define(arena, src, "ipc-log-barrier", v_bar, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->barrier_expr = n;

    /* Automatic 1st & 2nd symbolic derivatives wrt d using Eshkol AD */
    EshkolSymNode* d1 = eshkol_sym_diff(arena, n, "d", &st);
    if (st != EWGSL_OK || !d1) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    out_spec->barrier_d1_expr = d1;

    EshkolSymNode* d2 = eshkol_sym_diff(arena, d1, "d", &st);
    if (st != EWGSL_OK || !d2) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    out_spec->barrier_d2_expr = d2;

    st = eshkol_mp_parse_esk_define(arena, src, "ipc-implicit-step-denom", v_den, 4, &n);
    if (st != EWGSL_OK) return st;
    out_spec->implicit_denom_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "delassus-restitution-impulse", v_rest, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->restitution_expr = n;

    return EWGSL_OK;
}

EshkolWgslStatus eshkol_mp_dec_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolDecMaxwellSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->workgroup_size_1d = 64u;
    out_spec->workgroup_dim_3d = 4u;
    const char* src = esk_source ? esk_source : DEFAULT_DEC_ESK;

    const char* v_hodge[3] = { "b_val", "inv_mu0", "mu_r" };
    const char* v_far[3]   = { "b_old", "dt", "curl_e" };
    const char* v_amp[5]   = { "e_old", "dt", "inv_eps", "curl_h", "j_curr" };
    const char* v_bs[2]    = { "mu0", "k2" };
    const char* v_mp[2]    = { "b2", "inv_mu0" };
    const char* v_hs[2]    = { "sigma_a", "sigma_b" };

    EshkolSymNode* n = NULL;
    EshkolWgslStatus st;
    st = eshkol_mp_parse_esk_define(arena, src, "hodge-dual-h", v_hodge, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->hodge_dual_h_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "faraday-edge-update", v_far, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->faraday_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "ampere-face-update", v_amp, 5, &n);
    if (st != EWGSL_OK) return st;
    out_spec->ampere_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "biot-savart-greens", v_bs, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->biot_savart_g_expr = n;

    {
        int has_mp = mp_esk_has_define(src, "maxwell-magnetic-pressure");
        if (has_mp < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_mp > 0) {
            st = eshkol_mp_parse_esk_define(arena, src, "maxwell-magnetic-pressure", v_mp, 2, &n);
            if (st != EWGSL_OK) return st;
            out_spec->maxwell_mag_p_expr = n;
        } else {
            st = eshkol_mp_parse_esk_define(arena, DEFAULT_DEC_ESK, "maxwell-magnetic-pressure", v_mp, 2, &n);
            if (st != EWGSL_OK) return st;
            out_spec->maxwell_mag_p_expr = n;
        }
    }

    {
        int has_hs = mp_esk_has_define(src, "harmonic-face-sigma");
        if (has_hs < 0) return EWGSL_ERR_INVALID_ARG;
        if (has_hs > 0) {
            st = eshkol_mp_parse_esk_define(arena, src, "harmonic-face-sigma", v_hs, 2, &n);
            if (st != EWGSL_OK) return st;
            out_spec->harmonic_sigma_expr = n;
        } else {
            st = eshkol_mp_parse_esk_define(arena, DEFAULT_DEC_ESK, "harmonic-face-sigma", v_hs, 2, &n);
            if (st != EWGSL_OK) return st;
            out_spec->harmonic_sigma_expr = n;
        }
    }

    return EWGSL_OK;
}

#define MP_EMIT_MAX_DEPTH 256

static int mp_eval_const_unit_expr_depth(const EshkolSymNode* n, double* out, int depth) {
    if (!n || depth > MP_EMIT_MAX_DEPTH) return 0;
    double l = 0.0, r = 0.0;
    switch (n->op) {
    case ESYM_CONST: *out = n->const_val; return 1;
    case ESYM_VAR:   *out = 1.0; return 1;
    case ESYM_NEG:   if (!mp_eval_const_unit_expr_depth(n->left, &l, depth + 1)) return 0; *out = -l; return 1;
    case ESYM_ADD:   if (!mp_eval_const_unit_expr_depth(n->left, &l, depth + 1) || !mp_eval_const_unit_expr_depth(n->right, &r, depth + 1)) return 0; *out = l + r; return 1;
    case ESYM_SUB:   if (!mp_eval_const_unit_expr_depth(n->left, &l, depth + 1) || !mp_eval_const_unit_expr_depth(n->right, &r, depth + 1)) return 0; *out = l - r; return 1;
    case ESYM_MUL:   if (!mp_eval_const_unit_expr_depth(n->left, &l, depth + 1) || !mp_eval_const_unit_expr_depth(n->right, &r, depth + 1)) return 0; *out = l * r; return 1;
    case ESYM_DIV:   if (!mp_eval_const_unit_expr_depth(n->left, &l, depth + 1) || !mp_eval_const_unit_expr_depth(n->right, &r, depth + 1) || r == 0.0) return 0; *out = l / r; return 1;
    default: return 0;
    }
}

static int mp_eval_const_unit_expr(const EshkolSymNode* n, double* out) {
    return mp_eval_const_unit_expr_depth(n, out, 0);
}

EshkolWgslStatus eshkol_mp_ledger_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolExactLedgerSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    const char* src = esk_source ? esk_source : DEFAULT_LEDGER_ESK;

    const char* v_one[1] = { "unit_one" };
    const char* v_drift[2] = { "total_after", "total_before" };
    EshkolSymNode* n = NULL;
    double val = 0.0;
    EshkolWgslStatus st;

    st = eshkol_mp_parse_esk_define(arena, src, "ledger-limb-count", v_one, 1, &n);
    if (st != EWGSL_OK || !mp_eval_const_unit_expr(n, &val) || (int)llround(val) != 9) {
        return st != EWGSL_OK ? st : EWGSL_ERR_INVALID_ARG;
    }
    out_spec->word_count = 9u;

    st = eshkol_mp_parse_esk_define(arena, src, "ledger-quantum-exponent", v_one, 1, &n);
    if (st != EWGSL_OK || !mp_eval_const_unit_expr(n, &val) || (int)llround(val) != -149) {
        return st != EWGSL_OK ? st : EWGSL_ERR_INVALID_ARG;
    }
    out_spec->quantum_exponent = -149;

    st = eshkol_mp_parse_esk_define(arena, src, "ledger-workgroup-width", v_one, 1, &n);
    if (st != EWGSL_OK || !mp_eval_const_unit_expr(n, &val) || (int)llround(val) != 64) {
        return st != EWGSL_OK ? st : EWGSL_ERR_INVALID_ARG;
    }
    out_spec->workgroup_size_1d = 64u;

    st = eshkol_mp_parse_esk_define(arena, src, "ledger-conservation-drift", v_drift, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->drift_expr = n;

    return EWGSL_OK;
}

EshkolWgslStatus eshkol_mp_dirac_dft_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolDiracDftSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    const char* src = esk_source ? esk_source : DEFAULT_DIRAC_DFT_ESK;

    const char* v_rs[1] = { "rs" };
    const char* v_h1s[2] = { "Z", "c_light" };
    const char* v_pp[4] = { "Zv", "omega", "g2", "rc" };

    EshkolSymNode* n = NULL;
    EshkolSymNode* dn = NULL;
    EshkolWgslStatus st;

    st = eshkol_mp_parse_esk_define(arena, src, "slater-exchange-eps", v_rs, 1, &n);
    if (st != EWGSL_OK) return st;
    dn = eshkol_sym_diff(arena, n, "rs", &st);
    if (st != EWGSL_OK || !dn) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    out_spec->slater_ex_expr = n;
    out_spec->slater_ex_drs_expr = dn;

    st = eshkol_mp_parse_esk_define(arena, src, "pz81-corr-high-rs", v_rs, 1, &n);
    if (st != EWGSL_OK) return st;
    dn = eshkol_sym_diff(arena, n, "rs", &st);
    if (st != EWGSL_OK || !dn) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    out_spec->pz81_hi_expr = n;
    out_spec->pz81_hi_drs_expr = dn;

    st = eshkol_mp_parse_esk_define(arena, src, "pz81-corr-low-rs", v_rs, 1, &n);
    if (st != EWGSL_OK) return st;
    dn = eshkol_sym_diff(arena, n, "rs", &st);
    if (st != EWGSL_OK || !dn) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    out_spec->pz81_lo_expr = n;
    out_spec->pz81_lo_drs_expr = dn;

    st = eshkol_mp_parse_esk_define(arena, src, "dirac-hydrogen-1s", v_h1s, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->dirac_h1s_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "local-pseudopotential-g", v_pp, 4, &n);
    if (st != EWGSL_OK) return st;
    out_spec->local_pp_expr = n;

    return EWGSL_OK;
}

/* ============================================================================
 * Portable C99 FP64 Expression Emitter Helper
 * ========================================================================== */

static EshkolWgslStatus mp_emit_c99_expr_depth(const EshkolSymNode* expr, EshkolWgslBuf* out, int depth) {
    if (!expr || !out) return EWGSL_ERR_NULL;
    if (depth > MP_EMIT_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    switch (expr->op) {
    case ESYM_CONST: {
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        char tmp[64];
        snprintf(tmp, sizeof(tmp), "%.17g", expr->const_val);
        mp_cat(out, tmp);
        if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) mp_cat(out, ".0");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_VAR:
    case ESYM_PARAM:
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        mp_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG:
        mp_cat(out, "(-(");
        {
            EshkolWgslStatus s = mp_emit_c99_expr_depth(expr->left, out, depth + 1);
            if (s != EWGSL_OK) return s;
        }
        mp_cat(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        const char* sym = expr->op == ESYM_ADD ? " + "
                        : expr->op == ESYM_SUB ? " - "
                        : expr->op == ESYM_MUL ? " * " : " / ";
        mp_cat(out, "(");
        EshkolWgslStatus s = mp_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mp_cat(out, sym);
        s = mp_emit_c99_expr_depth(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mp_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* fn = expr->op == ESYM_POW ? "pow("
                       : expr->op == ESYM_MIN ? "fmin(" : "fmax(";
        mp_cat(out, fn);
        EshkolWgslStatus s = mp_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mp_cat(out, ", ");
        s = mp_emit_c99_expr_depth(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mp_cat(out, ")");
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
                       : expr->op == ESYM_LOG  ? "log(" : "fabs(";
        mp_cat(out, fn);
        EshkolWgslStatus s = mp_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        mp_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

static EshkolWgslStatus mp_emit_c99_expr(const EshkolSymNode* expr, EshkolWgslBuf* out) {
    return mp_emit_c99_expr_depth(expr, out, 0);
}

/* ============================================================================
 * 1. Scalar Pressure-Space Geometric Multigrid PCG WGSL Emitter
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_pressure_mg_pcg_wgsl(
    const EshkolPressureMgSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->face_mobility_expr || !spec->helmholtz_diag_expr || !spec->flux_step_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg1 = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    uint32_t wg3 = spec->workgroup_dim_3d ? spec->workgroup_dim_3d : 4u;

    mp_cat(out,
        "// Auto-emitted by eshkol_multiphysics_emitter.c from pressure_mg_pcg.esk\n"
        "// 1-scalar-per-node N-unknown Geometric Multigrid V-cycle PCG + MAC projection\n\n"
        "struct PressureParams {\n"
        "  nx: u32,\n"
        "  ny: u32,\n"
        "  nz: u32,\n"
        "  color: u32,\n"
        "  inv_h: f32,\n"
        "  inv_h2: f32,\n"
        "  dt: f32,\n"
        "  sigma: f32,\n"
        "  omega: f32,\n"
        "  scalar_a: f32,\n"
        "  scalar_b: f32,\n"
        "  count: u32,\n"
        "};\n\n"
        "fn p_idx(ix: u32, iy: u32, iz: u32, nx: u32, ny: u32) -> u32 {\n"
        "  return (iz * ny + iy) * nx + ix;\n"
        "}\n\n"
        "fn eshkol_face_mobility(inv_rho_a: f32, inv_rho_b: f32) -> f32 {\n"
        "  return "
    );
    EshkolWgslStatus st = eshkol_wgsl_emit_expr(spec->face_mobility_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn eshkol_helmholtz_diag(inv_h2: f32, mob_sum: f32, sigma: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->helmholtz_diag_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn eshkol_pressure_flux_step(inv_rho_face: f32, dp: f32, dt: f32, inv_h: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->flux_step_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    mp_cat(out, ";\n}\n\n");

    /* Module 1: Red-Black Gauss-Seidel smoother + Residual + SpMV */
    mp_fmt(out,
        "// === MODULE: mg_smooth_residual ===\n"
        "@group(0) @binding(0) var<uniform> params: PressureParams;\n"
        "@group(0) @binding(1) var<storage, read_write> p_field: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> rhs_field: array<f32>;\n"
        "@group(0) @binding(3) var<storage, read> inv_rho: array<f32>;\n"
        "@group(0) @binding(4) var<storage, read_write> res_field: array<f32>;\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_rbgs_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  if (((ix + iy + iz) & 1u) != params.color) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let ir_c = inv_rho[idx];\n"
        "  let i_xm = p_idx(xm, iy, iz, nx, ny);\n"
        "  let i_xp = p_idx(xp, iy, iz, nx, ny);\n"
        "  let i_ym = p_idx(ix, ym, iz, nx, ny);\n"
        "  let i_yp = p_idx(ix, yp, iz, nx, ny);\n"
        "  let i_zm = p_idx(ix, iy, zm, nx, ny);\n"
        "  let i_zp = p_idx(ix, iy, zp, nx, ny);\n"
        "  let m_xm = eshkol_face_mobility(ir_c, inv_rho[i_xm]);\n"
        "  let m_xp = eshkol_face_mobility(ir_c, inv_rho[i_xp]);\n"
        "  let m_ym = eshkol_face_mobility(ir_c, inv_rho[i_ym]);\n"
        "  let m_yp = eshkol_face_mobility(ir_c, inv_rho[i_yp]);\n"
        "  let m_zm = eshkol_face_mobility(ir_c, inv_rho[i_zm]);\n"
        "  let m_zp = eshkol_face_mobility(ir_c, inv_rho[i_zp]);\n"
        "  let mob_sum = m_xm + m_xp + m_ym + m_yp + m_zm + m_zp;\n"
        "  let diag = eshkol_helmholtz_diag(params.inv_h2, mob_sum, params.sigma);\n"
        "  let nb_sum = m_xm * p_field[i_xm] + m_xp * p_field[i_xp] +\n"
        "               m_ym * p_field[i_ym] + m_yp * p_field[i_yp] +\n"
        "               m_zm * p_field[i_zm] + m_zp * p_field[i_zp];\n"
        "  let p_gs = (rhs_field[idx] + params.inv_h2 * nb_sum) / max(diag, 1e-20);\n"
        "  p_field[idx] = (1.0 - params.omega) * p_field[idx] + params.omega * p_gs;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_residual(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let ir_c = inv_rho[idx];\n"
        "  let i_xm = p_idx(xm, iy, iz, nx, ny);\n"
        "  let i_xp = p_idx(xp, iy, iz, nx, ny);\n"
        "  let i_ym = p_idx(ix, ym, iz, nx, ny);\n"
        "  let i_yp = p_idx(ix, yp, iz, nx, ny);\n"
        "  let i_zm = p_idx(ix, iy, zm, nx, ny);\n"
        "  let i_zp = p_idx(ix, iy, zp, nx, ny);\n"
        "  let m_xm = eshkol_face_mobility(ir_c, inv_rho[i_xm]);\n"
        "  let m_xp = eshkol_face_mobility(ir_c, inv_rho[i_xp]);\n"
        "  let m_ym = eshkol_face_mobility(ir_c, inv_rho[i_ym]);\n"
        "  let m_yp = eshkol_face_mobility(ir_c, inv_rho[i_yp]);\n"
        "  let m_zm = eshkol_face_mobility(ir_c, inv_rho[i_zm]);\n"
        "  let m_zp = eshkol_face_mobility(ir_c, inv_rho[i_zp]);\n"
        "  let mob_sum = m_xm + m_xp + m_ym + m_yp + m_zm + m_zp;\n"
        "  let diag = eshkol_helmholtz_diag(params.inv_h2, mob_sum, params.sigma);\n"
        "  let nb_sum = m_xm * p_field[i_xm] + m_xp * p_field[i_xp] +\n"
        "               m_ym * p_field[i_ym] + m_yp * p_field[i_yp] +\n"
        "               m_zm * p_field[i_zm] + m_zp * p_field[i_zp];\n"
        "  let ap = diag * p_field[idx] - params.inv_h2 * nb_sum;\n"
        "  res_field[idx] = rhs_field[idx] - ap;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_spmv(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let ir_c = inv_rho[idx];\n"
        "  let i_xm = p_idx(xm, iy, iz, nx, ny);\n"
        "  let i_xp = p_idx(xp, iy, iz, nx, ny);\n"
        "  let i_ym = p_idx(ix, ym, iz, nx, ny);\n"
        "  let i_yp = p_idx(ix, yp, iz, nx, ny);\n"
        "  let i_zm = p_idx(ix, iy, zm, nx, ny);\n"
        "  let i_zp = p_idx(ix, iy, zp, nx, ny);\n"
        "  let m_xm = eshkol_face_mobility(ir_c, inv_rho[i_xm]);\n"
        "  let m_xp = eshkol_face_mobility(ir_c, inv_rho[i_xp]);\n"
        "  let m_ym = eshkol_face_mobility(ir_c, inv_rho[i_ym]);\n"
        "  let m_yp = eshkol_face_mobility(ir_c, inv_rho[i_yp]);\n"
        "  let m_zm = eshkol_face_mobility(ir_c, inv_rho[i_zm]);\n"
        "  let m_zp = eshkol_face_mobility(ir_c, inv_rho[i_zp]);\n"
        "  let mob_sum = m_xm + m_xp + m_ym + m_yp + m_zm + m_zp;\n"
        "  let diag = eshkol_helmholtz_diag(params.inv_h2, mob_sum, params.sigma);\n"
        "  let nb_sum = m_xm * p_field[i_xm] + m_xp * p_field[i_xp] +\n"
        "               m_ym * p_field[i_ym] + m_yp * p_field[i_yp] +\n"
        "               m_zm * p_field[i_zm] + m_zp * p_field[i_zp];\n"
        "  res_field[idx] = diag * p_field[idx] - params.inv_h2 * nb_sum;\n"
        "}\n\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    /* Module 2: Symmetric Cell-Centered Full-Weighting Restriction & Trilinear Prolongation */
    mp_fmt(out,
        "// === MODULE: mg_transfer ===\n"
        "@group(0) @binding(0) var<uniform> params: PressureParams;\n"
        "@group(0) @binding(1) var<storage, read_write> fine_buf: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read_write> coarse_buf: array<f32>;\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_restrict_fw(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let fnx = params.nx; let fny = params.ny; let fnz = params.nz;\n"
        "  let cnx = fnx >> 1u; let cny = fny >> 1u; let cnz = fnz >> 1u;\n"
        "  let cx = gid.x; let cy = gid.y; let cz = gid.z;\n"
        "  if (cx >= cnx || cy >= cny || cz >= cnz) { return; }\n"
        "  let w = array<f32, 4>(0.125, 0.375, 0.375, 0.125);\n"
        "  var acc: f32 = 0.0;\n"
        "  for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {\n"
        "    let fz = (cz * 2u + dz + fnz - 1u) %% fnz;\n"
        "    let wz = w[dz];\n"
        "    for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {\n"
        "      let fy = (cy * 2u + dy + fny - 1u) %% fny;\n"
        "      let wyz = wz * w[dy];\n"
        "      for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {\n"
        "        let fx = (cx * 2u + dx + fnx - 1u) %% fnx;\n"
        "        acc += wyz * w[dx] * fine_buf[p_idx(fx, fy, fz, fnx, fny)];\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  coarse_buf[p_idx(cx, cy, cz, cnx, cny)] = acc;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_restrict_inv_rho(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let fnx = params.nx; let fny = params.ny; let fnz = params.nz;\n"
        "  let cnx = fnx >> 1u; let cny = fny >> 1u; let cnz = fnz >> 1u;\n"
        "  let cx = gid.x; let cy = gid.y; let cz = gid.z;\n"
        "  if (cx >= cnx || cy >= cny || cz >= cnz) { return; }\n"
        "  // Harmonic coarsening of 1/rho preserves effective permeability across density jumps\n"
        "  var inv_acc: f32 = 0.0;\n"
        "  for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {\n"
        "    for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {\n"
        "      for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {\n"
        "        let ir = max(fine_buf[p_idx(cx * 2u + dx, cy * 2u + dy, cz * 2u + dz, fnx, fny)], 1.0e-30);\n"
        "        inv_acc += 1.0 / ir;\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  coarse_buf[p_idx(cx, cy, cz, cnx, cny)] = 8.0 / inv_acc;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mg_prolong_trilinear_add(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let fnx = params.nx; let fny = params.ny; let fnz = params.nz;\n"
        "  let fx = gid.x; let fy = gid.y; let fz = gid.z;\n"
        "  if (fx >= fnx || fy >= fny || fz >= fnz) { return; }\n"
        "  let cnx = fnx >> 1u; let cny = fny >> 1u; let cnz = fnz >> 1u;\n"
        "  let cx0 = fx >> 1u;\n"
        "  let cy0 = fy >> 1u;\n"
        "  let cz0 = fz >> 1u;\n"
        "  let cx1 = select((cx0 + 1u) %% cnx, (cx0 + cnx - 1u) %% cnx, (fx & 1u) == 0u);\n"
        "  let cy1 = select((cy0 + 1u) %% cny, (cy0 + cny - 1u) %% cny, (fy & 1u) == 0u);\n"
        "  let cz1 = select((cz0 + 1u) %% cnz, (cz0 + cnz - 1u) %% cnz, (fz & 1u) == 0u);\n"
        "  let c000 = coarse_buf[p_idx(cx0, cy0, cz0, cnx, cny)];\n"
        "  let c100 = coarse_buf[p_idx(cx1, cy0, cz0, cnx, cny)];\n"
        "  let c010 = coarse_buf[p_idx(cx0, cy1, cz0, cnx, cny)];\n"
        "  let c110 = coarse_buf[p_idx(cx1, cy1, cz0, cnx, cny)];\n"
        "  let c001 = coarse_buf[p_idx(cx0, cy0, cz1, cnx, cny)];\n"
        "  let c101 = coarse_buf[p_idx(cx1, cy0, cz1, cnx, cny)];\n"
        "  let c011 = coarse_buf[p_idx(cx0, cy1, cz1, cnx, cny)];\n"
        "  let c111 = coarse_buf[p_idx(cx1, cy1, cz1, cnx, cny)];\n"
        "  let interp = (27.0 * c000 + 9.0 * (c100 + c010 + c001) +\n"
        "                3.0 * (c110 + c101 + c011) + c111) * (1.0 / 64.0);\n"
        "  fine_buf[p_idx(fx, fy, fz, fnx, fny)] += interp;\n"
        "}\n\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    /* Module 3: PCG vector algebra & 64-wide tree reductions (ZERO @workgroup_size(1)) */
    mp_fmt(out,
        "// === MODULE: pcg_ops ===\n"
        "@group(0) @binding(0) var<uniform> params: PressureParams;\n"
        "@group(0) @binding(1) var<storage, read_write> vec_a: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> vec_b: array<f32>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_zero(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i < params.count) { vec_a[i] = 0.0; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_copy(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i < params.count) { vec_a[i] = vec_b[i]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_axpy(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i < params.count) {\n"
        "    vec_a[i] = params.scalar_a * vec_a[i] + params.scalar_b * vec_b[i];\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_shift_const(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i < params.count) {\n"
        "    vec_a[i] = vec_a[i] + params.scalar_a;\n"
        "  }\n"
        "}\n\n"
        "// === MODULE: pcg_reduce ===\n"
        "@group(0) @binding(0) var<uniform> params: PressureParams;\n"
        "@group(0) @binding(1) var<storage, read> vec_a: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> vec_b: array<f32>;\n"
        "@group(0) @binding(3) var<storage, read_write> partials: array<vec4<f32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> partials_out: array<vec4<f32>>;\n\n"
        "var<workgroup> wg_red: array<vec4<f32>, %u>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_dot_reduce_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x;\n"
        "  let l = lid.x;\n"
        "  var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
        "  if (i < params.count) {\n"
        "    let a = vec_a[i];\n"
        "    let b = vec_b[i];\n"
        "    v = vec4<f32>(a * b, a * a, a, abs(a));\n"
        "  }\n"
        "  wg_red[l] = v;\n"
        "  workgroupBarrier();\n"
        "  var stride: u32 = %uu;\n"
        "  loop {\n"
        "    if (stride == 0u) { break; }\n"
        "    if (l < stride) {\n"
        "      let other = wg_red[l + stride];\n"
        "      wg_red[l] = vec4<f32>(\n"
        "        wg_red[l].x + other.x,\n"
        "        wg_red[l].y + other.y,\n"
        "        wg_red[l].z + other.z,\n"
        "        max(wg_red[l].w, other.w)\n"
        "      );\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    stride = stride >> 1u;\n"
        "  }\n"
        "  if (l == 0u) {\n"
        "    partials[wgid.x] = wg_red[0];\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn pcg_dot_reduce_pass2(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x;\n"
        "  let l = lid.x;\n"
        "  var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
        "  if (i < params.count) {\n"
        "    v = partials[i];\n"
        "  }\n"
        "  wg_red[l] = v;\n"
        "  workgroupBarrier();\n"
        "  var stride: u32 = %uu;\n"
        "  loop {\n"
        "    if (stride == 0u) { break; }\n"
        "    if (l < stride) {\n"
        "      let other = wg_red[l + stride];\n"
        "      wg_red[l] = vec4<f32>(\n"
        "        wg_red[l].x + other.x,\n"
        "        wg_red[l].y + other.y,\n"
        "        wg_red[l].z + other.z,\n"
        "        max(wg_red[l].w, other.w)\n"
        "      );\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    stride = stride >> 1u;\n"
        "  }\n"
        "  if (l == 0u) {\n"
        "    partials_out[wgid.x] = wg_red[0];\n"
        "  }\n"
        "}\n\n",
        wg1, wg1, wg1, wg1, wg1, wg1, wg1 >> 1u, wg1, wg1 >> 1u
    );

    /* Module 4: Staggered MAC Velocity Divergence & Pressure Projection */
    mp_fmt(out,
        "// === MODULE: mac_projection ===\n"
        "@group(0) @binding(0) var<uniform> params: PressureParams;\n"
        "@group(0) @binding(1) var<storage, read_write> vel_faces: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> p_field: array<f32>;\n"
        "@group(0) @binding(3) var<storage, read> inv_rho: array<f32>;\n"
        "@group(0) @binding(4) var<storage, read_write> div_out: array<f32>;\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mac_compute_rhs(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let vc = vel_faces[idx];\n"
        "  let ux_m = vel_faces[p_idx(xm, iy, iz, nx, ny)].x;\n"
        "  let vy_m = vel_faces[p_idx(ix, ym, iz, nx, ny)].y;\n"
        "  let wz_m = vel_faces[p_idx(ix, iy, zm, nx, ny)].z;\n"
        "  let div_v = ((vc.x - ux_m) + (vc.y - vy_m) + (vc.z - wz_m)) * params.inv_h;\n"
        "  div_out[idx] = -div_v / params.dt;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mac_compute_div(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let vc = vel_faces[idx];\n"
        "  let ux_m = vel_faces[p_idx(xm, iy, iz, nx, ny)].x;\n"
        "  let vy_m = vel_faces[p_idx(ix, ym, iz, nx, ny)].y;\n"
        "  let wz_m = vel_faces[p_idx(ix, iy, zm, nx, ny)].z;\n"
        "  div_out[idx] = ((vc.x - ux_m) + (vc.y - vy_m) + (vc.z - wz_m)) * params.inv_h;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn mac_project_vel(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = p_idx(ix, iy, iz, nx, ny);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let pc = p_field[idx];\n"
        "  let ir_c = inv_rho[idx];\n"
        "  let i_xp = p_idx(xp, iy, iz, nx, ny);\n"
        "  let i_yp = p_idx(ix, yp, iz, nx, ny);\n"
        "  let i_zp = p_idx(ix, iy, zp, nx, ny);\n"
        "  let mx = eshkol_face_mobility(ir_c, inv_rho[i_xp]);\n"
        "  let my = eshkol_face_mobility(ir_c, inv_rho[i_yp]);\n"
        "  let mz = eshkol_face_mobility(ir_c, inv_rho[i_zp]);\n"
        "  var vc = vel_faces[idx];\n"
        "  vc.x -= eshkol_pressure_flux_step(mx, p_field[i_xp] - pc, params.dt, params.inv_h);\n"
        "  vc.y -= eshkol_pressure_flux_step(my, p_field[i_yp] - pc, params.dt, params.inv_h);\n"
        "  vc.z -= eshkol_pressure_flux_step(mz, p_field[i_zp] - pc, params.dt, params.inv_h);\n"
        "  vel_faces[idx] = vc;\n"
        "}\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 2. Unified IPC-PPF Contact Solver WGSL Emitter (ZERO CAS Spin Loops!)
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_ipc_ppf_contact_wgsl(
    const EshkolIpcContactSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->barrier_expr || !spec->barrier_d1_expr ||
        !spec->barrier_d2_expr || !spec->implicit_denom_expr || !spec->restitution_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg1 = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;

    mp_cat(out,
        "// Auto-emitted by eshkol_multiphysics_emitter.c from ipc_ppf_contact.esk\n"
        "// Smooth C^2 IPC log-barrier + symbolic AD b'(d), b''(d)\n"
        "// ZERO CAS spin loops: deterministic O(1) edge-colored GS + CSR gather\n"
        "// Explicit fail-closed ERR_CAPACITY_BIT (bit 0) on contact pair overflow\n\n"
        "const ERR_CAPACITY_BIT: u32 = 1u;\n"
        "const ERR_INTERPENETRATION_BIT: u32 = 2u;\n"
        "const ERR_NONFINITE_BIT: u32 = 4u;\n\n"
        "struct IpcParams {\n"
        "  body_count: u32,\n"
        "  max_pairs: u32,\n"
        "  active_color: u32,\n"
        "  num_colors: u32,\n"
        "  dt: f32,\n"
        "  d_hat: f32,\n"
        "  kappa: f32,\n"
        "  restitution: f32,\n"
        "  mu_friction: f32,\n"
        "  broad_margin: f32,\n"
        "  total_candidate_pairs: u32,\n"
        "  pad1: u32,\n"
        "};\n\n"
        "struct ContactPair {\n"
        "  body_a: u32,\n"
        "  body_b: u32,\n"
        "  color: u32,\n"
        "  flags: u32,\n"
        "};\n\n"
        "fn ipc_barrier_energy(d: f32, d_hat: f32) -> f32 {\n"
        "  if (d >= d_hat) { return 0.0; }\n"
        "  return "
    );
    EshkolWgslStatus st = eshkol_wgsl_emit_expr(spec->barrier_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn ipc_barrier_grad(d: f32, d_hat: f32) -> f32 {\n"
        "  if (d >= d_hat) { return 0.0; }\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->barrier_d1_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn ipc_barrier_hess(d: f32, d_hat: f32) -> f32 {\n"
        "  if (d >= d_hat) { return 0.0; }\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->barrier_d2_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn ipc_implicit_denom(dt: f32, kappa: f32, hess: f32, w_nn: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->implicit_denom_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn delassus_restitution_impulse(vn: f32, restitution: f32, w_nn: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->restitution_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn ipc_canonical_edge_color(a: u32, b: u32, n: u32) -> u32 {\n"
        "  let m = select(n, n - 1u, (n & 1u) == 0u);\n"
        "  if (m == 0u) { return 0u; }\n"
        "  if (b == m) { return (2u * a) % m; }\n"
        "  return (a + b) % m;\n"
        "}\n\n"
        "fn f32_noopt(x: f32, zero_u: u32) -> f32 {\n"
        "  return bitcast<f32>(bitcast<u32>(x) ^ zero_u);\n"
        "}\n\n"
    );

    /* Module 1: Broadphase detection + O(1) conflict-free edge coloring + fail-closed ERR_CAPACITY */
    mp_fmt(out,
        "// === MODULE: ipc_broadphase ===\n"
        "@group(0) @binding(0) var<uniform> params: IpcParams;\n"
        "@group(0) @binding(1) var<storage, read> bodies: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> pairs: array<ContactPair>;\n"
        "@group(0) @binding(3) var<storage, read_write> status_flags: array<atomic<u32>>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_clear_error_flags(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x < 4u) {\n"
        "    atomicStore(&status_flags[gid.x], 0u);\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_clear_step_counters(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x == 1u || gid.x == 2u) {\n"
        "    atomicStore(&status_flags[gid.x], 0u);\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(8, 8)\n"
        "fn ipc_detect_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let a = gid.x;\n"
        "  let b = gid.y;\n"
        "  let n = params.body_count;\n"
        "  if (a >= n || b >= n || a >= b) { return; }\n"
        "  let pa = bodies[4u * a + 0u];\n"
        "  let pb = bodies[4u * b + 0u];\n"
        "  let diff = pa.xyz - pb.xyz;\n"
        "  let dist = length(diff);\n"
        "  let gap = dist - (pa.w + pb.w);\n"
        "  if (gap < params.d_hat + params.broad_margin) {\n"
        "    let slot = atomicAdd(&status_flags[1], 1u);\n"
        "    if (slot >= params.max_pairs) {\n"
        "      atomicOr(&status_flags[0], ERR_CAPACITY_BIT);\n"
        "      return;\n"
        "    }\n"
        "    let color = ipc_canonical_edge_color(a, b, n);\n"
        "    pairs[slot] = ContactPair(a, b, color, 1u);\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_finalize_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x == 0u) {\n"
        "    let raw = atomicLoad(&status_flags[1]);\n"
        "    let clamped = min(raw, params.max_pairs);\n"
        "    atomicStore(&status_flags[2], clamped);\n"
        "  }\n"
        "}\n\n",
        wg1, wg1, wg1
    );

    /* Module 2: Deterministic Graph-Colored Gauss-Seidel Delassus + IPC Barrier Solver (ZERO atomics on bodies) */
    mp_fmt(out,
        "// === MODULE: ipc_colored_solve ===\n"
        "@group(0) @binding(0) var<uniform> params: IpcParams;\n"
        "@group(0) @binding(1) var<storage, read_write> bodies: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> pairs: array<ContactPair>;\n"
        "@group(0) @binding(3) var<storage, read_write> status_flags: array<atomic<u32>>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_colored_gs_pass(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let e = gid.x;\n"
        "  let active_pairs = atomicLoad(&status_flags[2]);\n"
        "  if (e >= active_pairs) { return; }\n"
        "  let pair = pairs[e];\n"
        "  if (pair.color != params.active_color) { return; }\n"
        "  let a = pair.body_a;\n"
        "  let b = pair.body_b;\n"
        "  let pos_a = bodies[4u * a + 0u];\n"
        "  let pos_b = bodies[4u * b + 0u];\n"
        "  var vel_a = bodies[4u * a + 1u];\n"
        "  var vel_b = bodies[4u * b + 1u];\n"
        "  var omg_a = bodies[4u * a + 2u];\n"
        "  var omg_b = bodies[4u * b + 2u];\n"
        "  let diff = pos_a.xyz - pos_b.xyz;\n"
        "  let dist = length(diff);\n"
        "  if (dist < 1e-8) { atomicOr(&status_flags[0], ERR_INTERPENETRATION_BIT); return; }\n"
        "  let n = diff / dist;\n"
        "  let gap = dist - (pos_a.w + pos_b.w);\n"
        "  if (gap <= 0.0) {\n"
        "    atomicOr(&status_flags[0], ERR_INTERPENETRATION_BIT);\n"
        "  }\n"
        "  if (gap >= params.d_hat) { return; }\n"
        "  // Shared contact point p_c guarantees x_a + r_a == x_b + r_b == p_c identically\n"
        "  // so any equal-and-opposite impulse (+J, -J) conserves linear AND angular momentum.\n"
        "  let p_c = 0.5 * (pos_a.xyz + pos_b.xyz) + 0.5 * (pos_b.w - pos_a.w) * n;\n"
        "  let r_a = p_c - pos_a.xyz;\n"
        "  let r_b = p_c - pos_b.xyz;\n"
        "  let v_ca = vel_a.xyz + cross(omg_a.xyz, r_a);\n"
        "  let v_cb = vel_b.xyz + cross(omg_b.xyz, r_b);\n"
        "  let v_rel = v_ca - v_cb;\n"
        "  let vn = dot(v_rel, n);\n"
        "  let w_a = vel_a.w;\n"
        "  let w_b = vel_b.w;\n"
        "  let iinv_a = omg_a.w;\n"
        "  let iinv_b = omg_b.w;\n"
        "  let ran = cross(r_a, n);\n"
        "  let rbn = cross(r_b, n);\n"
        "  let w_nn = w_a + w_b + iinv_a * dot(ran, ran) + iinv_b * dot(rbn, rbn);\n"
        "  if (w_nn <= 1e-20) { return; }\n"
        "  let d_safe = max(gap, 1e-5 * params.d_hat);\n"
        "  let b_grad = ipc_barrier_grad(d_safe, params.d_hat);\n"
        "  let b_hess = max(0.0, ipc_barrier_hess(d_safe, params.d_hat));\n"
        "  let denom = ipc_implicit_denom(params.dt, params.kappa, b_hess, w_nn);\n"
        "  let j_ipc = max(0.0, params.dt * params.kappa * (-b_grad) / denom);\n"
        "  var j_rest: f32 = 0.0;\n"
        "  if (gap < 0.65 * params.d_hat && vn < 0.0) {\n"
        "    j_rest = delassus_restitution_impulse(vn, params.restitution, w_nn);\n"
        "  }\n"
        "  let j_n = max(j_rest, j_ipc);\n"
        "  var j_vec = j_n * n;\n"
        "  let v_tan = v_rel - vn * n;\n"
        "  let vt_len = length(v_tan);\n"
        "  if (vt_len > 1e-7 && params.mu_friction > 0.0 && j_n > 0.0) {\n"
        "    let t_dir = v_tan / vt_len;\n"
        "    let rat = cross(r_a, t_dir);\n"
        "    let rbt = cross(r_b, t_dir);\n"
        "    let w_tt = w_a + w_b + iinv_a * dot(rat, rat) + iinv_b * dot(rbt, rbt);\n"
        "    let jt_unc = -vt_len / max(w_tt, 1e-20);\n"
        "    let jt_lim = params.mu_friction * j_n;\n"
        "    let j_t = clamp(jt_unc, -jt_lim, jt_lim);\n"
        "    j_vec += j_t * t_dir;\n"
        "  }\n"
        "  let z_bar = params.pad1;\n"
        "  let m_a_raw = bodies[4u * a + 3u].w;\n"
        "  let m_b_raw = bodies[4u * b + 3u].w;\n"
        "  let m_a = select(m_a_raw, 1.0 / max(w_a, 1e-30), m_a_raw <= 0.0 && w_a > 0.0);\n"
        "  let m_b = select(m_b_raw, 1.0 / max(w_b, 1e-30), m_b_raw <= 0.0 && w_b > 0.0);\n"
        "  var v_a_new = vel_a.xyz;\n"
        "  var j_eff = j_vec;\n"
        "  if (w_a > 0.0 && m_a > 0.0) {\n"
        "    v_a_new = vec3<f32>(\n"
        "      f32_noopt(vel_a.x + j_vec.x / m_a, z_bar),\n"
        "      f32_noopt(vel_a.y + j_vec.y / m_a, z_bar),\n"
        "      f32_noopt(vel_a.z + j_vec.z / m_a, z_bar)\n"
        "    );\n"
        "    // Exact realized impulse on body a eliminates double-rounding momentum drift\n"
        "    j_eff = m_a * vec3<f32>(\n"
        "      f32_noopt(v_a_new.x - vel_a.x, z_bar),\n"
        "      f32_noopt(v_a_new.y - vel_a.y, z_bar),\n"
        "      f32_noopt(v_a_new.z - vel_a.z, z_bar)\n"
        "    );\n"
        "  }\n"
        "  let dv_b = select(vec3<f32>(0.0), j_eff / m_b, w_b > 0.0 && m_b > 0.0);\n"
        "  vel_a = vec4<f32>(v_a_new, w_a);\n"
        "  vel_b = vec4<f32>(vel_b.xyz - dv_b, w_b);\n"
        "  omg_a = vec4<f32>(omg_a.xyz + iinv_a * cross(r_a, j_eff), iinv_a);\n"
        "  omg_b = vec4<f32>(omg_b.xyz - iinv_b * cross(r_b, j_eff), iinv_b);\n"
        "  bodies[4u * a + 1u] = vel_a;\n"
        "  bodies[4u * b + 1u] = vel_b;\n"
        "  bodies[4u * a + 2u] = omg_a;\n"
        "  bodies[4u * b + 2u] = omg_b;\n"
        "  atomicAdd(&status_flags[3], 1u);\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_integrate_bodies(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= params.body_count) { return; }\n"
        "  var pos = bodies[4u * i + 0u];\n"
        "  let vel = bodies[4u * i + 1u];\n"
        "  let aux = bodies[4u * i + 3u];\n"
        "  if (vel.w > 0.0) {\n"
        "    // Uniform-barriered Kahan double-float integration (immune to fast-math reassociation)\n"
        "    let z = params.pad1;\n"
        "    let step = params.dt * vel.xyz;\n"
        "    let y = step - aux.xyz;\n"
        "    let t = vec3<f32>(\n"
        "      f32_noopt(pos.x + y.x, z),\n"
        "      f32_noopt(pos.y + y.y, z),\n"
        "      f32_noopt(pos.z + y.z, z)\n"
        "    );\n"
        "    let dt_hi = vec3<f32>(\n"
        "      f32_noopt(t.x - pos.x, z),\n"
        "      f32_noopt(t.y - pos.y, z),\n"
        "      f32_noopt(t.z - pos.z, z)\n"
        "    );\n"
        "    let comp = dt_hi - y;\n"
        "    bodies[4u * i + 0u] = vec4<f32>(t, pos.w);\n"
        "    bodies[4u * i + 3u] = vec4<f32>(comp, aux.w);\n"
        "  }\n"
        "}\n\n",
        wg1, wg1
    );

    /* Module 3: Deterministic CSR Gather IPC Barrier Kernel (zero atomics, arbitrary degree) */
    mp_fmt(out,
        "// === MODULE: ipc_csr_gather ===\n"
        "@group(0) @binding(0) var<uniform> params: IpcParams;\n"
        "@group(0) @binding(1) var<storage, read> bodies_in: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> bodies_out: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read> csr_offsets: array<u32>;\n"
        "@group(0) @binding(4) var<storage, read> csr_neighbors: array<u32>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn ipc_csr_barrier_gather(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= params.body_count) { return; }\n"
        "  let pos_i = bodies_in[4u * i + 0u];\n"
        "  let vel_i = bodies_in[4u * i + 1u];\n"
        "  let omg_i = bodies_in[4u * i + 2u];\n"
        "  let ext_i = bodies_in[4u * i + 3u];\n"
        "  var dv = vec3<f32>(0.0, 0.0, 0.0);\n"
        "  var dw = vec3<f32>(0.0, 0.0, 0.0);\n"
        "  let start = csr_offsets[i];\n"
        "  let end_idx = csr_offsets[i + 1u];\n"
        "  for (var k: u32 = start; k < end_idx; k = k + 1u) {\n"
        "    let j = csr_neighbors[k];\n"
        "    if (j >= params.body_count || j == i) { continue; }\n"
        "    let pos_j = bodies_in[4u * j + 0u];\n"
        "    let vel_j = bodies_in[4u * j + 1u];\n"
        "    let omg_j = bodies_in[4u * j + 2u];\n"
        "    let diff = pos_i.xyz - pos_j.xyz;\n"
        "    let dist = length(diff);\n"
        "    if (dist < 1e-8) { continue; }\n"
        "    let gap = dist - (pos_i.w + pos_j.w);\n"
        "    if (gap >= params.d_hat) { continue; }\n"
        "    let n = diff / dist;\n"
        "    let p_c = 0.5 * (pos_i.xyz + pos_j.xyz) + 0.5 * (pos_j.w - pos_i.w) * n;\n"
        "    let r_i = p_c - pos_i.xyz;\n"
        "    let r_j = p_c - pos_j.xyz;\n"
        "    let rin = cross(r_i, n);\n"
        "    let rjn = cross(r_j, n);\n"
        "    let d_safe = max(gap, 1e-5 * params.d_hat);\n"
        "    let b_grad = ipc_barrier_grad(d_safe, params.d_hat);\n"
        "    let b_hess = max(0.0, ipc_barrier_hess(d_safe, params.d_hat));\n"
        "    let w_nn = vel_i.w + vel_j.w + omg_i.w * dot(rin, rin) + omg_j.w * dot(rjn, rjn);\n"
        "    let denom = ipc_implicit_denom(params.dt, params.kappa, b_hess, max(w_nn, 1e-20));\n"
        "    let j_ipc = max(0.0, params.dt * params.kappa * (-b_grad) / denom);\n"
        "    dv += vel_i.w * (j_ipc * n);\n"
        "    dw += omg_i.w * cross(r_i, j_ipc * n);\n"
        "  }\n"
        "  bodies_out[4u * i + 0u] = pos_i;\n"
        "  bodies_out[4u * i + 1u] = vec4<f32>(vel_i.xyz + dv, vel_i.w);\n"
        "  bodies_out[4u * i + 2u] = vec4<f32>(omg_i.xyz + dw, omg_i.w);\n"
        "  bodies_out[4u * i + 3u] = ext_i;\n"
        "}\n",
        wg1
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 3. DEC Maxwell / MHD + 3D Stockham FFT Biot-Savart WGSL Emitter
 *    (Structural d_2(d_1 E) == 0, unbounded mu_r, ZERO @workgroup_size(1))
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_dec_maxwell_mhd_wgsl(
    const EshkolDecMaxwellSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->hodge_dual_h_expr || !spec->faraday_expr ||
        !spec->ampere_expr || !spec->biot_savart_g_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg1 = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    uint32_t wg3 = spec->workgroup_dim_3d ? spec->workgroup_dim_3d : 4u;

    mp_cat(out,
        "// Auto-emitted by eshkol_multiphysics_emitter.c from dec_maxwell_mhd.esk\n"
        "// Discrete Exterior Calculus (DEC) Yee dual-complex Maxwell/MHD\n"
        "// Structural d_2(d_1 E) == 0 + unbounded mu_r + 3D FFT Coulomb Biot-Savart\n"
        "// Zero serial 1-thread workgroup kernels.\n\n"
        "const TWO_PI: f32 = 6.283185307179586;\n"
        "const PI: f32 = 3.141592653589793;\n\n"
        "struct DecParams {\n"
        "  nx: u32,\n"
        "  ny: u32,\n"
        "  nz: u32,\n"
        "  stage: u32,\n"
        "  dt: f32,\n"
        "  inv_mu0: f32,\n"
        "  inv_eps0: f32,\n"
        "  mu0: f32,\n"
        "  fft_dir: f32,\n"
        "  fft_axis: u32,\n"
        "  pad0: u32,\n"
        "  pad1: u32,\n"
        "  inv_h: vec4<f32>,\n"
        "  k_scale: vec4<f32>,\n"
        "};\n\n"
        "fn dec_idx(ix: u32, iy: u32, iz: u32, nx: u32, ny: u32) -> u32 {\n"
        "  return (iz * ny + iy) * nx + ix;\n"
        "}\n\n"
        "fn eshkol_hodge_dual_h(b_val: f32, inv_mu0: f32, mu_r: f32) -> f32 {\n"
        "  return "
    );
    EshkolWgslStatus st = eshkol_wgsl_emit_expr(spec->hodge_dual_h_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn eshkol_faraday_update(b_old: f32, dt: f32, curl_e: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->faraday_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn eshkol_ampere_update(e_old: f32, dt: f32, inv_eps: f32, curl_h: f32, j_curr: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->ampere_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    mp_cat(out,
        ";\n}\n\n"
        "fn eshkol_biot_savart_greens(mu0: f32, k2: f32) -> f32 {\n"
        "  return "
    );
    st = eshkol_wgsl_emit_expr(spec->biot_savart_g_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    mp_cat(out, ";\n}\n\n");

    if (spec->maxwell_mag_p_expr) {
        mp_cat(out, "fn eshkol_maxwell_magnetic_pressure(b2: f32, inv_mu0: f32) -> f32 {\n  return ");
        st = eshkol_wgsl_emit_expr(spec->maxwell_mag_p_expr, NULL, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, ";\n}\n\n");
    } else {
        mp_cat(out, "fn eshkol_maxwell_magnetic_pressure(b2: f32, inv_mu0: f32) -> f32 {\n  return 0.5 * inv_mu0 * b2;\n}\n\n");
    }

    if (spec->harmonic_sigma_expr) {
        mp_cat(out, "fn eshkol_harmonic_face_sigma(sigma_a: f32, sigma_b: f32) -> f32 {\n  return ");
        st = eshkol_wgsl_emit_expr(spec->harmonic_sigma_expr, NULL, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, ";\n}\n\n");
    } else {
        mp_cat(out, "fn eshkol_harmonic_face_sigma(sigma_a: f32, sigma_b: f32) -> f32 {\n  return (2.0 * sigma_a * sigma_b) / (sigma_a + sigma_b);\n}\n\n");
    }

    /* Module 1: DEC Yee Dual-Complex Weyl-Potential Faraday + Hodge-Star + Ampere + d_2 B diagnostic */
    mp_fmt(out,
        "// === MODULE: dec_yee_step ===\n"
        "@group(0) @binding(0) var<uniform> params: DecParams;\n"
        "@group(0) @binding(1) var<storage, read_write> e_form: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> b_form: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> h_form: array<vec4<f32>>;\n"
        "@group(0) @binding(4) var<storage, read> mu_r_faces: array<vec4<f32>>;\n"
        "@group(0) @binding(5) var<storage, read> j_src: array<vec4<f32>>;\n"
        "@group(0) @binding(6) var<storage, read_write> div_b_out: array<f32>;\n"
        "@group(0) @binding(7) var<storage, read_write> a_weyl: array<vec4<f32>>;\n"
        "@group(0) @binding(8) var<storage, read> b0_form: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn dec_weyl_advance(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let idx = dec_idx(ix, iy, iz, params.nx, params.ny);\n"
        "  // Primal 1-form temporal (Weyl) potential: A_W^{n+1/2} = A_W^{n-1/2} + dt * E^n\n"
        "  a_weyl[idx] = a_weyl[idx] + params.dt * e_form[idx];\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn dec_faraday_hodge(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let ac = a_weyl[idx];\n"
        "  let ax_p = a_weyl[dec_idx(xp, iy, iz, nx, ny)];\n"
        "  let ay_p = a_weyl[dec_idx(ix, yp, iz, nx, ny)];\n"
        "  let az_p = a_weyl[dec_idx(ix, iy, zp, nx, ny)];\n"
        "  // Exact structural DEC Faraday preserving initial B0: B = B0 - d_1(A_W) => d_2(B) = d_2(B0)\n"
        "  let d1_x = (ay_p.z - ac.z) * params.inv_h.y - (az_p.y - ac.y) * params.inv_h.z;\n"
        "  let d1_y = (az_p.x - ac.x) * params.inv_h.z - (ax_p.z - ac.z) * params.inv_h.x;\n"
        "  let d1_z = (ax_p.y - ac.y) * params.inv_h.x - (ay_p.x - ac.x) * params.inv_h.y;\n"
        "  let b0 = b0_form[idx];\n"
        "  let bx = eshkol_faraday_update(b0.x, 1.0, d1_x);\n"
        "  let by = eshkol_faraday_update(b0.y, 1.0, d1_y);\n"
        "  let bz = eshkol_faraday_update(b0.z, 1.0, d1_z);\n"
        "  b_form[idx] = vec4<f32>(bx, by, bz, 0.0);\n"
        "  // Dual Hodge star *2 with UNBOUNDED mu_r > 0 (guarded >= 1e-12; iron core mu_r = 5000+ supported)\n"
        "  let mr = mu_r_faces[idx];\n"
        "  let hx = eshkol_hodge_dual_h(bx, params.inv_mu0, max(mr.x, 1e-12));\n"
        "  let hy = eshkol_hodge_dual_h(by, params.inv_mu0, max(mr.y, 1e-12));\n"
        "  let hz = eshkol_hodge_dual_h(bz, params.inv_mu0, max(mr.z, 1e-12));\n"
        "  h_form[idx] = vec4<f32>(hx, hy, hz, 0.0);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn dec_ampere_update(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let xm = select(ix - 1u, nx - 1u, ix == 0u);\n"
        "  let ym = select(iy - 1u, ny - 1u, iy == 0u);\n"
        "  let zm = select(iz - 1u, nz - 1u, iz == 0u);\n"
        "  let hc = h_form[idx];\n"
        "  let hx_m = h_form[dec_idx(xm, iy, iz, nx, ny)];\n"
        "  let hy_m = h_form[dec_idx(ix, ym, iz, nx, ny)];\n"
        "  let hz_m = h_form[dec_idx(ix, iy, zm, nx, ny)];\n"
        "  // Dual coboundary d_1*(H) on dual faces (primal edges)\n"
        "  let ch_x = (hc.z - hy_m.z) * params.inv_h.y - (hc.y - hz_m.y) * params.inv_h.z;\n"
        "  let ch_y = (hc.x - hz_m.x) * params.inv_h.z - (hc.z - hx_m.z) * params.inv_h.x;\n"
        "  let ch_z = (hc.y - hx_m.y) * params.inv_h.x - (hc.x - hy_m.x) * params.inv_h.y;\n"
        "  let e_old = e_form[idx];\n"
        "  let jc = j_src[idx];\n"
        "  let eps_r = max(mu_r_faces[idx].w, 1e-6);\n"
        "  let inv_eps = params.inv_eps0 / eps_r;\n"
        "  let ex = eshkol_ampere_update(e_old.x, params.dt, inv_eps, ch_x, jc.x);\n"
        "  let ey = eshkol_ampere_update(e_old.y, params.dt, inv_eps, ch_y, jc.y);\n"
        "  let ez = eshkol_ampere_update(e_old.z, params.dt, inv_eps, ch_z, jc.z);\n"
        "  e_form[idx] = vec4<f32>(ex, ey, ez, 0.0);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn dec_div_b_diagnostic(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) { return; }\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let xp = select(ix + 1u, 0u, ix + 1u == nx);\n"
        "  let yp = select(iy + 1u, 0u, iy + 1u == ny);\n"
        "  let zp = select(iz + 1u, 0u, iz + 1u == nz);\n"
        "  let bc = b_form[idx];\n"
        "  let bx_p = b_form[dec_idx(xp, iy, iz, nx, ny)].x;\n"
        "  let by_p = b_form[dec_idx(ix, yp, iz, nx, ny)].y;\n"
        "  let bz_p = b_form[dec_idx(ix, iy, zp, nx, ny)].z;\n"
        "  div_b_out[idx] = (bx_p - bc.x) * params.inv_h.x + (by_p - bc.y) * params.inv_h.y + (bz_p - bc.z) * params.inv_h.z;\n"
        "}\n\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    /* Module 2: 3D Parallel Stockham Radix-2 FFT (all @workgroup_size(64), zero serial kernels) */
    mp_fmt(out,
        "// === MODULE: fft_stockham ===\n"
        "@group(0) @binding(0) var<uniform> params: DecParams;\n"
        "@group(0) @binding(1) var<storage, read> re_in: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> im_in: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> re_out: array<vec4<f32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> im_out: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fft_stockham_pass(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let total_butterflies = (nx * ny * nz) >> 1u;\n"
        "  let tid = gid.x;\n"
        "  if (tid >= total_butterflies) { return; }\n"
        "  let axis = params.fft_axis;\n"
        "  var n_axis: u32 = nx;\n"
        "  if (axis == 1u) { n_axis = ny; }\n"
        "  else if (axis == 2u) { n_axis = nz; }\n"
        "  let half_n = n_axis >> 1u;\n"
        "  let m = 1u << params.stage;\n"
        "  let t = tid %% half_n;\n"
        "  let batch = tid / half_n;\n"
        "  let p = t %% m;\n"
        "  let q = t / m;\n"
        "  let i0 = q * m + p;\n"
        "  let i1 = i0 + half_n;\n"
        "  let o0 = q * (m << 1u) + p;\n"
        "  let o1 = o0 + m;\n"
        "  var idx_i0: u32 = 0u; var idx_i1: u32 = 0u;\n"
        "  var idx_o0: u32 = 0u; var idx_o1: u32 = 0u;\n"
        "  if (axis == 0u) {\n"
        "    let iy = batch %% ny;\n"
        "    let iz = batch / ny;\n"
        "    idx_i0 = dec_idx(i0, iy, iz, nx, ny); idx_i1 = dec_idx(i1, iy, iz, nx, ny);\n"
        "    idx_o0 = dec_idx(o0, iy, iz, nx, ny); idx_o1 = dec_idx(o1, iy, iz, nx, ny);\n"
        "  } else if (axis == 1u) {\n"
        "    let ix = batch %% nx;\n"
        "    let iz = batch / nx;\n"
        "    idx_i0 = dec_idx(ix, i0, iz, nx, ny); idx_i1 = dec_idx(ix, i1, iz, nx, ny);\n"
        "    idx_o0 = dec_idx(ix, o0, iz, nx, ny); idx_o1 = dec_idx(ix, o1, iz, nx, ny);\n"
        "  } else {\n"
        "    let ix = batch %% nx;\n"
        "    let iy = batch / nx;\n"
        "    idx_i0 = dec_idx(ix, iy, i0, nx, ny); idx_i1 = dec_idx(ix, iy, i1, nx, ny);\n"
        "    idx_o0 = dec_idx(ix, iy, o0, nx, ny); idx_o1 = dec_idx(ix, iy, o1, nx, ny);\n"
        "  }\n"
        "  let angle = params.fft_dir * PI * f32(p) / f32(m);\n"
        "  let wr = cos(angle);\n"
        "  let wi = sin(angle);\n"
        "  let ar = re_in[idx_i0]; let ai = im_in[idx_i0];\n"
        "  let br = re_in[idx_i1]; let bi = im_in[idx_i1];\n"
        "  let wbr = wr * br - wi * bi;\n"
        "  let wbi = wr * bi + wi * br;\n"
        "  re_out[idx_o0] = ar + wbr;\n"
        "  im_out[idx_o0] = ai + wbi;\n"
        "  re_out[idx_o1] = ar - wbr;\n"
        "  im_out[idx_o1] = ai - wbi;\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fft_scale_norm(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let total = params.nx * params.ny * params.nz;\n"
        "  let i = gid.x;\n"
        "  if (i >= total) { return; }\n"
        "  let inv_n = 1.0 / f32(total);\n"
        "  re_out[i] = re_in[i] * inv_n;\n"
        "  im_out[i] = im_in[i] * inv_n;\n"
        "}\n\n",
        wg1, wg1
    );

    /* Module 3: Spectral Coulomb-Gauge Vector Potential & Biot-Savart Curl (k . A_hat = 0, B = i k x A) */
    mp_fmt(out,
        "// === MODULE: fft_biot_savart ===\n"
        "@group(0) @binding(0) var<uniform> params: DecParams;\n"
        "@group(0) @binding(1) var<storage, read> j_re: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> j_im: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> a_re: array<vec4<f32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> a_im: array<vec4<f32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> b_re: array<vec4<f32>>;\n"
        "@group(0) @binding(6) var<storage, read_write> b_im: array<vec4<f32>>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fft_coulomb_biot_savart(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let nx = params.nx; let ny = params.ny; let nz = params.nz;\n"
        "  let total = nx * ny * nz;\n"
        "  let idx = gid.x;\n"
        "  if (idx >= total) { return; }\n"
        "  let ix = idx %% nx;\n"
        "  let iy = (idx / nx) %% ny;\n"
        "  let iz = idx / (nx * ny);\n"
        "  let kx_i = select(i32(ix), i32(ix) - i32(nx), ix >= (nx >> 1u));\n"
        "  let ky_i = select(i32(iy), i32(iy) - i32(ny), iy >= (ny >> 1u));\n"
        "  let kz_i = select(i32(iz), i32(iz) - i32(nz), iz >= (nz >> 1u));\n"
        "  let k = vec3<f32>(f32(kx_i), f32(ky_i), f32(kz_i)) * params.k_scale.xyz;\n"
        "  let k2 = dot(k, k);\n"
        "  if (k2 < 1e-12) {\n"
        "    a_re[idx] = vec4<f32>(0.0);\n"
        "    a_im[idx] = vec4<f32>(0.0);\n"
        "    b_re[idx] = vec4<f32>(0.0);\n"
        "    b_im[idx] = vec4<f32>(0.0);\n"
        "    return;\n"
        "  }\n"
        "  // Zero unpaired Nyquist axes for real-preserving Hermitian-antisymmetric spectral curl\n"
        "  let k_curl = vec3<f32>(\n"
        "    select(k.x, 0.0, ix == (nx >> 1u)),\n"
        "    select(k.y, 0.0, iy == (ny >> 1u)),\n"
        "    select(k.z, 0.0, iz == (nz >> 1u))\n"
        "  );\n"
        "  let k_curl2 = dot(k_curl, k_curl);\n"
        "  let k_proj = select(k, k_curl, k_curl2 > 1e-12);\n"
        "  let kp2 = dot(k_proj, k_proj);\n"
        "  let jr = j_re[idx].xyz;\n"
        "  let ji = j_im[idx].xyz;\n"
        "  // Exact two-step transverse projection enforcing Coulomb gauge k . A_hat = 0 to 0-ULP\n"
        "  var j_perp_r = jr - k_proj * (dot(k_proj, jr) / kp2);\n"
        "  var j_perp_i = ji - k_proj * (dot(k_proj, ji) / kp2);\n"
        "  j_perp_r = j_perp_r - k_proj * (dot(k_proj, j_perp_r) / kp2);\n"
        "  j_perp_i = j_perp_i - k_proj * (dot(k_proj, j_perp_i) / kp2);\n"
        "  let greens = eshkol_biot_savart_greens(params.mu0, k2);\n"
        "  let ar = greens * j_perp_r;\n"
        "  let ai = greens * j_perp_i;\n"
        "  a_re[idx] = vec4<f32>(ar, dot(k_proj, ar));\n"
        "  a_im[idx] = vec4<f32>(ai, dot(k_proj, ai));\n"
        "  // Spectral Biot-Savart B_hat = i * (k_curl x A_hat) = (-k_curl x Im(A)) + i*(k_curl x Re(A))\n"
        "  let br = -cross(k_curl, ai);\n"
        "  let bi =  cross(k_curl, ar);\n"
        "  b_re[idx] = vec4<f32>(br, dot(k_curl, br));\n"
        "  b_im[idx] = vec4<f32>(bi, dot(k_curl, bi));\n"
        "}\n\n",
        wg1
    );

    /* Module 4: Maxwell Stress Tensor T_ij + Continuous Air/Ferromagnet Traction f_EM = div(T) */
    mp_fmt(out,
        "// === MODULE: dec_maxwell_stress ===\n"
        "struct StressParams {\n"
        "  nx: u32,\n"
        "  ny: u32,\n"
        "  nz: u32,\n"
        "  bc_mode: u32,\n"
        "  inv_mu0: f32,\n"
        "  eps0: f32,\n"
        "  inv_hx: f32,\n"
        "  inv_hy: f32,\n"
        "  inv_hz: f32,\n"
        "  cell_vol: f32,\n"
        "  count: u32,\n"
        "  num_groups: u32,\n"
        "};\n\n"
        "@group(0) @binding(0) var<uniform> sp: StressParams;\n"
        "@group(0) @binding(1) var<storage, read> b_field: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read> e_field: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read> mat_props: array<vec4<f32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> stress_diag: array<vec4<f32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> stress_off: array<vec4<f32>>;\n"
        "@group(0) @binding(6) var<storage, read_write> force_density: array<vec4<f32>>;\n"
        "@group(0) @binding(7) var<storage, read_write> force_partials: array<vec4<f32>>;\n\n"
        "fn mst_face_traction(\n"
        "  axis: u32,\n"
        "  b_l: vec3<f32>, e_l: vec3<f32>, mu_l: f32, eps_l: f32,\n"
        "  b_r: vec3<f32>, e_r: vec3<f32>, mu_r: f32, eps_r: f32\n"
        ") -> vec3<f32> {\n"
        "  let ml = max(mu_l, 1e-12);\n"
        "  let mr = max(mu_r, 1e-12);\n"
        "  let el = max(eps_l, 1e-12);\n"
        "  let er = max(eps_r, 1e-12);\n"
        "  // Exterior (air-side) permeability preserves continuous normal traction across mu_r=5000 jumps\n"
        "  let mu_ext = min(ml, mr);\n"
        "  let eps_ext = min(el, er);\n"
        "  let inv_mu_ext = sp.inv_mu0 / mu_ext;\n"
        "  let mu_ext_phys = mu_ext / sp.inv_mu0;\n"
        "  let h_l = b_l * (sp.inv_mu0 / ml);\n"
        "  let h_r = b_r * (sp.inv_mu0 / mr);\n"
        "  let h_f = 0.5 * (h_l + h_r);\n"
        "  let b_avg = 0.5 * (b_l + b_r);\n"
        "  let e_avg = 0.5 * (e_l + e_r);\n"
        "  let d_avg = 0.5 * (el * e_l + er * e_r);\n"
        "  var bf = mu_ext_phys * h_f;\n"
        "  var ef = e_avg;\n"
        "  if (axis == 0u) {\n"
        "    bf.x = b_avg.x;\n"
        "    ef.x = d_avg.x / eps_ext;\n"
        "  } else if (axis == 1u) {\n"
        "    bf.y = b_avg.y;\n"
        "    ef.y = d_avg.y / eps_ext;\n"
        "  } else {\n"
        "    bf.z = b_avg.z;\n"
        "    ef.z = d_avg.z / eps_ext;\n"
        "  }\n"
        "  let b2 = dot(bf, bf);\n"
        "  let e2 = dot(ef, ef);\n"
        "  let p_mag = eshkol_maxwell_magnetic_pressure(b2, inv_mu_ext);\n"
        "  let p_el = 0.5 * sp.eps0 * eps_ext * e2;\n"
        "  if (axis == 0u) {\n"
        "    return vec3<f32>(\n"
        "      inv_mu_ext * bf.x * bf.x - p_mag + sp.eps0 * eps_ext * ef.x * ef.x - p_el,\n"
        "      inv_mu_ext * bf.y * bf.x + sp.eps0 * eps_ext * ef.y * ef.x,\n"
        "      inv_mu_ext * bf.z * bf.x + sp.eps0 * eps_ext * ef.z * ef.x\n"
        "    );\n"
        "  } else if (axis == 1u) {\n"
        "    return vec3<f32>(\n"
        "      inv_mu_ext * bf.x * bf.y + sp.eps0 * eps_ext * ef.x * ef.y,\n"
        "      inv_mu_ext * bf.y * bf.y - p_mag + sp.eps0 * eps_ext * ef.y * ef.y - p_el,\n"
        "      inv_mu_ext * bf.z * bf.y + sp.eps0 * eps_ext * ef.z * ef.y\n"
        "    );\n"
        "  }\n"
        "  return vec3<f32>(\n"
        "    inv_mu_ext * bf.x * bf.z + sp.eps0 * eps_ext * ef.x * ef.z,\n"
        "    inv_mu_ext * bf.y * bf.z + sp.eps0 * eps_ext * ef.y * ef.z,\n"
        "    inv_mu_ext * bf.z * bf.z - p_mag + sp.eps0 * eps_ext * ef.z * ef.z - p_el\n"
        "  );\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn dec_maxwell_stress_force(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= sp.nx || iy >= sp.ny || iz >= sp.nz) { return; }\n"
        "  let nx = sp.nx; let ny = sp.ny; let nz = sp.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let bc = b_field[idx].xyz;\n"
        "  let ec = e_field[idx].xyz;\n"
        "  let mp = mat_props[idx];\n"
        "  let muc = max(mp.x, 1e-12);\n"
        "  let epsc = max(mp.y, 1e-12);\n"
        "  let inv_mu_c = sp.inv_mu0 / muc;\n"
        "  let eps_c = sp.eps0 * epsc;\n"
        "  let b2 = dot(bc, bc);\n"
        "  let e2 = dot(ec, ec);\n"
        "  let pm = eshkol_maxwell_magnetic_pressure(b2, inv_mu_c);\n"
        "  let pe = 0.5 * eps_c * e2;\n"
        "  stress_diag[idx] = vec4<f32>(\n"
        "    inv_mu_c * bc.x * bc.x - pm + eps_c * ec.x * ec.x - pe,\n"
        "    inv_mu_c * bc.y * bc.y - pm + eps_c * ec.y * ec.y - pe,\n"
        "    inv_mu_c * bc.z * bc.z - pm + eps_c * ec.z * ec.z - pe,\n"
        "    pm\n"
        "  );\n"
        "  stress_off[idx] = vec4<f32>(\n"
        "    inv_mu_c * bc.x * bc.y + eps_c * ec.x * ec.y,\n"
        "    inv_mu_c * bc.x * bc.z + eps_c * ec.x * ec.z,\n"
        "    inv_mu_c * bc.y * bc.z + eps_c * ec.y * ec.z,\n"
        "    pm + pe\n"
        "  );\n"
        "  let per = (sp.bc_mode == 1u);\n"
        "  let xm = select(select(ix - 1u, 0u, ix == 0u), select(ix - 1u, nx - 1u, ix == 0u), per);\n"
        "  let xp = select(select(ix + 1u, nx - 1u, ix + 1u == nx), select(ix + 1u, 0u, ix + 1u == nx), per);\n"
        "  let ym = select(select(iy - 1u, 0u, iy == 0u), select(iy - 1u, ny - 1u, iy == 0u), per);\n"
        "  let yp = select(select(iy + 1u, ny - 1u, iy + 1u == ny), select(iy + 1u, 0u, iy + 1u == ny), per);\n"
        "  let zm = select(select(iz - 1u, 0u, iz == 0u), select(iz - 1u, nz - 1u, iz == 0u), per);\n"
        "  let zp = select(select(iz + 1u, nz - 1u, iz + 1u == nz), select(iz + 1u, 0u, iz + 1u == nz), per);\n"
        "  let ixm = dec_idx(xm, iy, iz, nx, ny); let ixp = dec_idx(xp, iy, iz, nx, ny);\n"
        "  let iym = dec_idx(ix, ym, iz, nx, ny); let iyp = dec_idx(ix, yp, iz, nx, ny);\n"
        "  let izm = dec_idx(ix, iy, zm, nx, ny); let izp = dec_idx(ix, iy, zp, nx, ny);\n"
        "  let tx_p = mst_face_traction(0u, bc, ec, muc, epsc, b_field[ixp].xyz, e_field[ixp].xyz, mat_props[ixp].x, mat_props[ixp].y);\n"
        "  let tx_m = mst_face_traction(0u, b_field[ixm].xyz, e_field[ixm].xyz, mat_props[ixm].x, mat_props[ixm].y, bc, ec, muc, epsc);\n"
        "  let ty_p = mst_face_traction(1u, bc, ec, muc, epsc, b_field[iyp].xyz, e_field[iyp].xyz, mat_props[iyp].x, mat_props[iyp].y);\n"
        "  let ty_m = mst_face_traction(1u, b_field[iym].xyz, e_field[iym].xyz, mat_props[iym].x, mat_props[iym].y, bc, ec, muc, epsc);\n"
        "  let tz_p = mst_face_traction(2u, bc, ec, muc, epsc, b_field[izp].xyz, e_field[izp].xyz, mat_props[izp].x, mat_props[izp].y);\n"
        "  let tz_m = mst_face_traction(2u, b_field[izm].xyz, e_field[izm].xyz, mat_props[izm].x, mat_props[izm].y, bc, ec, muc, epsc);\n"
        "  let f_em = (tx_p - tx_m) * sp.inv_hx + (ty_p - ty_m) * sp.inv_hy + (tz_p - tz_m) * sp.inv_hz;\n"
        "  force_density[idx] = vec4<f32>(f_em, length(f_em));\n"
        "}\n\n"
        "var<workgroup> sh_f_sum: array<vec4<f32>, 64>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn dec_maxwell_force_reduce_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x; let tid = lid.x;\n"
        "  var v = vec4<f32>(0.0);\n"
        "  if (i < sp.count) {\n"
        "    let wmask = mat_props[i].z;\n"
        "    v = vec4<f32>(force_density[i].xyz * (wmask * sp.cell_vol), wmask * sp.cell_vol);\n"
        "  }\n"
        "  sh_f_sum[tid] = v;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_f_sum[tid] = sh_f_sum[tid] + sh_f_sum[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { force_partials[wid.x] = sh_f_sum[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn dec_maxwell_force_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  var acc = vec4<f32>(0.0);\n"
        "  for (var i = tid; i < sp.num_groups; i = i + 64u) {\n"
        "    acc = acc + force_partials[i];\n"
        "  }\n"
        "  sh_f_sum[tid] = acc;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_f_sum[tid] = sh_f_sum[tid] + sh_f_sum[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { force_partials[0] = sh_f_sum[0]; }\n"
        "}\n\n",
        wg3, wg3, wg3, wg1, wg1
    );

    /* Bit-exact IEEE-754 Binary64 sf64 WGSL helper snippet for 10^12:1 AMG-PCG modules */
    const char* sf64_lib =
        "const F64_ZERO: vec2<u32> = vec2<u32>(0x00000000u, 0x00000000u);\n"
        "const F64_ONE: vec2<u32> = vec2<u32>(0x00000000u, 0x3FF00000u);\n"
        "const F64_TWO: vec2<u32> = vec2<u32>(0x00000000u, 0x40000000u);\n"
        "const F64_HALF: vec2<u32> = vec2<u32>(0x00000000u, 0x3FE00000u);\n"
        "const F64_EIGHTH: vec2<u32> = vec2<u32>(0x00000000u, 0x3FC00000u);\n"
        "struct PhiSf64Params {\n"
        "  nx: u32, ny: u32, nz: u32, color: u32,\n"
        "  count: u32, num_groups: u32, slot_a: u32, slot_b: u32,\n"
        "  inv_hx2: vec2<u32>,\n"
        "  inv_hy2: vec2<u32>,\n"
        "  inv_hz2: vec2<u32>,\n"
        "  pad_f64: vec2<u32>,\n"
        "};\n"
        "fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  let lo = a.x + b.x;\n"
        "  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));\n"
        "}\n"
        "fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));\n"
        "}\n"
        "fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }\n"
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
        "fn f64_exp(a: vec2<u32>) -> u32 { return (a.y >> 20u) & 0x7FFu; }\n"
        "fn f64_frac(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0xFFFFFu); }\n"
        "fn f64_neg_bit(a: vec2<u32>) -> bool { return (a.y >> 31u) != 0u; }\n"
        "fn f64_is_nan(a: vec2<u32>) -> bool { return f64_exp(a) == 0x7FFu && !u64_zero(f64_frac(a)); }\n"
        "fn f64_is_zero(a: vec2<u32>) -> bool { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }\n"
        "fn f64_gt_zero(a: vec2<u32>) -> bool { return !f64_neg_bit(a) && !f64_is_zero(a) && !f64_is_nan(a); }\n"
        "fn f64_nan(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
        "  if (f64_is_nan(a)) { return vec2<u32>(a.x, a.y | 0x80000u); }\n"
        "  return vec2<u32>(b.x, b.y | 0x80000u);\n"
        "}\n"
        "fn f64_signed(neg: bool, bits_hi: u32) -> vec2<u32> { return vec2<u32>(0u, bits_hi | select(0u, 0x80000000u, neg)); }\n"
        "fn f64_qnan() -> vec2<u32> { return vec2<u32>(0u, 0x7FF80000u); }\n"
        "fn f64_neg(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y ^ 0x80000000u); }\n"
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
        "    else { return F64_ZERO; }\n"
        "    let sh = i32(u64_clz(fz)) - 1;\n"
        "    if (sh > 0) { fz = u64_shl(fz, u32(sh)); ez = ez - sh; }\n"
        "  }\n"
        "  return f64_round_pack(nz, ez - 1, fz);\n"
        "}\n"
        "fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return f64_add(a, f64_neg(b)); }\n"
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
        "fn f64_harmonic_sigma(sa: vec2<u32>, sb: vec2<u32>) -> vec2<u32> {\n"
        "  if (!f64_gt_zero(sa) || !f64_gt_zero(sb)) { return F64_ZERO; }\n"
        "  // Overflow- & underflow-free max-scaled harmonic mean: s_min / (0.5 + 0.5 * (s_min / s_max))\n"
        "  let a_lt_b = u64_lt(sa, sb);\n"
        "  let s_min = select(sb, sa, a_lt_b);\n"
        "  let s_max = select(sa, sb, a_lt_b);\n"
        "  let ratio = f64_div(s_min, s_max);\n"
        "  let denom = f64_add(F64_HALF, f64_mul(F64_HALF, ratio));\n"
        "  return f64_div(s_min, denom);\n"
        "}\n\n";

    /* Module 5: 53-bit sf64 Harmonic Face Conductance + SpMV + Residual + Red-Black GS */
    mp_cat(out, "// === MODULE: dec_phi_sf64_stencil ===\n");
    mp_cat(out, sf64_lib);
    mp_fmt(out,
        "@group(0) @binding(0) var<uniform> pp: PhiSf64Params;\n"
        "@group(0) @binding(1) var<storage, read_write> gx: array<vec2<u32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> gy: array<vec2<u32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> gz: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read> src_a: array<vec2<u32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> dst_b: array<vec2<u32>>;\n"
        "@group(0) @binding(6) var<storage, read> src_c: array<vec2<u32>>;\n"
        "@group(0) @binding(7) var<storage, read> bc_flag: array<u32>;\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_build_faces(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= pp.nx || iy >= pp.ny || iz >= pp.nz) { return; }\n"
        "  let nx = pp.nx; let ny = pp.ny; let nz = pp.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let sc = src_a[idx];\n"
        "  if (ix + 1u < nx) {\n"
        "    gx[idx] = f64_mul(f64_harmonic_sigma(sc, src_a[dec_idx(ix + 1u, iy, iz, nx, ny)]), pp.inv_hx2);\n"
        "  } else { gx[idx] = F64_ZERO; }\n"
        "  if (iy + 1u < ny) {\n"
        "    gy[idx] = f64_mul(f64_harmonic_sigma(sc, src_a[dec_idx(ix, iy + 1u, iz, nx, ny)]), pp.inv_hy2);\n"
        "  } else { gy[idx] = F64_ZERO; }\n"
        "  if (iz + 1u < nz) {\n"
        "    gz[idx] = f64_mul(f64_harmonic_sigma(sc, src_a[dec_idx(ix, iy, iz + 1u, nx, ny)]), pp.inv_hz2);\n"
        "  } else { gz[idx] = F64_ZERO; }\n"
        "}\n\n"
        "fn phi_sf64_apply_stencil(ix: u32, iy: u32, iz: u32, use_c: bool) -> vec2<u32> {\n"
        "  let nx = pp.nx; let ny = pp.ny; let nz = pp.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  let xc = select(src_a[idx], src_c[idx], use_c);\n"
        "  var acc = F64_ZERO;\n"
        "  if (ix > 0u) {\n"
        "    let nb = dec_idx(ix - 1u, iy, iz, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gx[nb], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  if (ix + 1u < nx) {\n"
        "    let nb = dec_idx(ix + 1u, iy, iz, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gx[idx], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  if (iy > 0u) {\n"
        "    let nb = dec_idx(ix, iy - 1u, iz, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gy[nb], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  if (iy + 1u < ny) {\n"
        "    let nb = dec_idx(ix, iy + 1u, iz, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gy[idx], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  if (iz > 0u) {\n"
        "    let nb = dec_idx(ix, iy, iz - 1u, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gz[nb], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  if (iz + 1u < nz) {\n"
        "    let nb = dec_idx(ix, iy, iz + 1u, nx, ny);\n"
        "    let xnb = select(src_a[nb], src_c[nb], use_c);\n"
        "    acc = f64_add(acc, f64_mul(gz[idx], f64_sub(xc, xnb)));\n"
        "  }\n"
        "  return acc;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_spmv(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= pp.nx || iy >= pp.ny || iz >= pp.nz) { return; }\n"
        "  let idx = dec_idx(ix, iy, iz, pp.nx, pp.ny);\n"
        "  if (bc_flag[idx] != 0u) { dst_b[idx] = F64_ZERO; return; }\n"
        "  dst_b[idx] = phi_sf64_apply_stencil(ix, iy, iz, false);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_residual(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= pp.nx || iy >= pp.ny || iz >= pp.nz) { return; }\n"
        "  let idx = dec_idx(ix, iy, iz, pp.nx, pp.ny);\n"
        "  if (bc_flag[idx] != 0u) { dst_b[idx] = F64_ZERO; return; }\n"
        "  let ax = phi_sf64_apply_stencil(ix, iy, iz, true);\n"
        "  dst_b[idx] = f64_sub(src_a[idx], ax);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_rbgs(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let ix = gid.x; let iy = gid.y; let iz = gid.z;\n"
        "  if (ix >= pp.nx || iy >= pp.ny || iz >= pp.nz) { return; }\n"
        "  if (((ix + iy + iz) & 1u) != pp.color) { return; }\n"
        "  let nx = pp.nx; let ny = pp.ny; let nz = pp.nz;\n"
        "  let idx = dec_idx(ix, iy, iz, nx, ny);\n"
        "  if (bc_flag[idx] != 0u) { return; }\n"
        "  var diag = F64_ZERO;\n"
        "  var nb_sum = F64_ZERO;\n"
        "  if (ix > 0u) {\n"
        "    let nb = dec_idx(ix - 1u, iy, iz, nx, ny);\n"
        "    let g = gx[nb]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (ix + 1u < nx) {\n"
        "    let nb = dec_idx(ix + 1u, iy, iz, nx, ny);\n"
        "    let g = gx[idx]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (iy > 0u) {\n"
        "    let nb = dec_idx(ix, iy - 1u, iz, nx, ny);\n"
        "    let g = gy[nb]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (iy + 1u < ny) {\n"
        "    let nb = dec_idx(ix, iy + 1u, iz, nx, ny);\n"
        "    let g = gy[idx]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (iz > 0u) {\n"
        "    let nb = dec_idx(ix, iy, iz - 1u, nx, ny);\n"
        "    let g = gz[nb]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (iz + 1u < nz) {\n"
        "    let nb = dec_idx(ix, iy, iz + 1u, nx, ny);\n"
        "    let g = gz[idx]; diag = f64_add(diag, g); nb_sum = f64_add(nb_sum, f64_mul(g, dst_b[nb]));\n"
        "  }\n"
        "  if (f64_gt_zero(diag)) {\n"
        "    dst_b[idx] = f64_div(f64_add(src_a[idx], nb_sum), diag);\n"
        "  }\n"
        "}\n\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    /* Module 6: 53-bit sf64 3-Resistor Series-Parallel Operator Coarsening */
    mp_cat(out, "// === MODULE: dec_phi_sf64_mg ===\n");
    mp_cat(out, sf64_lib);
    mp_fmt(out,
        "@group(0) @binding(0) var<uniform> pp: PhiSf64Params;\n"
        "@group(0) @binding(1) var<storage, read> fgx: array<vec2<u32>>;\n"
        "@group(0) @binding(2) var<storage, read> fgy: array<vec2<u32>>;\n"
        "@group(0) @binding(3) var<storage, read> fgz: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> cgx: array<vec2<u32>>;\n"
        "@group(0) @binding(5) var<storage, read_write> cgy: array<vec2<u32>>;\n"
        "@group(0) @binding(6) var<storage, read_write> cgz: array<vec2<u32>>;\n\n"
        "fn f64_series3_conductance(a_l: vec2<u32>, a_m: vec2<u32>, a_r: vec2<u32>) -> vec2<u32> {\n"
        "  if (!f64_gt_zero(a_l) || !f64_gt_zero(a_m) || !f64_gt_zero(a_r)) { return F64_ZERO; }\n"
        "  let r_tot = f64_add(f64_add(f64_div(F64_HALF, a_l), f64_div(F64_ONE, a_m)), f64_div(F64_HALF, a_r));\n"
        "  return f64_div(F64_ONE, r_tot);\n"
        "}\n\n"
        "fn f64_inv_vol(sx: u32, sy: u32, sz: u32) -> vec2<u32> {\n"
        "  let total = sx + sy + sz;\n"
        "  if (total == 3u) { return F64_EIGHTH; }\n"
        "  if (total == 2u) { return vec2<u32>(0x00000000u, 0x3FD00000u); }\n"
        "  if (total == 1u) { return F64_HALF; }\n"
        "  return F64_ONE;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_coarsen_faces(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let cx = gid.x; let cy = gid.y; let cz = gid.z;\n"
        "  if (cx >= pp.nx || cy >= pp.ny || cz >= pp.nz) { return; }\n"
        "  let cnx = pp.nx; let cny = pp.ny; let cnz = pp.nz;\n"
        "  let mask = select(7u, pp.slot_a, pp.slot_a != 0u);\n"
        "  let sx = mask & 1u; let sy = (mask >> 1u) & 1u; let sz = (mask >> 2u) & 1u;\n"
        "  let rx = 1u << sx; let ry = 1u << sy; let rz = 1u << sz;\n"
        "  let fnx = cnx << sx; let fny = cny << sy;\n"
        "  let inv_vol = f64_inv_vol(sx, sy, sz);\n"
        "  let cidx = dec_idx(cx, cy, cz, cnx, cny);\n"
        "  if (cx + 1u < cnx) {\n"
        "    var acc = F64_ZERO;\n"
        "    for (var dz: u32 = 0u; dz < rz; dz = dz + 1u) {\n"
        "      for (var dy: u32 = 0u; dy < ry; dy = dy + 1u) {\n"
        "        let fy = (cy << sy) + dy; let fz = (cz << sz) + dz;\n"
        "        let fx0 = cx << sx;\n"
        "        if (sx != 0u) {\n"
        "          let al = fgx[dec_idx(fx0, fy, fz, fnx, fny)];\n"
        "          let am = fgx[dec_idx(fx0 + 1u, fy, fz, fnx, fny)];\n"
        "          let ar = fgx[dec_idx(fx0 + 2u, fy, fz, fnx, fny)];\n"
        "          acc = f64_add(acc, f64_series3_conductance(al, am, ar));\n"
        "        } else {\n"
        "          acc = f64_add(acc, fgx[dec_idx(fx0, fy, fz, fnx, fny)]);\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    cgx[cidx] = f64_mul(inv_vol, acc);\n"
        "  } else { cgx[cidx] = F64_ZERO; }\n"
        "  if (cy + 1u < cny) {\n"
        "    var acc = F64_ZERO;\n"
        "    for (var dz: u32 = 0u; dz < rz; dz = dz + 1u) {\n"
        "      for (var dx: u32 = 0u; dx < rx; dx = dx + 1u) {\n"
        "        let fx = (cx << sx) + dx; let fz = (cz << sz) + dz;\n"
        "        let fy0 = cy << sy;\n"
        "        if (sy != 0u) {\n"
        "          let al = fgy[dec_idx(fx, fy0, fz, fnx, fny)];\n"
        "          let am = fgy[dec_idx(fx, fy0 + 1u, fz, fnx, fny)];\n"
        "          let ar = fgy[dec_idx(fx, fy0 + 2u, fz, fnx, fny)];\n"
        "          acc = f64_add(acc, f64_series3_conductance(al, am, ar));\n"
        "        } else {\n"
        "          acc = f64_add(acc, fgy[dec_idx(fx, fy0, fz, fnx, fny)]);\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    cgy[cidx] = f64_mul(inv_vol, acc);\n"
        "  } else { cgy[cidx] = F64_ZERO; }\n"
        "  if (cz + 1u < cnz) {\n"
        "    var acc = F64_ZERO;\n"
        "    for (var dy: u32 = 0u; dy < ry; dy = dy + 1u) {\n"
        "      for (var dx: u32 = 0u; dx < rx; dx = dx + 1u) {\n"
        "        let fx = (cx << sx) + dx; let fy = (cy << sy) + dy;\n"
        "        let fz0 = cz << sz;\n"
        "        if (sz != 0u) {\n"
        "          let al = fgz[dec_idx(fx, fy, fz0, fnx, fny)];\n"
        "          let am = fgz[dec_idx(fx, fy, fz0 + 1u, fnx, fny)];\n"
        "          let ar = fgz[dec_idx(fx, fy, fz0 + 2u, fnx, fny)];\n"
        "          acc = f64_add(acc, f64_series3_conductance(al, am, ar));\n"
        "        } else {\n"
        "          acc = f64_add(acc, fgz[dec_idx(fx, fy, fz0, fnx, fny)]);\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    cgz[cidx] = f64_mul(inv_vol, acc);\n"
        "  } else { cgz[cidx] = F64_ZERO; }\n"
        "}\n\n",
        wg3, wg3, wg3
    );

    /* Module 7: 53-bit sf64 Grid Transfer (BC Restrict + Adjoint Residual Restrict + Prolong) */
    mp_cat(out, "// === MODULE: dec_phi_sf64_transfer ===\n");
    mp_cat(out, sf64_lib);
    mp_fmt(out,
        "@group(0) @binding(0) var<uniform> pp: PhiSf64Params;\n"
        "@group(0) @binding(1) var<storage, read> fine_bc: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> coarse_bc: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read_write> fine_vec: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read_write> coarse_vec: array<vec2<u32>>;\n\n"
        "fn f64_inv_vol_tr(sx: u32, sy: u32, sz: u32) -> vec2<u32> {\n"
        "  let total = sx + sy + sz;\n"
        "  if (total == 3u) { return F64_EIGHTH; }\n"
        "  if (total == 2u) { return vec2<u32>(0x00000000u, 0x3FD00000u); }\n"
        "  if (total == 1u) { return F64_HALF; }\n"
        "  return F64_ONE;\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_restrict_bc(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let cx = gid.x; let cy = gid.y; let cz = gid.z;\n"
        "  if (cx >= pp.nx || cy >= pp.ny || cz >= pp.nz) { return; }\n"
        "  let mask = select(7u, pp.slot_a, pp.slot_a != 0u);\n"
        "  let sx = mask & 1u; let sy = (mask >> 1u) & 1u; let sz = (mask >> 2u) & 1u;\n"
        "  let rx = 1u << sx; let ry = 1u << sy; let rz = 1u << sz;\n"
        "  let fnx = pp.nx << sx; let fny = pp.ny << sy;\n"
        "  var flag: u32 = 0u;\n"
        "  for (var dz: u32 = 0u; dz < rz; dz = dz + 1u) {\n"
        "    for (var dy: u32 = 0u; dy < ry; dy = dy + 1u) {\n"
        "      for (var dx: u32 = 0u; dx < rx; dx = dx + 1u) {\n"
        "        flag = flag | fine_bc[dec_idx((cx << sx) + dx, (cy << sy) + dy, (cz << sz) + dz, fnx, fny)];\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  coarse_bc[dec_idx(cx, cy, cz, pp.nx, pp.ny)] = select(0u, 1u, flag != 0u);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_restrict_res(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let cx = gid.x; let cy = gid.y; let cz = gid.z;\n"
        "  if (cx >= pp.nx || cy >= pp.ny || cz >= pp.nz) { return; }\n"
        "  let cidx = dec_idx(cx, cy, cz, pp.nx, pp.ny);\n"
        "  if (coarse_bc[cidx] != 0u) { coarse_vec[cidx] = F64_ZERO; return; }\n"
        "  let mask = select(7u, pp.slot_a, pp.slot_a != 0u);\n"
        "  let sx = mask & 1u; let sy = (mask >> 1u) & 1u; let sz = (mask >> 2u) & 1u;\n"
        "  let rx = 1u << sx; let ry = 1u << sy; let rz = 1u << sz;\n"
        "  let fnx = pp.nx << sx; let fny = pp.ny << sy;\n"
        "  var acc = F64_ZERO;\n"
        "  for (var dz: u32 = 0u; dz < rz; dz = dz + 1u) {\n"
        "    for (var dy: u32 = 0u; dy < ry; dy = dy + 1u) {\n"
        "      for (var dx: u32 = 0u; dx < rx; dx = dx + 1u) {\n"
        "        acc = f64_add(acc, fine_vec[dec_idx((cx << sx) + dx, (cy << sy) + dy, (cz << sz) + dz, fnx, fny)]);\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  coarse_vec[cidx] = f64_mul(f64_inv_vol_tr(sx, sy, sz), acc);\n"
        "}\n\n"
        "@compute @workgroup_size(%u, %u, %u)\n"
        "fn phi_sf64_prolong_add(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let fx = gid.x; let fy = gid.y; let fz = gid.z;\n"
        "  if (fx >= pp.nx || fy >= pp.ny || fz >= pp.nz) { return; }\n"
        "  let fidx = dec_idx(fx, fy, fz, pp.nx, pp.ny);\n"
        "  if (fine_bc[fidx] != 0u) { return; }\n"
        "  let mask = select(7u, pp.slot_b, pp.slot_b != 0u);\n"
        "  let sx = mask & 1u; let sy = (mask >> 1u) & 1u; let sz = (mask >> 2u) & 1u;\n"
        "  let cidx = dec_idx(fx >> sx, fy >> sy, fz >> sz, pp.nx >> sx, pp.ny >> sy);\n"
        "  fine_vec[fidx] = f64_add(fine_vec[fidx], coarse_vec[cidx]);\n"
        "}\n\n",
        wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3, wg3
    );

    /* Module 8: 53-bit sf64 PCG Vector Algebra + 64-Wide Tree Dot Products (ZERO wg_size(1)) */
    mp_cat(out, "// === MODULE: dec_phi_sf64_pcg ===\n");
    mp_cat(out, sf64_lib);
    mp_fmt(out,
        "@group(0) @binding(0) var<uniform> pp: PhiSf64Params;\n"
        "@group(0) @binding(1) var<storage, read_write> vec_x: array<vec2<u32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> vec_r: array<vec2<u32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> vec_p: array<vec2<u32>>;\n"
        "@group(0) @binding(4) var<storage, read> vec_z: array<vec2<u32>>;\n"
        "@group(0) @binding(5) var<storage, read> vec_ap: array<vec2<u32>>;\n"
        "@group(0) @binding(6) var<storage, read_write> partials: array<vec2<u32>>;\n"
        "@group(0) @binding(7) var<storage, read_write> scalars: array<vec2<u32>>;\n\n"
        "var<workgroup> sh_dot64: array<vec2<u32>, 64>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_zero_x(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x < pp.count) { vec_x[gid.x] = F64_ZERO; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_copy_z_to_p(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  if (gid.x < pp.count) { vec_p[gid.x] = vec_z[gid.x]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_dot_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x; let tid = lid.x;\n"
        "  var prod = F64_ZERO;\n"
        "  if (i < pp.count) {\n"
        "    if (pp.slot_a == 0u) { prod = f64_mul(vec_r[i], vec_z[i]); }\n"
        "    else if (pp.slot_a == 1u) { prod = f64_mul(vec_p[i], vec_ap[i]); }\n"
        "    else { let ri = vec_r[i]; prod = f64_mul(ri, ri); }\n"
        "  }\n"
        "  sh_dot64[tid] = prod;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_dot64[tid] = f64_add(sh_dot64[tid], sh_dot64[tid + s]); }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { partials[wid.x] = sh_dot64[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_dot_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  var acc = F64_ZERO;\n"
        "  for (var i = tid; i < pp.num_groups; i = i + 64u) {\n"
        "    acc = f64_add(acc, partials[i]);\n"
        "  }\n"
        "  sh_dot64[tid] = acc;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_dot64[tid] = f64_add(sh_dot64[tid], sh_dot64[tid + s]); }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { scalars[pp.slot_b] = sh_dot64[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_axpy_xr(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= pp.count) { return; }\n"
        "  let rz = scalars[pp.slot_a];\n"
        "  let pap = scalars[1];\n"
        "  if (!f64_gt_zero(pap)) { return; }\n"
        "  let alpha = f64_div(rz, pap);\n"
        "  vec_x[i] = f64_add(vec_x[i], f64_mul(alpha, vec_p[i]));\n"
        "  vec_r[i] = f64_sub(vec_r[i], f64_mul(alpha, vec_ap[i]));\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn phi_sf64_update_p(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= pp.count) { return; }\n"
        "  let rz_old = scalars[pp.slot_a];\n"
        "  let rz_new = scalars[pp.slot_b];\n"
        "  var beta = F64_ZERO;\n"
        "  if (f64_gt_zero(rz_old)) { beta = f64_div(rz_new, rz_old); }\n"
        "  vec_p[i] = f64_add(vec_z[i], f64_mul(beta, vec_p[i]));\n"
        "}\n",
        wg1, wg1, wg1, wg1, wg1, wg1
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 4. 9-Limb 288-Bit Exact Ledger Workgroup Tree-Reduction WGSL Emitter
 *    (2^-149 quantum, 64-wide 2-level SRAM tree reduction, >100k writers zero
 *     u32 wrap, read-only peek + epoch-fenced commit_clear, ZERO wg_size(1))
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_exact_ledger_tree_wgsl(
    const EshkolExactLedgerSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || spec->word_count != 9u || spec->quantum_exponent != -149 ||
        spec->workgroup_size_1d != 64u || !spec->drift_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }

    mp_cat(out,
        "// Auto-emitted by eshkol_multiphysics_emitter.c from exact_ledger_tree.esk\n"
        "// 9-limb (288-bit signed, 2^-149 quantum) Exact Conservation Ledger\n"
        "// Two-level 64-wide workgroup tree-reduction (ZERO 16-bit chunk scatter,\n"
        "// ZERO u32 wrap for >100,000 simultaneous writers) + statically read-only\n"
        "// non-destructive peek + epoch-fenced commit_clear.\n\n"
        "const EL_WORDS: u32 = 9u;\n"
        "const EL_QUANTUM: i32 = -149;\n"
        "const EL_ERR_OVERFLOW: u32 = 1u;\n"
        "const EL_ERR_INVALID_FLOAT: u32 = 4u;\n"
        "const EL_COMMIT_OK: u32 = 1u;\n"
        "const EL_COMMIT_EPOCH_MISMATCH: u32 = 2u;\n\n"
        "fn eshkol_ledger_conservation_drift(total_after: f32, total_before: f32) -> f32 {\n"
        "  return "
    );
    EshkolWgslStatus st = eshkol_wgsl_emit_expr(spec->drift_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    mp_cat(out, ";\n}\n\n");

    mp_cat(out,
        "struct LedgerParams {\n"
        "  count: u32,\n"
        "  num_groups: u32,\n"
        "  expected_epoch: u32,\n"
        "  mode: u32,\n"
        "  pad0: u32,\n"
        "  pad1: u32,\n"
        "  pad2: u32,\n"
        "  pad3: u32,\n"
        "};\n\n"
        "struct El9 {\n"
        "  w: array<u32, 9>,\n"
        "  err: u32,\n"
        "};\n\n"
        "fn el9_zero() -> El9 {\n"
        "  var r: El9;\n"
        "  for (var i: u32 = 0u; i < 9u; i = i + 1u) { r.w[i] = 0u; }\n"
        "  r.err = 0u;\n"
        "  return r;\n"
        "}\n\n"
        "fn el9_is_neg(a: array<u32, 9>) -> bool {\n"
        "  return (a[8] & 0x80000000u) != 0u;\n"
        "}\n\n"
        "fn el9_negate(a: array<u32, 9>) -> array<u32, 9> {\n"
        "  var res: array<u32, 9>;\n"
        "  var carry: u32 = 1u;\n"
        "  for (var i: u32 = 0u; i < 9u; i = i + 1u) {\n"
        "    let inv = ~a[i];\n"
        "    let s = inv + carry;\n"
        "    carry = select(0u, 1u, s < inv);\n"
        "    res[i] = s;\n"
        "  }\n"
        "  return res;\n"
        "}\n\n"
        "fn el9_add(a: array<u32, 9>, b: array<u32, 9>) -> El9 {\n"
        "  var res: El9;\n"
        "  var carry: u32 = 0u;\n"
        "  for (var i: u32 = 0u; i < 9u; i = i + 1u) {\n"
        "    let s1 = a[i] + b[i];\n"
        "    let c1 = select(0u, 1u, s1 < a[i]);\n"
        "    let s2 = s1 + carry;\n"
        "    let c2 = select(0u, 1u, s2 < s1);\n"
        "    res.w[i] = s2;\n"
        "    carry = c1 | c2;\n"
        "  }\n"
        "  let na = el9_is_neg(a);\n"
        "  let nb = el9_is_neg(b);\n"
        "  let nr = el9_is_neg(res.w);\n"
        "  res.err = select(0u, EL_ERR_OVERFLOW, na == nb && nr != na);\n"
        "  return res;\n"
        "}\n\n"
        "fn el9_from_f32_bits(bits: u32) -> El9 {\n"
        "  var res = el9_zero();\n"
        "  let encoded = (bits >> 23u) & 255u;\n"
        "  if (encoded == 255u) {\n"
        "    res.err = EL_ERR_INVALID_FLOAT;\n"
        "    return res;\n"
        "  }\n"
        "  var coeff = bits & 0x007fffffu;\n"
        "  var exp_i: i32 = -149;\n"
        "  if (encoded != 0u) {\n"
        "    coeff = coeff | 0x00800000u;\n"
        "    exp_i = i32(encoded) - 150;\n"
        "  }\n"
        "  if (coeff == 0u) { return res; }\n"
        "  let shift = u32(exp_i - EL_QUANTUM);\n"
        "  let word = shift / 32u;\n"
        "  let offset = shift % 32u;\n"
        "  let low = coeff << offset;\n"
        "  var high: u32 = 0u;\n"
        "  if (offset != 0u) {\n"
        "    high = coeff >> (32u - offset);\n"
        "  }\n"
        "  if (word >= 9u || (high != 0u && word + 1u >= 9u)) {\n"
        "    res.err = EL_ERR_OVERFLOW;\n"
        "    return res;\n"
        "  }\n"
        "  for (var i: u32 = 0u; i < 9u; i = i + 1u) {\n"
        "    var v: u32 = 0u;\n"
        "    if (i == word) { v = v | low; }\n"
        "    if (high != 0u && i == word + 1u) { v = v | high; }\n"
        "    res.w[i] = v;\n"
        "  }\n"
        "  if (el9_is_neg(res.w)) {\n"
        "    res.err = EL_ERR_OVERFLOW;\n"
        "    return res;\n"
        "  }\n"
        "  if ((bits & 0x80000000u) != 0u) {\n"
        "    res.w = el9_negate(res.w);\n"
        "  }\n"
        "  return res;\n"
        "}\n\n"
        "fn el9_project_f32_bits(a_in: array<u32, 9>) -> u32 {\n"
        "  let neg = el9_is_neg(a_in);\n"
        "  var mag = a_in;\n"
        "  if (neg) { mag = el9_negate(a_in); }\n"
        "  var top_word: i32 = -1;\n"
        "  for (var i: i32 = 8; i >= 0; i = i - 1) {\n"
        "    if (mag[u32(i)] != 0u) { top_word = i; break; }\n"
        "  }\n"
        "  if (top_word < 0) { return 0u; }\n"
        "  let tw = u32(top_word);\n"
        "  let lead = 31u - countLeadingZeros(mag[tw]);\n"
        "  let top_bit = tw * 32u + lead;\n"
        "  let sign_mask = select(0u, 0x80000000u, neg);\n"
        "  if (top_bit <= 22u) {\n"
        "    return sign_mask | (mag[0] & 0x007fffffu);\n"
        "  }\n"
        "  let shift = top_bit - 23u;\n"
        "  let sw = shift / 32u;\n"
        "  let sb = shift % 32u;\n"
        "  var sig: u32 = mag[sw] >> sb;\n"
        "  if (sb != 0u && sw + 1u < 9u) {\n"
        "    sig = sig | (mag[sw + 1u] << (32u - sb));\n"
        "  }\n"
        "  sig = sig & 0x00ffffffu;\n"
        "  // Round to nearest, ties to even\n"
        "  if (shift > 0u) {\n"
        "    let hb = shift - 1u;\n"
        "    let hw = hb / 32u;\n"
        "    let hbit = hb % 32u;\n"
        "    let half_set = ((mag[hw] >> hbit) & 1u) != 0u;\n"
        "    var sticky: bool = false;\n"
        "    for (var j: u32 = 0u; j < hw; j = j + 1u) {\n"
        "      if (mag[j] != 0u) { sticky = true; }\n"
        "    }\n"
        "    if (hbit != 0u) {\n"
        "      let lmask = (1u << hbit) - 1u;\n"
        "      if ((mag[hw] & lmask) != 0u) { sticky = true; }\n"
        "    }\n"
        "    if (half_set && (sticky || ((sig & 1u) != 0u))) {\n"
        "      sig = sig + 1u;\n"
        "    }\n"
        "  }\n"
        "  var order = i32(top_bit) + EL_QUANTUM;\n"
        "  if (sig == 0x01000000u) {\n"
        "    sig = sig >> 1u;\n"
        "    order = order + 1;\n"
        "  }\n"
        "  if (order > 127) { return sign_mask | 0x7f800000u; }\n"
        "  let exp_enc = u32(order + 127) << 23u;\n"
        "  return sign_mask | exp_enc | (sig & 0x007fffffu);\n"
        "}\n\n"
    );

    /* Module 1: Pass 1 — Convert N f32 bit patterns -> 9-limb 64-wide SRAM tree reduction */
    mp_cat(out,
        "// === MODULE: ledger_reduce_f32 ===\n"
        "@group(0) @binding(0) var<uniform> params: LedgerParams;\n"
        "@group(0) @binding(1) var<storage, read> input_f32_bits: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> partials_out: array<u32>;\n\n"
        "var<workgroup> wg_limbs: array<array<u32, 9>, 64>;\n"
        "var<workgroup> wg_err: array<u32, 64>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn exact_ledger_reduce_f32_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x;\n"
        "  let l = lid.x;\n"
        "  var cur = el9_zero();\n"
        "  if (i < params.count) {\n"
        "    cur = el9_from_f32_bits(input_f32_bits[i]);\n"
        "  }\n"
        "  wg_limbs[l] = cur.w;\n"
        "  wg_err[l] = cur.err;\n"
        "  workgroupBarrier();\n"
        "  var stride: u32 = 32u;\n"
        "  loop {\n"
        "    if (stride == 0u) { break; }\n"
        "    if (l < stride) {\n"
        "      let added = el9_add(wg_limbs[l], wg_limbs[l + stride]);\n"
        "      wg_limbs[l] = added.w;\n"
        "      wg_err[l] = wg_err[l] | wg_err[l + stride] | added.err;\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    stride = stride >> 1u;\n"
        "  }\n"
        "  if (l == 0u) {\n"
        "    let base = wgid.x * 10u;\n"
        "    let res = wg_limbs[0];\n"
        "    for (var k: u32 = 0u; k < 9u; k = k + 1u) {\n"
        "      partials_out[base + k] = res[k];\n"
        "    }\n"
        "    partials_out[base + 9u] = wg_err[0];\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 2: Pass 2+ — Generic 64-wide 9-limb tree reduction (arbitrary writer count >100k!) */
    mp_cat(out,
        "// === MODULE: ledger_reduce_limbs ===\n"
        "@group(0) @binding(0) var<uniform> params: LedgerParams;\n"
        "@group(0) @binding(1) var<storage, read> partials_in: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> partials_out: array<u32>;\n\n"
        "var<workgroup> wg_limbs: array<array<u32, 9>, 64>;\n"
        "var<workgroup> wg_err: array<u32, 64>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn exact_ledger_reduce_limbs_pass(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wgid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x;\n"
        "  let l = lid.x;\n"
        "  var cur = el9_zero();\n"
        "  if (i < params.count) {\n"
        "    let base = i * 10u;\n"
        "    for (var k: u32 = 0u; k < 9u; k = k + 1u) {\n"
        "      cur.w[k] = partials_in[base + k];\n"
        "    }\n"
        "    cur.err = partials_in[base + 9u];\n"
        "  }\n"
        "  wg_limbs[l] = cur.w;\n"
        "  wg_err[l] = cur.err;\n"
        "  workgroupBarrier();\n"
        "  var stride: u32 = 32u;\n"
        "  loop {\n"
        "    if (stride == 0u) { break; }\n"
        "    if (l < stride) {\n"
        "      let added = el9_add(wg_limbs[l], wg_limbs[l + stride]);\n"
        "      wg_limbs[l] = added.w;\n"
        "      wg_err[l] = wg_err[l] | wg_err[l + stride] | added.err;\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    stride = stride >> 1u;\n"
        "  }\n"
        "  if (l == 0u) {\n"
        "    let base = wgid.x * 10u;\n"
        "    let res = wg_limbs[0];\n"
        "    for (var k: u32 = 0u; k < 9u; k = k + 1u) {\n"
        "      partials_out[base + k] = res[k];\n"
        "    }\n"
        "    partials_out[base + 9u] = wg_err[0];\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 3: Statically Read-Only Non-Destructive Peek (cannot mutate ledger_state!) */
    mp_cat(out,
        "// === MODULE: ledger_peek ===\n"
        "@group(0) @binding(0) var<uniform> params: LedgerParams;\n"
        "@group(0) @binding(1) var<storage, read> ledger_state: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> peek_out: array<u32>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn exact_ledger_peek(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  if (lid.x < 16u) {\n"
        "    peek_out[lid.x] = ledger_state[lid.x];\n"
        "  }\n"
        "}\n\n"
    );

    /* Module 4: Epoch-Fenced Accumulate & Commit-Clear */
    mp_cat(out,
        "// === MODULE: ledger_commit ===\n"
        "@group(0) @binding(0) var<uniform> params: LedgerParams;\n"
        "@group(0) @binding(1) var<storage, read> batch_total: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> ledger_state: array<u32>;\n"
        "@group(0) @binding(3) var<storage, read_write> drained_out: array<u32>;\n\n"
        "var<workgroup> acc_a: array<u32, 9>;\n"
        "var<workgroup> acc_b: array<u32, 9>;\n"
        "var<workgroup> acc_sum: array<u32, 9>;\n"
        "var<workgroup> acc_gen: array<u32, 9>;\n"
        "var<workgroup> acc_prop: array<u32, 9>;\n"
        "var<workgroup> acc_out: array<u32, 9>;\n\n"
        "@compute @workgroup_size(64)\n"
        "fn exact_ledger_accumulate(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let lane = lid.x;\n"
        "  // Cooperative 9-limb carry-lookahead (Kogge-Stone) parallel addition across lanes 0..8\n"
        "  if (lane < 9u) {\n"
        "    let a = ledger_state[lane];\n"
        "    let b = batch_total[lane];\n"
        "    let s = a + b;\n"
        "    acc_a[lane] = a;\n"
        "    acc_b[lane] = b;\n"
        "    acc_sum[lane] = s;\n"
        "    acc_gen[lane] = select(0u, 1u, s < a);\n"
        "    acc_prop[lane] = select(0u, 1u, s == 0xffffffffu);\n"
        "  }\n"
        "  workgroupBarrier();\n"
        "  for (var offset: u32 = 1u; offset < 9u; offset = offset << 1u) {\n"
        "    var g_new: u32 = 0u;\n"
        "    var p_new: u32 = 0u;\n"
        "    if (lane < 9u) {\n"
        "      let g_hi = acc_gen[lane];\n"
        "      let p_hi = acc_prop[lane];\n"
        "      if (lane >= offset) {\n"
        "        let g_lo = acc_gen[lane - offset];\n"
        "        let p_lo = acc_prop[lane - offset];\n"
        "        g_new = g_hi | (p_hi & g_lo);\n"
        "        p_new = p_hi & p_lo;\n"
        "      } else {\n"
        "        g_new = g_hi;\n"
        "        p_new = p_hi;\n"
        "      }\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "    if (lane < 9u) {\n"
        "      acc_gen[lane] = g_new;\n"
        "      acc_prop[lane] = p_new;\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (lane < 9u) {\n"
        "    let carry_in = select(0u, acc_gen[lane - 1u], lane > 0u);\n"
        "    let final_w = acc_sum[lane] + carry_in;\n"
        "    acc_out[lane] = final_w;\n"
        "    ledger_state[lane] = final_w;\n"
        "  }\n"
        "  workgroupBarrier();\n"
        "  // Parallel metadata update across lanes 9..13\n"
        "  if (lane == 9u) {\n"
        "    ledger_state[9] = ledger_state[9] + 1u;\n"
        "  } else if (lane == 10u) {\n"
        "    ledger_state[10] = ledger_state[10] + params.count;\n"
        "  } else if (lane == 11u) {\n"
        "    let na = (acc_a[8] & 0x80000000u) != 0u;\n"
        "    let nb = (acc_b[8] & 0x80000000u) != 0u;\n"
        "    let nr = (acc_out[8] & 0x80000000u) != 0u;\n"
        "    let ovf = select(0u, EL_ERR_OVERFLOW, na == nb && nr != na);\n"
        "    ledger_state[11] = ledger_state[11] | batch_total[9] | ovf;\n"
        "  } else if (lane == 12u) {\n"
        "    ledger_state[12] = 0u;\n"
        "  } else if (lane == 13u) {\n"
        "    var w_arr: array<u32, 9>;\n"
        "    for (var k: u32 = 0u; k < 9u; k = k + 1u) {\n"
        "      w_arr[k] = acc_out[k];\n"
        "    }\n"
        "    ledger_state[13] = el9_project_f32_bits(w_arr);\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(64)\n"
        "fn exact_ledger_commit_clear(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let lane = lid.x;\n"
        "  let cur_epoch = ledger_state[9];\n"
        "  let epoch_match = (cur_epoch == params.expected_epoch);\n"
        "  // Parallel 16-word snapshot copy (9 limbs across lanes 0..8, metadata across lanes 9..15)\n"
        "  if (lane < 16u) {\n"
        "    drained_out[lane] = ledger_state[lane];\n"
        "  }\n"
        "  storageBarrier();\n"
        "  if (epoch_match) {\n"
        "    // Parallel 9-limb zero across lanes 0..8\n"
        "    if (lane < 9u) {\n"
        "      ledger_state[lane] = 0u;\n"
        "    }\n"
        "    if (lane == 9u) {\n"
        "      ledger_state[9] = cur_epoch + 1u;\n"
        "    }\n"
        "    if (lane == 10u) {\n"
        "      ledger_state[10] = 0u;\n"
        "    }\n"
        "    if (lane == 11u) {\n"
        "      ledger_state[11] = 0u;\n"
        "    }\n"
        "    if (lane == 12u) {\n"
        "      ledger_state[12] = EL_COMMIT_OK;\n"
        "      drained_out[12] = EL_COMMIT_OK;\n"
        "    }\n"
        "    if (lane == 13u) {\n"
        "      ledger_state[13] = 0u;\n"
        "    }\n"
        "  } else {\n"
        "    if (lane == 12u) {\n"
        "      // Fail-closed: preserve in-flight ledger totals when epoch moved\n"
        "      ledger_state[12] = EL_COMMIT_EPOCH_MISMATCH;\n"
        "      drained_out[12] = EL_COMMIT_EPOCH_MISMATCH;\n"
        "    }\n"
        "  }\n"
        "}\n"
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

EshkolWgslStatus eshkol_emit_exact_ledger_c99(
    const EshkolExactLedgerSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->drift_expr) return EWGSL_ERR_INVALID_ARG;
    mp_cat(out,
        "/* Auto-emitted portable C99 (-ffp-contract=off) exact ledger diagnostic law */\n"
        "#ifndef ULG_EXACT_LEDGER_EMITTED_C99_H\n"
        "#define ULG_EXACT_LEDGER_EMITTED_C99_H\n"
        "#include <math.h>\n\n"
        "static inline double eshkol_c99_ledger_conservation_drift(double total_after, double total_before) { return "
    );
    EshkolWgslStatus st = mp_emit_c99_expr(spec->drift_expr, out);
    if (st != EWGSL_OK) return st;
    mp_cat(out, "; }\n\n#endif /* ULG_EXACT_LEDGER_EMITTED_C99_H */\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 5. Portable C99 (-ffp-contract=off) FP64 Reference Header Emitter
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_multiphysics_c99(
    const EshkolPressureMgSpec* pressure_spec,
    const EshkolIpcContactSpec* ipc_spec,
    const EshkolDecMaxwellSpec* dec_spec,
    const EshkolDiracDftSpec* dft_spec,
    EshkolWgslBuf* out
) {
    if (!out) return EWGSL_ERR_INVALID_ARG;
    EshkolWgslStatus st;

    mp_cat(out,
        "/* Auto-emitted portable C99 (-ffp-contract=off) multiphysics laws */\n"
        "#ifndef ULG_MULTIPHYSICS_EMITTED_C99_H\n"
        "#define ULG_MULTIPHYSICS_EMITTED_C99_H\n"
        "#include <math.h>\n\n"
    );

    if (pressure_spec && pressure_spec->face_mobility_expr) {
        mp_cat(out, "static inline double eshkol_c99_face_mobility(double inv_rho_a, double inv_rho_b) { return ");
        st = mp_emit_c99_expr(pressure_spec->face_mobility_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_helmholtz_diag(double inv_h2, double mob_sum, double sigma) { return ");
        st = mp_emit_c99_expr(pressure_spec->helmholtz_diag_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_pressure_flux_step(double inv_rho_face, double dp, double dt, double inv_h) { return ");
        st = mp_emit_c99_expr(pressure_spec->flux_step_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        if (pressure_spec->mms_pressure_expr) {
            mp_cat(out, "static inline double eshkol_c99_mms_pressure(double x, double y, double z) { return ");
            st = mp_emit_c99_expr(pressure_spec->mms_pressure_expr, out);
            if (st != EWGSL_OK) return st;
            mp_cat(out, "; }\n");
        }
        if (pressure_spec->mms_rhs_expr) {
            mp_cat(out, "static inline double eshkol_c99_mms_rhs(double x, double y, double z) { return ");
            st = mp_emit_c99_expr(pressure_spec->mms_rhs_expr, out);
            if (st != EWGSL_OK) return st;
            mp_cat(out, "; }\n\n");
        }
    }

    if (ipc_spec && ipc_spec->barrier_expr) {
        mp_cat(out, "static inline double eshkol_c99_ipc_barrier(double d, double d_hat) { if (d >= d_hat) return 0.0; return ");
        st = mp_emit_c99_expr(ipc_spec->barrier_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_ipc_barrier_d1(double d, double d_hat) { if (d >= d_hat) return 0.0; return ");
        st = mp_emit_c99_expr(ipc_spec->barrier_d1_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_ipc_barrier_d2(double d, double d_hat) { if (d >= d_hat) return 0.0; return ");
        st = mp_emit_c99_expr(ipc_spec->barrier_d2_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_delassus_restitution(double vn, double restitution, double w_nn) { return ");
        st = mp_emit_c99_expr(ipc_spec->restitution_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n\n");
    }

    if (dec_spec && dec_spec->hodge_dual_h_expr) {
        mp_cat(out, "static inline double eshkol_c99_hodge_dual_h(double b_val, double inv_mu0, double mu_r) { return ");
        st = mp_emit_c99_expr(dec_spec->hodge_dual_h_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_faraday_update(double b_old, double dt, double curl_e) { return ");
        st = mp_emit_c99_expr(dec_spec->faraday_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_ampere_update(double e_old, double dt, double inv_eps, double curl_h, double j_curr) { return ");
        st = mp_emit_c99_expr(dec_spec->ampere_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_biot_savart_greens(double mu0, double k2) { return ");
        st = mp_emit_c99_expr(dec_spec->biot_savart_g_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        if (dec_spec->maxwell_mag_p_expr) {
            mp_cat(out, "static inline double eshkol_c99_maxwell_magnetic_pressure(double b2, double inv_mu0) { return ");
            st = mp_emit_c99_expr(dec_spec->maxwell_mag_p_expr, out);
            if (st != EWGSL_OK) return st;
            mp_cat(out, "; }\n");
        }
        if (dec_spec->harmonic_sigma_expr) {
            mp_cat(out, "static inline double eshkol_c99_harmonic_face_sigma(double sigma_a, double sigma_b) { return ");
            st = mp_emit_c99_expr(dec_spec->harmonic_sigma_expr, out);
            if (st != EWGSL_OK) return st;
            mp_cat(out, "; }\n");
        }
        mp_cat(out, "\n");
    }

    if (dft_spec && dft_spec->slater_ex_expr) {
        mp_cat(out, "static inline double eshkol_c99_slater_ex(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->slater_ex_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_slater_ex_drs(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->slater_ex_drs_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_pz81_hi(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->pz81_hi_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_pz81_hi_drs(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->pz81_hi_drs_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_pz81_lo(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->pz81_lo_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_pz81_lo_drs(double rs) { return ");
        st = mp_emit_c99_expr(dft_spec->pz81_lo_drs_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_dirac_h1s(double Z, double c_light) { return ");
        st = mp_emit_c99_expr(dft_spec->dirac_h1s_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n");

        mp_cat(out, "static inline double eshkol_c99_local_pp_g(double Zv, double omega, double g2, double rc) { return ");
        st = mp_emit_c99_expr(dft_spec->local_pp_expr, out);
        if (st != EWGSL_OK) return st;
        mp_cat(out, "; }\n\n");
    }

    mp_cat(out, "#endif /* ULG_MULTIPHYSICS_EMITTED_C99_H */\n");
    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Heap-Allocated String Convenience Entrypoints
 * ========================================================================== */

char* eshkol_mp_compile_pressure_wgsl_alloc(const char* esk_source) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolPressureMgSpec sp;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    if (eshkol_mp_pressure_spec_from_esk(&arena, esk_source, &sp) == EWGSL_OK &&
        eshkol_emit_pressure_mg_pcg_wgsl(&sp, &buf) == EWGSL_OK && !buf.oom) {
        eshkol_sym_arena_free(&arena);
        return buf.data;
    }
    eshkol_wgsl_buf_free(&buf);
    eshkol_sym_arena_free(&arena);
    return NULL;
}

char* eshkol_mp_compile_ipc_wgsl_alloc(const char* esk_source) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolIpcContactSpec sp;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    if (eshkol_mp_ipc_spec_from_esk(&arena, esk_source, &sp) == EWGSL_OK &&
        eshkol_emit_ipc_ppf_contact_wgsl(&sp, &buf) == EWGSL_OK && !buf.oom) {
        eshkol_sym_arena_free(&arena);
        return buf.data;
    }
    eshkol_wgsl_buf_free(&buf);
    eshkol_sym_arena_free(&arena);
    return NULL;
}

char* eshkol_mp_compile_dec_wgsl_alloc(const char* esk_source) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolDecMaxwellSpec sp;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    if (eshkol_mp_dec_spec_from_esk(&arena, esk_source, &sp) == EWGSL_OK &&
        eshkol_emit_dec_maxwell_mhd_wgsl(&sp, &buf) == EWGSL_OK && !buf.oom) {
        eshkol_sym_arena_free(&arena);
        return buf.data;
    }
    eshkol_wgsl_buf_free(&buf);
    eshkol_sym_arena_free(&arena);
    return NULL;
}

char* eshkol_mp_compile_ledger_wgsl_alloc(const char* esk_source) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolExactLedgerSpec sp;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    if (eshkol_mp_ledger_spec_from_esk(&arena, esk_source, &sp) == EWGSL_OK &&
        eshkol_emit_exact_ledger_tree_wgsl(&sp, &buf) == EWGSL_OK && !buf.oom) {
        eshkol_sym_arena_free(&arena);
        return buf.data;
    }
    eshkol_wgsl_buf_free(&buf);
    eshkol_sym_arena_free(&arena);
    return NULL;
}
