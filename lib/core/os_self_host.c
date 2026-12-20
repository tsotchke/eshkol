/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Eshkol OS Phase U6: Freestanding zero-LLVM, zero-POSIX, zero-malloc in-OS
 * self-hosting Eshkol compiler (ESKB v2 bytecode + standalone W^X ELF64 for
 * x86_64, AArch64, and RISC-V 64).
 *
 * External symbol closure: ZERO external symbols (pure freestanding C11).
 */


#include "os_self_host_internal.h"

void sh_set_err(sh_prog_t* p, uint32_t line, uint32_t col) {
    if (p && p->err_line == 0u) {
        p->err_line = line;
        p->err_col = col;
    }
}

static int32_t sh_add_str(sh_prog_t* p, const char* s, uint32_t len, uint32_t* out_off) {
    if (len + 1u > SH_MAX_STRPOOL - p->strpool_used) return -1;
    uint32_t off = p->strpool_used;
    sh_copy(p->strpool + off, s, len);
    p->strpool[off + len] = '\0';
    p->strpool_used += len + 1u;
    *out_off = off;
    return 0;
}

static int32_t sh_new_node(sh_prog_t* p, sh_node_kind_t kind, uint32_t line, uint32_t col) {
    if (p->n_nodes >= SH_MAX_NODES) return -1;
    int32_t idx = (int32_t)p->n_nodes++;
    sh_zero(&p->nodes[idx], sizeof(sh_node_t));
    p->nodes[idx].kind = (uint32_t)kind;
    p->nodes[idx].line = line;
    p->nodes[idx].col = col;
    p->nodes[idx].next_sibling = -1;
    return idx;
}

/* ── S-Expression Lexer & Bounded Recursive-Descent Parser ── */

typedef struct sh_lexer {
    const char* src;
    size_t len;
    size_t pos;
    uint32_t line;
    uint32_t col;
} sh_lexer_t;

static int sh_is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static int sh_is_delim(char c) {
    return sh_is_space(c) || c == '(' || c == ')' || c == ';' || c == '"' || c == '\'';
}

static int sh_is_digit(char c) {
    return c >= '0' && c <= '9';
}

static int sh_hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return 10 + (int)(c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (int)(c - 'A');
    return -1;
}

static char sh_lex_advance(sh_lexer_t* lx) {
    char c = lx->src[lx->pos++];
    if (c == '\n') {
        lx->line++;
        lx->col = 1u;
    } else {
        lx->col++;
    }
    return c;
}

static void sh_skip_ws(sh_lexer_t* lx) {
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (sh_is_space(c)) {
            (void)sh_lex_advance(lx);
        } else if (c == ';') {
            while (lx->pos < lx->len && lx->src[lx->pos] != '\n') {
                (void)sh_lex_advance(lx);
            }
        } else {
            break;
        }
    }
}

static int sh_try_parse_number(const char* s,
                               uint32_t len,
                               int* is_float,
                               int64_t* out_i,
                               double* out_f) {
    if (len == 0u) return 0;
    uint32_t i = 0u;
    int neg = 0;
    if (s[i] == '-') {
        neg = 1;
        i++;
    } else if (s[i] == '+') {
        i++;
    }
    if (i >= len) return 0;

    /* Hex integer literal: 0x... / 0X... */
    if (i + 2u < len && s[i] == '0' && (s[i + 1u] == 'x' || s[i + 1u] == 'X')) {
        i += 2u;
        uint64_t acc = 0u;
        uint32_t digits = 0u;
        while (i < len) {
            int hv = sh_hex_val(s[i]);
            if (hv < 0) return 0;
            if (acc > (0xFFFFFFFFFFFFFFFFULL >> 4)) return 0;
            acc = (acc << 4) | (uint64_t)hv;
            digits++;
            i++;
        }
        if (digits == 0u) return 0;
        *is_float = 0;
        *out_i = neg ? -(int64_t)acc : (int64_t)acc;
        return 1;
    }

    uint64_t int_part = 0u;
    uint32_t int_digits = 0u;
    int int_overflow = 0;
    while (i < len && sh_is_digit(s[i])) {
        uint64_t d = (uint64_t)(s[i] - '0');
        if (int_part > (9223372036854775807ULL - d) / 10ULL) {
            int_overflow = 1;
        } else {
            int_part = int_part * 10ULL + d;
        }
        int_digits++;
        i++;
    }

    int has_dot = 0;
    double frac_val = 0.0;
    double frac_scale = 0.1;
    uint32_t frac_digits = 0u;
    if (i < len && s[i] == '.') {
        has_dot = 1;
        i++;
        while (i < len && sh_is_digit(s[i])) {
            frac_val += (double)(s[i] - '0') * frac_scale;
            frac_scale *= 0.1;
            frac_digits++;
            i++;
        }
    }

    if (int_digits == 0u && frac_digits == 0u) return 0;

    int has_exp = 0;
    int exp_neg = 0;
    int32_t exp_val = 0;
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        has_exp = 1;
        i++;
        if (i < len && s[i] == '-') {
            exp_neg = 1;
            i++;
        } else if (i < len && s[i] == '+') {
            i++;
        }
        uint32_t exp_digits = 0u;
        while (i < len && sh_is_digit(s[i])) {
            if (exp_val < 1000) exp_val = exp_val * 10 + (int32_t)(s[i] - '0');
            exp_digits++;
            i++;
        }
        if (exp_digits == 0u) return 0;
    }

    if (i != len) return 0;

    if (!has_dot && !has_exp) {
        if (int_overflow) {
            /* Special case: INT64_MIN (-9223372036854775808) */
            if (neg && sh_streq_lit(s, len, "-9223372036854775808")) {
                *is_float = 0;
                *out_i = (-9223372036854775807LL - 1LL);
                return 1;
            }
            return 0;
        }
        *is_float = 0;
        *out_i = neg ? -(int64_t)int_part : (int64_t)int_part;
        return 1;
    }

    /* Recompute float value accurately from digits */
    double val = (double)int_part + frac_val;
    if (has_exp) {
        double p10 = 1.0;
        for (int32_t k = 0; k < exp_val; k++) p10 *= 10.0;
        val = exp_neg ? (val / p10) : (val * p10);
    }
    *is_float = 1;
    *out_f = neg ? -val : val;
    return 1;
}

static eshkol_os_self_host_status_t sh_parse_expr(sh_prog_t* p,
                                                  sh_lexer_t* lx,
                                                  uint32_t depth,
                                                  int32_t* out_node) {
    sh_skip_ws(lx);
    if (lx->pos >= lx->len) {
        sh_set_err(p, lx->line, lx->col);
        return ESHKOL_SH_ERR_SYNTAX;
    }
    if (depth > ESHKOL_OS_SH_MAX_PARSE_DEPTH) {
        sh_set_err(p, lx->line, lx->col);
        return ESHKOL_SH_ERR_DEPTH_EXCEEDED;
    }

    uint32_t start_line = lx->line;
    uint32_t start_col = lx->col;
    char c = lx->src[lx->pos];

    /* List: ( ... ) */
    if (c == '(') {
        (void)sh_lex_advance(lx);
        int32_t list_idx = sh_new_node(p, SH_NODE_LIST, start_line, start_col);
        if (list_idx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
        p->nodes[list_idx].as.list.first_child = -1;
        p->nodes[list_idx].as.list.count = 0u;

        int32_t last_child = -1;
        for (;;) {
            sh_skip_ws(lx);
            if (lx->pos >= lx->len) {
                sh_set_err(p, start_line, start_col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            if (lx->src[lx->pos] == ')') {
                (void)sh_lex_advance(lx);
                break;
            }
            int32_t child = -1;
            eshkol_os_self_host_status_t st = sh_parse_expr(p, lx, depth + 1u, &child);
            if (st != ESHKOL_SH_OK) return st;
            if (last_child < 0) {
                p->nodes[list_idx].as.list.first_child = child;
            } else {
                p->nodes[last_child].next_sibling = child;
            }
            last_child = child;
            p->nodes[list_idx].as.list.count++;
        }
        *out_node = list_idx;
        return ESHKOL_SH_OK;
    }

    if (c == ')') {
        sh_set_err(p, start_line, start_col);
        return ESHKOL_SH_ERR_SYNTAX;
    }

    /* Quoted empty list: '() */
    if (c == '\'') {
        (void)sh_lex_advance(lx);
        if (lx->pos + 1u < lx->len && lx->src[lx->pos] == '(' && lx->src[lx->pos + 1u] == ')') {
            (void)sh_lex_advance(lx);
            (void)sh_lex_advance(lx);
            int32_t nil_idx = sh_new_node(p, SH_NODE_NIL, start_line, start_col);
            if (nil_idx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
            *out_node = nil_idx;
            return ESHKOL_SH_OK;
        }
        sh_set_err(p, start_line, start_col);
        return ESHKOL_SH_ERR_UNSUPPORTED_FORM;
    }

    /* String literal: "..." */
    if (c == '"') {
        (void)sh_lex_advance(lx);
        char tmp[256];
        uint32_t tlen = 0u;
        int closed = 0;
        while (lx->pos < lx->len) {
            char ch = sh_lex_advance(lx);
            if (ch == '"') {
                closed = 1;
                break;
            }
            if (ch == '\\') {
                if (lx->pos >= lx->len) {
                    sh_set_err(p, lx->line, lx->col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                char esc = sh_lex_advance(lx);
                if (esc == 'n') ch = '\n';
                else if (esc == 'r') ch = '\r';
                else if (esc == 't') ch = '\t';
                else if (esc == '\\') ch = '\\';
                else if (esc == '"') ch = '"';
                else ch = esc;
            }
            if (tlen >= sizeof(tmp) - 1u) {
                sh_set_err(p, start_line, start_col);
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            tmp[tlen++] = ch;
        }
        if (!closed) {
            sh_set_err(p, start_line, start_col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        uint32_t soff = 0u;
        if (sh_add_str(p, tmp, tlen, &soff) < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
        int32_t sidx = sh_new_node(p, SH_NODE_STRING, start_line, start_col);
        if (sidx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
        p->nodes[sidx].as.str.off = soff;
        p->nodes[sidx].as.str.len = tlen;
        *out_node = sidx;
        return ESHKOL_SH_OK;
    }

    /* Atom: boolean, number, or symbol */
    size_t tok_start = lx->pos;
    while (lx->pos < lx->len && !sh_is_delim(lx->src[lx->pos])) {
        (void)sh_lex_advance(lx);
    }
    uint32_t tok_len = (uint32_t)(lx->pos - tok_start);
    const char* tok = lx->src + tok_start;
    if (tok_len == 0u) {
        sh_set_err(p, start_line, start_col);
        return ESHKOL_SH_ERR_SYNTAX;
    }

    if (sh_streq_lit(tok, tok_len, "#t") || sh_streq_lit(tok, tok_len, "#true")) {
        int32_t bidx = sh_new_node(p, SH_NODE_BOOL, start_line, start_col);
        if (bidx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
        p->nodes[bidx].as.bv = 1;
        *out_node = bidx;
        return ESHKOL_SH_OK;
    }
    if (sh_streq_lit(tok, tok_len, "#f") || sh_streq_lit(tok, tok_len, "#false")) {
        int32_t bidx = sh_new_node(p, SH_NODE_BOOL, start_line, start_col);
        if (bidx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
        p->nodes[bidx].as.bv = 0;
        *out_node = bidx;
        return ESHKOL_SH_OK;
    }

    int is_float = 0;
    int64_t iv = 0;
    double fv = 0.0;
    if (sh_try_parse_number(tok, tok_len, &is_float, &iv, &fv)) {
        if (is_float) {
            int32_t fidx = sh_new_node(p, SH_NODE_FLOAT, start_line, start_col);
            if (fidx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
            p->nodes[fidx].as.fv = fv;
            *out_node = fidx;
        } else {
            int32_t iidx = sh_new_node(p, SH_NODE_INT, start_line, start_col);
            if (iidx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
            p->nodes[iidx].as.iv = iv;
            *out_node = iidx;
        }
        return ESHKOL_SH_OK;
    }

    if (tok_len > 255u) {
        sh_set_err(p, start_line, start_col);
        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }
    uint32_t soff = 0u;
    if (sh_add_str(p, tok, tok_len, &soff) < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
    int32_t sym_idx = sh_new_node(p, SH_NODE_SYMBOL, start_line, start_col);
    if (sym_idx < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
    p->nodes[sym_idx].as.str.off = soff;
    p->nodes[sym_idx].as.str.len = tok_len;
    *out_node = sym_idx;
    return ESHKOL_SH_OK;
}

int sh_find_func(const sh_prog_t* p, const char* name, uint32_t len) {
    for (uint32_t i = 0u; i < p->n_funcs; i++) {
        const char* fn = p->strpool + p->funcs[i].name_off;
        if (sh_memeq(fn, p->funcs[i].name_len, name, len)) {
            return (int)i;
        }
    }
    return -1;
}

int sh_node_is_sym(const sh_prog_t* p, int32_t idx, const char* lit) {
    if (idx < 0 || p->nodes[idx].kind != SH_NODE_SYMBOL) return 0;
    const char* s = p->strpool + p->nodes[idx].as.str.off;
    return sh_streq_lit(s, p->nodes[idx].as.str.len, lit);
}

int sh_lookup_syscall(const sh_prog_t* p,
                             int32_t node_idx,
                             uint32_t* out_sysno,
                             int32_t* out_vm_fid,
                             uint32_t* out_arity) {
    int64_t num = -1;
    if (p->nodes[node_idx].kind == SH_NODE_INT) {
        num = p->nodes[node_idx].as.iv;
    } else if (p->nodes[node_idx].kind == SH_NODE_SYMBOL) {
        const char* s = p->strpool + p->nodes[node_idx].as.str.off;
        uint32_t len = p->nodes[node_idx].as.str.len;
        if (sh_streq_lit(s, len, "cap-derive"))         num = ESHKOL_SYS_CAP_DERIVE;
        else if (sh_streq_lit(s, len, "cap-revoke"))    num = ESHKOL_SYS_CAP_REVOKE;
        else if (sh_streq_lit(s, len, "cap-drop"))      num = ESHKOL_SYS_CAP_DROP;
        else if (sh_streq_lit(s, len, "ipc-submit"))    num = ESHKOL_SYS_IPC_SUBMIT;
        else if (sh_streq_lit(s, len, "ipc-complete"))  num = ESHKOL_SYS_IPC_COMPLETE;
        else if (sh_streq_lit(s, len, "ipc-wait"))      num = ESHKOL_SYS_IPC_WAIT;
        else if (sh_streq_lit(s, len, "page-map"))      num = ESHKOL_SYS_PAGE_MAP;
        else if (sh_streq_lit(s, len, "page-unmap"))    num = ESHKOL_SYS_PAGE_UNMAP;
        else if (sh_streq_lit(s, len, "task-yield"))    num = ESHKOL_SYS_TASK_YIELD;
        else if (sh_streq_lit(s, len, "task-exit"))     num = ESHKOL_SYS_TASK_EXIT;
        else if (sh_streq_lit(s, len, "console-write")) num = ESHKOL_SYS_CONSOLE_WRITE;
    }

    switch (num) {
    case ESHKOL_SYS_CAP_DERIVE:
        *out_sysno = ESHKOL_SYS_CAP_DERIVE;
        *out_vm_fid = SH_VM_CALL_CAP_DERIVE;
        *out_arity = 3u;
        return 1;
    case ESHKOL_SYS_CAP_REVOKE:
        *out_sysno = ESHKOL_SYS_CAP_REVOKE;
        *out_vm_fid = SH_VM_CALL_CAP_REVOKE;
        *out_arity = 1u;
        return 1;
    case ESHKOL_SYS_CAP_DROP:
        *out_sysno = ESHKOL_SYS_CAP_DROP;
        *out_vm_fid = SH_VM_CALL_CAP_DROP;
        *out_arity = 1u;
        return 1;
    case ESHKOL_SYS_IPC_SUBMIT:
        *out_sysno = ESHKOL_SYS_IPC_SUBMIT;
        *out_vm_fid = SH_VM_CALL_IPC_SUBMIT;
        *out_arity = 4u;
        return 1;
    case ESHKOL_SYS_IPC_COMPLETE:
        *out_sysno = ESHKOL_SYS_IPC_COMPLETE;
        *out_vm_fid = SH_VM_CALL_IPC_COMPLETE;
        *out_arity = 4u;
        return 1;
    case ESHKOL_SYS_IPC_WAIT:
        *out_sysno = ESHKOL_SYS_IPC_WAIT;
        *out_vm_fid = SH_VM_CALL_IPC_WAIT;
        *out_arity = 3u;
        return 1;
    case ESHKOL_SYS_PAGE_MAP:
        *out_sysno = ESHKOL_SYS_PAGE_MAP;
        *out_vm_fid = SH_VM_CALL_PAGE_MAP;
        *out_arity = 4u;
        return 1;
    case ESHKOL_SYS_PAGE_UNMAP:
        *out_sysno = ESHKOL_SYS_PAGE_UNMAP;
        *out_vm_fid = SH_VM_CALL_PAGE_UNMAP;
        *out_arity = 3u;
        return 1;
    case ESHKOL_SYS_TASK_YIELD:
        *out_sysno = ESHKOL_SYS_TASK_YIELD;
        *out_vm_fid = SH_VM_CALL_TASK_YIELD;
        *out_arity = 0u;
        return 1;
    case ESHKOL_SYS_TASK_EXIT:
        *out_sysno = ESHKOL_SYS_TASK_EXIT;
        *out_vm_fid = SH_VM_CALL_TASK_EXIT;
        *out_arity = 1u;
        return 1;
    case ESHKOL_SYS_CONSOLE_WRITE:
        *out_sysno = ESHKOL_SYS_CONSOLE_WRITE;
        *out_vm_fid = SH_VM_CALL_CONSOLE_WRITE;
        *out_arity = 3u;
        return 1;
    default:
        return 0;
    }
}

eshkol_os_self_host_status_t sh_parse_program(sh_prog_t* p,
                                                     const char* source,
                                                     size_t source_len,
                                                     void* workspace,
                                                     size_t workspace_bytes) {
    sh_zero(p, sizeof(*p));
    if (sh_arena_init(&p->arena, workspace, workspace_bytes) < 0) {
        return ESHKOL_SH_ERR_INVALID_ARG;
    }

    p->nodes = (sh_node_t*)sh_arena_alloc(&p->arena, SH_MAX_NODES * sizeof(sh_node_t));
    p->strpool = (char*)sh_arena_alloc(&p->arena, SH_MAX_STRPOOL);
    p->funcs = (sh_func_def_t*)sh_arena_alloc(&p->arena, SH_MAX_FUNCS * sizeof(sh_func_def_t));
    p->top_exprs = (int32_t*)sh_arena_alloc(&p->arena, SH_MAX_TOP_EXPRS * sizeof(int32_t));
    if (!p->nodes || !p->strpool || !p->funcs || !p->top_exprs) {
        return ESHKOL_SH_ERR_WORKSPACE_OOM;
    }

    /* Reserve slot 0 for "main" entry function */
    uint32_t main_off = 0u;
    if (sh_add_str(p, "main", 4u, &main_off) < 0) return ESHKOL_SH_ERR_WORKSPACE_OOM;
    p->funcs[0].name_off = main_off;
    p->funcs[0].name_len = 4u;
    p->funcs[0].is_main = 1u;
    p->funcs[0].body_first = -1;
    p->funcs[0].closure_const_idx = -1;
    p->n_funcs = 1u;

    sh_lexer_t lx;
    lx.src = source;
    lx.len = source_len;
    lx.pos = 0u;
    lx.line = 1u;
    lx.col = 1u;

    int has_explicit_main = 0;

    for (;;) {
        sh_skip_ws(&lx);
        if (lx.pos >= lx.len) break;

        int32_t form = -1;
        eshkol_os_self_host_status_t st = sh_parse_expr(p, &lx, 0u, &form);
        if (st != ESHKOL_SH_OK) return st;

        if (p->nodes[form].kind == SH_NODE_LIST &&
            p->nodes[form].as.list.count >= 1u &&
            sh_node_is_sym(p, p->nodes[form].as.list.first_child, "define")) {
            uint32_t fcnt = p->nodes[form].as.list.count;
            if (fcnt < 3u) {
                sh_set_err(p, p->nodes[form].line, p->nodes[form].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            int32_t sig = p->nodes[p->nodes[form].as.list.first_child].next_sibling;
            int32_t body_first = p->nodes[sig].next_sibling;
            uint32_t body_count = fcnt - 2u;

            if (p->nodes[sig].kind == SH_NODE_LIST) {
                if (p->nodes[sig].as.list.count < 1u) {
                    sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                int32_t fname_node = p->nodes[sig].as.list.first_child;
                if (p->nodes[fname_node].kind != SH_NODE_SYMBOL) {
                    sh_set_err(p, p->nodes[fname_node].line, p->nodes[fname_node].col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                const char* fn_str = p->strpool + p->nodes[fname_node].as.str.off;
                uint32_t fn_len = p->nodes[fname_node].as.str.len;
                uint32_t n_params = p->nodes[sig].as.list.count - 1u;
                if (n_params > SH_MAX_PARAMS) {
                    sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                    return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                }

                uint32_t target_idx = 0u;
                if (sh_streq_lit(fn_str, fn_len, "main")) {
                    if (has_explicit_main || n_params != 0u) {
                        sh_set_err(p, p->nodes[fname_node].line, p->nodes[fname_node].col);
                        return has_explicit_main ? ESHKOL_SH_ERR_DUPLICATE_SYMBOL
                                                 : ESHKOL_SH_ERR_ARITY;
                    }
                    has_explicit_main = 1;
                    target_idx = 0u;
                } else {
                    if (sh_find_func(p, fn_str, fn_len) >= 0) {
                        sh_set_err(p, p->nodes[fname_node].line, p->nodes[fname_node].col);
                        return ESHKOL_SH_ERR_DUPLICATE_SYMBOL;
                    }
                    if (p->n_funcs >= SH_MAX_FUNCS) {
                        sh_set_err(p, p->nodes[fname_node].line, p->nodes[fname_node].col);
                        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                    }
                    target_idx = p->n_funcs++;
                    sh_zero(&p->funcs[target_idx], sizeof(sh_func_def_t));
                    p->funcs[target_idx].name_off = p->nodes[fname_node].as.str.off;
                    p->funcs[target_idx].name_len = fn_len;
                    p->funcs[target_idx].closure_const_idx = -1;
                }

                p->funcs[target_idx].n_params = n_params;
                p->funcs[target_idx].body_first = body_first;
                p->funcs[target_idx].body_count = body_count;
                int32_t param = p->nodes[fname_node].next_sibling;
                for (uint32_t pi = 0u; pi < n_params; pi++) {
                    if (param < 0 || p->nodes[param].kind != SH_NODE_SYMBOL) {
                        sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                        return ESHKOL_SH_ERR_SYNTAX;
                    }
                    p->funcs[target_idx].param_off[pi] = p->nodes[param].as.str.off;
                    p->funcs[target_idx].param_len[pi] = p->nodes[param].as.str.len;
                    param = p->nodes[param].next_sibling;
                }
            } else if (p->nodes[sig].kind == SH_NODE_SYMBOL) {
                if (body_count != 1u) {
                    sh_set_err(p, p->nodes[form].line, p->nodes[form].col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                const char* vn_str = p->strpool + p->nodes[sig].as.str.off;
                uint32_t vn_len = p->nodes[sig].as.str.len;
                if (sh_find_func(p, vn_str, vn_len) >= 0) {
                    sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                    return ESHKOL_SH_ERR_DUPLICATE_SYMBOL;
                }
                if (p->n_funcs >= SH_MAX_FUNCS) {
                    sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                    return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                }
                uint32_t idx = p->n_funcs++;
                sh_zero(&p->funcs[idx], sizeof(sh_func_def_t));
                p->funcs[idx].name_off = p->nodes[sig].as.str.off;
                p->funcs[idx].name_len = vn_len;
                p->funcs[idx].n_params = 0u;
                p->funcs[idx].body_first = body_first;
                p->funcs[idx].body_count = 1u;
                p->funcs[idx].is_value_def = 1u;
                p->funcs[idx].closure_const_idx = -1;
            } else {
                sh_set_err(p, p->nodes[sig].line, p->nodes[sig].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
        } else {
            if (p->n_top_exprs >= SH_MAX_TOP_EXPRS) {
                sh_set_err(p, p->nodes[form].line, p->nodes[form].col);
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            p->top_exprs[p->n_top_exprs++] = form;
        }
    }

    if (p->n_top_exprs == 0u && !has_explicit_main && p->n_funcs == 1u) {
        sh_set_err(p, 1u, 1u);
        return ESHKOL_SH_ERR_SYNTAX;
    }

    return ESHKOL_SH_OK;
}

/* ── ESKB v2 Bytecode Emitter ── */

typedef struct sh_const_entry {
    uint8_t type;
    uint8_t is_func_desc;
    uint8_t pad[2];
    uint32_t str_len;
    union {
        int64_t iv;
        uint64_t fbits;
        uint8_t bv;
        uint32_t str_off;
    } as;
} sh_const_entry_t;

typedef struct sh_eskb_instr {
    uint8_t op;
    uint8_t pad0;
    uint16_t pad1;
    int32_t operand;
} sh_eskb_instr_t;


typedef struct sh_eskb_ctx {
    sh_prog_t* prog;
    sh_const_entry_t* consts;
    uint32_t n_consts;
    sh_eskb_instr_t* code;
    uint32_t code_len;
    uint32_t cur_func_idx;
    uint32_t cur_func_start;
    sh_local_var_t locals[SH_MAX_LOCALS];
    uint32_t n_locals;
    uint32_t stack_depth;
    uint32_t max_locals;
    uint32_t lifted_counter;
} sh_eskb_ctx_t;

static int32_t sh_eskb_add_const_int(sh_eskb_ctx_t* c, int64_t val, int dedup) {
    if (dedup) {
        for (uint32_t i = 0u; i < c->n_consts; i++) {
            if (c->consts[i].type == SH_ESKB_CONST_INT64 &&
                !c->consts[i].is_func_desc &&
                c->consts[i].as.iv == val) {
                return (int32_t)i;
            }
        }
    }
    if (c->n_consts >= SH_MAX_CONSTS) return -1;
    uint32_t idx = c->n_consts++;
    sh_zero(&c->consts[idx], sizeof(sh_const_entry_t));
    c->consts[idx].type = SH_ESKB_CONST_INT64;
    c->consts[idx].is_func_desc = dedup ? 0u : 1u;
    c->consts[idx].as.iv = val;
    return (int32_t)idx;
}

static int32_t sh_eskb_add_const_f64(sh_eskb_ctx_t* c, double val) {
    uint64_t bits = sh_f64_to_bits(val);
    for (uint32_t i = 0u; i < c->n_consts; i++) {
        if (c->consts[i].type == SH_ESKB_CONST_F64 && c->consts[i].as.fbits == bits) {
            return (int32_t)i;
        }
    }
    if (c->n_consts >= SH_MAX_CONSTS) return -1;
    uint32_t idx = c->n_consts++;
    sh_zero(&c->consts[idx], sizeof(sh_const_entry_t));
    c->consts[idx].type = SH_ESKB_CONST_F64;
    c->consts[idx].as.fbits = bits;
    return (int32_t)idx;
}

static int32_t sh_eskb_add_const_str(sh_eskb_ctx_t* c, uint32_t off, uint32_t len) {
    for (uint32_t i = 0u; i < c->n_consts; i++) {
        if (c->consts[i].type == SH_ESKB_CONST_STRING &&
            c->consts[i].str_len == len &&
            sh_memeq(c->prog->strpool + c->consts[i].as.str_off, len,
                     c->prog->strpool + off, len)) {
            return (int32_t)i;
        }
    }
    if (c->n_consts >= SH_MAX_CONSTS) return -1;
    uint32_t idx = c->n_consts++;
    sh_zero(&c->consts[idx], sizeof(sh_const_entry_t));
    c->consts[idx].type = SH_ESKB_CONST_STRING;
    c->consts[idx].as.str_off = off;
    c->consts[idx].str_len = len;
    return (int32_t)idx;
}

static int32_t sh_eskb_emit(sh_eskb_ctx_t* c, uint8_t op, int32_t operand) {
    if (c->code_len >= SH_MAX_ESKB_INSTRS) return -1;
    uint32_t idx = c->code_len++;
    c->code[idx].op = op;
    c->code[idx].pad0 = 0u;
    c->code[idx].pad1 = 0u;
    c->code[idx].operand = operand;
    return (int32_t)(idx - c->cur_func_start);
}

static int sh_eskb_find_local(const sh_eskb_ctx_t* c, const char* name, uint32_t len) {
    for (int i = (int)c->n_locals - 1; i >= 0; i--) {
        const char* ln = c->prog->strpool + c->locals[i].name_off;
        if (sh_memeq(ln, c->locals[i].name_len, name, len)) {
            return (int)c->locals[i].slot;
        }
    }
    return -1;
}

static int32_t sh_eskb_func_const(sh_eskb_ctx_t* c, uint32_t fi) {
    if (c->prog->funcs[fi].closure_const_idx < 0) {
        /* Dedicated non-deduplicated constant slot patched once code offsets are final */
        int32_t ci = sh_eskb_add_const_int(c, 0, 0);
        if (ci < 0) return -1;
        c->prog->funcs[fi].closure_const_idx = ci;
    }
    return c->prog->funcs[fi].closure_const_idx;
}

static eshkol_os_self_host_status_t sh_eskb_compile_expr(sh_eskb_ctx_t* c,
                                                         int32_t node_idx,
                                                         int is_tail);

static eshkol_os_self_host_status_t sh_eskb_compile_seq(sh_eskb_ctx_t* c,
                                                        int32_t first,
                                                        uint32_t count,
                                                        int is_tail) {
    if (count == 0u) {
        if (sh_eskb_emit(c, SH_OP_VOID, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        c->stack_depth++;
        return ESHKOL_SH_OK;
    }
    int32_t cur = first;
    for (uint32_t i = 0u; i < count; i++) {
        int last = (i + 1u == count);
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, last ? is_tail : 0);
        if (st != ESHKOL_SH_OK) return st;
        if (!last) {
            if (sh_eskb_emit(c, SH_OP_POP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            c->stack_depth--;
        }
        cur = c->prog->nodes[cur].next_sibling;
    }
    return ESHKOL_SH_OK;
}

static eshkol_os_self_host_status_t sh_eskb_compile_let(sh_eskb_ctx_t* c,
                                                        int32_t list_idx,
                                                        int is_star,
                                                        int is_tail) {
    sh_prog_t* p = c->prog;
    int32_t head = p->nodes[list_idx].as.list.first_child;
    uint32_t total = p->nodes[list_idx].as.list.count;
    if (total < 3u) {
        sh_set_err(p, p->nodes[list_idx].line, p->nodes[list_idx].col);
        return ESHKOL_SH_ERR_SYNTAX;
    }
    int32_t second = p->nodes[head].next_sibling;

    /* Named let: (let loop ((x1 e1) ...) body...) */
    if (!is_star && p->nodes[second].kind == SH_NODE_SYMBOL) {
        if (total < 4u) {
            sh_set_err(p, p->nodes[list_idx].line, p->nodes[list_idx].col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        int32_t binds = p->nodes[second].next_sibling;
        if (p->nodes[binds].kind != SH_NODE_LIST) {
            sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        uint32_t n_binds = p->nodes[binds].as.list.count;
        if (n_binds > SH_MAX_PARAMS) {
            sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        if (p->n_funcs >= SH_MAX_FUNCS) {
            sh_set_err(p, p->nodes[list_idx].line, p->nodes[list_idx].col);
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        /* Create lifted helper function named by the named-let loop symbol */
        uint32_t fi = p->n_funcs++;
        sh_zero(&p->funcs[fi], sizeof(sh_func_def_t));
        p->funcs[fi].name_off = p->nodes[second].as.str.off;
        p->funcs[fi].name_len = p->nodes[second].as.str.len;
        p->funcs[fi].n_params = n_binds;
        p->funcs[fi].body_first = p->nodes[binds].next_sibling;
        p->funcs[fi].body_count = total - 3u;
        p->funcs[fi].closure_const_idx = -1;

        int32_t fci = sh_eskb_func_const(c, fi);
        if (fci < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        if (sh_eskb_emit(c, SH_OP_CLOSURE, fci) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        c->stack_depth++;

        int32_t bnode = p->nodes[binds].as.list.first_child;
        for (uint32_t i = 0u; i < n_binds; i++) {
            if (p->nodes[bnode].kind != SH_NODE_LIST || p->nodes[bnode].as.list.count != 2u) {
                sh_set_err(p, p->nodes[bnode].line, p->nodes[bnode].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            int32_t bname = p->nodes[bnode].as.list.first_child;
            int32_t bval = p->nodes[bname].next_sibling;
            if (p->nodes[bname].kind != SH_NODE_SYMBOL) {
                sh_set_err(p, p->nodes[bname].line, p->nodes[bname].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            p->funcs[fi].param_off[i] = p->nodes[bname].as.str.off;
            p->funcs[fi].param_len[i] = p->nodes[bname].as.str.len;
            eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, bval, 0);
            if (st != ESHKOL_SH_OK) return st;
            bnode = p->nodes[bnode].next_sibling;
        }
        if (sh_eskb_emit(c, is_tail ? SH_OP_TAIL_CALL : SH_OP_CALL, (int32_t)n_binds) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth -= n_binds;
        return ESHKOL_SH_OK;
    }

    int32_t binds = second;
    if (p->nodes[binds].kind != SH_NODE_LIST) {
        sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
        return ESHKOL_SH_ERR_SYNTAX;
    }
    uint32_t n_binds = p->nodes[binds].as.list.count;
    if (c->n_locals + n_binds > SH_MAX_LOCALS) {
        sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }

    uint32_t saved_locals = c->n_locals;
    uint32_t base_slot = c->stack_depth;
    uint32_t pending_off[SH_MAX_LOCALS];
    uint32_t pending_len[SH_MAX_LOCALS];

    int32_t bnode = p->nodes[binds].as.list.first_child;
    for (uint32_t i = 0u; i < n_binds; i++) {
        if (p->nodes[bnode].kind != SH_NODE_LIST || p->nodes[bnode].as.list.count != 2u) {
            sh_set_err(p, p->nodes[bnode].line, p->nodes[bnode].col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        int32_t bname = p->nodes[bnode].as.list.first_child;
        int32_t bval = p->nodes[bname].next_sibling;
        if (p->nodes[bname].kind != SH_NODE_SYMBOL) {
            sh_set_err(p, p->nodes[bname].line, p->nodes[bname].col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, bval, 0);
        if (st != ESHKOL_SH_OK) return st;

        if (is_star) {
            c->locals[c->n_locals].name_off = p->nodes[bname].as.str.off;
            c->locals[c->n_locals].name_len = p->nodes[bname].as.str.len;
            c->locals[c->n_locals].slot = base_slot + i;
            c->n_locals++;
            if (c->n_locals > c->max_locals) c->max_locals = c->n_locals;
        } else {
            pending_off[i] = p->nodes[bname].as.str.off;
            pending_len[i] = p->nodes[bname].as.str.len;
        }
        bnode = p->nodes[bnode].next_sibling;
    }

    if (!is_star) {
        for (uint32_t i = 0u; i < n_binds; i++) {
            c->locals[c->n_locals].name_off = pending_off[i];
            c->locals[c->n_locals].name_len = pending_len[i];
            c->locals[c->n_locals].slot = base_slot + i;
            c->n_locals++;
            if (c->n_locals > c->max_locals) c->max_locals = c->n_locals;
        }
    }

    eshkol_os_self_host_status_t st = sh_eskb_compile_seq(
        c, p->nodes[binds].next_sibling, total - 2u, is_tail);
    c->n_locals = saved_locals;
    if (st != ESHKOL_SH_OK) return st;

    if (n_binds > 0u) {
        if (sh_eskb_emit(c, SH_OP_POPN, (int32_t)n_binds) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth -= n_binds;
    }
    return ESHKOL_SH_OK;
}

static eshkol_os_self_host_status_t sh_eskb_compile_expr(sh_eskb_ctx_t* c,
                                                         int32_t node_idx,
                                                         int is_tail) {
    sh_prog_t* p = c->prog;
    const sh_node_t* n = &p->nodes[node_idx];

    switch (n->kind) {
    case SH_NODE_INT: {
        int32_t ci = sh_eskb_add_const_int(c, n->as.iv, 1);
        if (ci < 0 || sh_eskb_emit(c, SH_OP_CONST, ci) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth++;
        return ESHKOL_SH_OK;
    }
    case SH_NODE_FLOAT: {
        int32_t ci = sh_eskb_add_const_f64(c, n->as.fv);
        if (ci < 0 || sh_eskb_emit(c, SH_OP_CONST, ci) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth++;
        return ESHKOL_SH_OK;
    }
    case SH_NODE_BOOL:
        if (sh_eskb_emit(c, n->as.bv ? SH_OP_TRUE : SH_OP_FALSE, 0) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth++;
        return ESHKOL_SH_OK;
    case SH_NODE_NIL:
        if (sh_eskb_emit(c, SH_OP_NIL, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        c->stack_depth++;
        return ESHKOL_SH_OK;
    case SH_NODE_STRING: {
        int32_t ci = sh_eskb_add_const_str(c, n->as.str.off, n->as.str.len);
        if (ci < 0 || sh_eskb_emit(c, SH_OP_CONST, ci) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth++;
        return ESHKOL_SH_OK;
    }
    case SH_NODE_SYMBOL: {
        const char* s = p->strpool + n->as.str.off;
        uint32_t len = n->as.str.len;
        int slot = sh_eskb_find_local(c, s, len);
        if (slot >= 0) {
            if (sh_eskb_emit(c, SH_OP_GET_LOCAL, (int32_t)slot) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            c->stack_depth++;
            return ESHKOL_SH_OK;
        }
        int fi = sh_find_func(p, s, len);
        if (fi >= 0 && p->funcs[fi].is_value_def) {
            int32_t fci = sh_eskb_func_const(c, (uint32_t)fi);
            if (fci < 0 ||
                sh_eskb_emit(c, SH_OP_CLOSURE, fci) < 0 ||
                sh_eskb_emit(c, SH_OP_CALL, 0) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            c->stack_depth++;
            return ESHKOL_SH_OK;
        }
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_UNBOUND_SYMBOL;
    }
    case SH_NODE_LIST:
        break;
    default:
        return ESHKOL_SH_ERR_SYNTAX;
    }

    /* List expression */
    if (n->as.list.count == 0u) {
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_SYNTAX;
    }
    int32_t head = n->as.list.first_child;
    if (p->nodes[head].kind != SH_NODE_SYMBOL) {
        sh_set_err(p, p->nodes[head].line, p->nodes[head].col);
        return ESHKOL_SH_ERR_UNSUPPORTED_FORM;
    }
    const char* op_str = p->strpool + p->nodes[head].as.str.off;
    uint32_t op_len = p->nodes[head].as.str.len;
    uint32_t argc = n->as.list.count - 1u;
    int32_t first_arg = p->nodes[head].next_sibling;

    /* Special forms */
    if (sh_streq_lit(op_str, op_len, "if")) {
        if (argc != 2u && argc != 3u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cond_n = first_arg;
        int32_t then_n = p->nodes[cond_n].next_sibling;
        int32_t else_n = (argc == 3u) ? p->nodes[then_n].next_sibling : -1;

        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cond_n, 0);
        if (st != ESHKOL_SH_OK) return st;
        int32_t jfalse_pc = sh_eskb_emit(c, SH_OP_JUMP_IF_FALSE, 0);
        if (jfalse_pc < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        c->stack_depth--;

        uint32_t depth_before = c->stack_depth;
        st = sh_eskb_compile_expr(c, then_n, is_tail);
        if (st != ESHKOL_SH_OK) return st;
        int32_t jend_pc = sh_eskb_emit(c, SH_OP_JUMP, 0);
        if (jend_pc < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;

        int32_t else_target = (int32_t)(c->code_len - c->cur_func_start);
        c->code[c->cur_func_start + (uint32_t)jfalse_pc].operand = else_target;

        c->stack_depth = depth_before;
        if (else_n >= 0) {
            st = sh_eskb_compile_expr(c, else_n, is_tail);
            if (st != ESHKOL_SH_OK) return st;
        } else {
            if (sh_eskb_emit(c, SH_OP_FALSE, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            c->stack_depth++;
        }
        int32_t end_target = (int32_t)(c->code_len - c->cur_func_start);
        c->code[c->cur_func_start + (uint32_t)jend_pc].operand = end_target;
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "begin")) {
        return sh_eskb_compile_seq(c, first_arg, argc, is_tail);
    }

    if (sh_streq_lit(op_str, op_len, "let")) {
        return sh_eskb_compile_let(c, node_idx, 0, is_tail);
    }

    if (sh_streq_lit(op_str, op_len, "let*")) {
        return sh_eskb_compile_let(c, node_idx, 1, is_tail);
    }

    if (sh_streq_lit(op_str, op_len, "and")) {
        if (argc == 0u) {
            if (sh_eskb_emit(c, SH_OP_TRUE, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            c->stack_depth++;
            return ESHKOL_SH_OK;
        }
        int32_t jumps[32];
        uint32_t njumps = 0u;
        int32_t cur = first_arg;
        for (uint32_t i = 0u; i < argc; i++) {
            int last = (i + 1u == argc);
            eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, last ? is_tail : 0);
            if (st != ESHKOL_SH_OK) return st;
            if (!last) {
                if (njumps >= 32u) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                if (sh_eskb_emit(c, SH_OP_DUP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                int32_t jf = sh_eskb_emit(c, SH_OP_JUMP_IF_FALSE, 0);
                if (jf < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                jumps[njumps++] = jf;
                if (sh_eskb_emit(c, SH_OP_POP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                c->stack_depth--;
            }
            cur = p->nodes[cur].next_sibling;
        }
        int32_t end_pc = (int32_t)(c->code_len - c->cur_func_start);
        for (uint32_t i = 0u; i < njumps; i++) {
            c->code[c->cur_func_start + (uint32_t)jumps[i]].operand = end_pc;
        }
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "or")) {
        if (argc == 0u) {
            if (sh_eskb_emit(c, SH_OP_FALSE, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            c->stack_depth++;
            return ESHKOL_SH_OK;
        }
        int32_t jumps[32];
        uint32_t njumps = 0u;
        int32_t cur = first_arg;
        for (uint32_t i = 0u; i < argc; i++) {
            int last = (i + 1u == argc);
            eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, last ? is_tail : 0);
            if (st != ESHKOL_SH_OK) return st;
            if (!last) {
                if (njumps >= 32u) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                if (sh_eskb_emit(c, SH_OP_DUP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                int32_t jf = sh_eskb_emit(c, SH_OP_JUMP_IF_FALSE, 0);
                int32_t jdone = sh_eskb_emit(c, SH_OP_JUMP, 0);
                if (jf < 0 || jdone < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                jumps[njumps++] = jdone;
                c->code[c->cur_func_start + (uint32_t)jf].operand =
                    (int32_t)(c->code_len - c->cur_func_start);
                if (sh_eskb_emit(c, SH_OP_POP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                c->stack_depth--;
            }
            cur = p->nodes[cur].next_sibling;
        }
        int32_t end_pc = (int32_t)(c->code_len - c->cur_func_start);
        for (uint32_t i = 0u; i < njumps; i++) {
            c->code[c->cur_func_start + (uint32_t)jumps[i]].operand = end_pc;
        }
        return ESHKOL_SH_OK;
    }

    /* Capability syscall form: (os-syscall num cap arg0 ...) */
    if (sh_streq_lit(op_str, op_len, "os-syscall")) {
        if (argc < 1u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        uint32_t sysno = 0u;
        int32_t vm_fid = 0;
        uint32_t expected_args = 0u;
        if (!sh_lookup_syscall(p, first_arg, &sysno, &vm_fid, &expected_args)) {
            sh_set_err(p, p->nodes[first_arg].line, p->nodes[first_arg].col);
            return ESHKOL_SH_ERR_INVALID_SYSCALL;
        }
        (void)sysno;
        if (argc - 1u != expected_args) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cur = p->nodes[first_arg].next_sibling;
        for (uint32_t i = 0u; i < expected_args; i++) {
            eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, 0);
            if (st != ESHKOL_SH_OK) return st;
            cur = p->nodes[cur].next_sibling;
        }
        if (sh_eskb_emit(c, SH_OP_NATIVE_CALL, vm_fid) < 0) {
            return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        c->stack_depth = c->stack_depth - expected_args + 1u;
        return ESHKOL_SH_OK;
    }

    /* Arithmetic primitives */
    if (sh_streq_lit(op_str, op_len, "+") || sh_streq_lit(op_str, op_len, "*")) {
        int is_add = (op_str[0] == '+');
        if (argc == 0u) {
            int32_t ci = sh_eskb_add_const_int(c, is_add ? 0 : 1, 1);
            if (ci < 0 || sh_eskb_emit(c, SH_OP_CONST, ci) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            c->stack_depth++;
            return ESHKOL_SH_OK;
        }
        int32_t cur = first_arg;
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, 0);
        if (st != ESHKOL_SH_OK) return st;
        for (uint32_t i = 1u; i < argc; i++) {
            cur = p->nodes[cur].next_sibling;
            st = sh_eskb_compile_expr(c, cur, 0);
            if (st != ESHKOL_SH_OK) return st;
            if (sh_eskb_emit(c, is_add ? SH_OP_ADD : SH_OP_MUL, 0) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            c->stack_depth--;
        }
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "-") || sh_streq_lit(op_str, op_len, "/")) {
        int is_sub = (op_str[0] == '-');
        if (argc == 0u || (!is_sub && argc < 2u)) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cur = first_arg;
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, 0);
        if (st != ESHKOL_SH_OK) return st;
        if (is_sub && argc == 1u) {
            if (sh_eskb_emit(c, SH_OP_NEG, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            return ESHKOL_SH_OK;
        }
        for (uint32_t i = 1u; i < argc; i++) {
            cur = p->nodes[cur].next_sibling;
            st = sh_eskb_compile_expr(c, cur, 0);
            if (st != ESHKOL_SH_OK) return st;
            if (sh_eskb_emit(c, is_sub ? SH_OP_SUB : SH_OP_DIV, 0) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            c->stack_depth--;
        }
        return ESHKOL_SH_OK;
    }

    /* Binary primitives: modulo/remainder, comparisons, cons */
    uint8_t bin_op = 0u;
    if (sh_streq_lit(op_str, op_len, "modulo") || sh_streq_lit(op_str, op_len, "remainder")) bin_op = SH_OP_MOD;
    else if (sh_streq_lit(op_str, op_len, "="))    bin_op = SH_OP_EQ;
    else if (sh_streq_lit(op_str, op_len, "<"))    bin_op = SH_OP_LT;
    else if (sh_streq_lit(op_str, op_len, "<="))   bin_op = SH_OP_LE;
    else if (sh_streq_lit(op_str, op_len, ">"))    bin_op = SH_OP_GT;
    else if (sh_streq_lit(op_str, op_len, ">="))   bin_op = SH_OP_GE;
    else if (sh_streq_lit(op_str, op_len, "cons")) bin_op = SH_OP_CONS;
    if (bin_op != 0u) {
        if (argc != 2u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t a1 = first_arg;
        int32_t a2 = p->nodes[a1].next_sibling;
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, a1, 0);
        if (st != ESHKOL_SH_OK) return st;
        st = sh_eskb_compile_expr(c, a2, 0);
        if (st != ESHKOL_SH_OK) return st;
        if (sh_eskb_emit(c, bin_op, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        c->stack_depth--;
        return ESHKOL_SH_OK;
    }

    /* Unary primitives */
    uint8_t un_op = 0u;
    if (sh_streq_lit(op_str, op_len, "not"))        un_op = SH_OP_NOT;
    else if (sh_streq_lit(op_str, op_len, "abs"))   un_op = SH_OP_ABS;
    else if (sh_streq_lit(op_str, op_len, "car"))   un_op = SH_OP_CAR;
    else if (sh_streq_lit(op_str, op_len, "cdr"))   un_op = SH_OP_CDR;
    else if (sh_streq_lit(op_str, op_len, "null?")) un_op = SH_OP_NULL_P;
    else if (sh_streq_lit(op_str, op_len, "pair?")) un_op = SH_OP_PAIR_P;
    if (un_op != 0u) {
        if (argc != 1u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, first_arg, 0);
        if (st != ESHKOL_SH_OK) return st;
        if (sh_eskb_emit(c, un_op, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        return ESHKOL_SH_OK;
    }

    /* User-defined function call */
    int fi = sh_find_func(p, op_str, op_len);
    if (fi < 0) {
        sh_set_err(p, p->nodes[head].line, p->nodes[head].col);
        return ESHKOL_SH_ERR_UNBOUND_SYMBOL;
    }
    if (argc != p->funcs[fi].n_params) {
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_ARITY;
    }

    /* Direct self-tail-call lowering: zero-allocation loop via SET_LOCAL + OS_OP_LOOP */
    if (is_tail && (uint32_t)fi == c->cur_func_idx && !p->funcs[fi].is_main) {
        uint32_t n_params = p->funcs[fi].n_params;
        uint32_t extra_slots = c->stack_depth > n_params ? (c->stack_depth - n_params) : 0u;
        int32_t cur = first_arg;
        for (uint32_t i = 0u; i < n_params; i++) {
            eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, 0);
            if (st != ESHKOL_SH_OK) return st;
            cur = p->nodes[cur].next_sibling;
        }
        for (int32_t i = (int32_t)n_params - 1; i >= 0; i--) {
            if (sh_eskb_emit(c, SH_OP_SET_LOCAL, i) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            c->stack_depth--;
        }
        for (uint32_t i = 0u; i < extra_slots; i++) {
            if (sh_eskb_emit(c, SH_OP_POP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        if (sh_eskb_emit(c, SH_OP_LOOP, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        /* Keep stack_depth accounting consistent for sibling branches */
        c->stack_depth++;
        return ESHKOL_SH_OK;
    }

    int32_t fci = sh_eskb_func_const(c, (uint32_t)fi);
    if (fci < 0 || sh_eskb_emit(c, SH_OP_CLOSURE, fci) < 0) {
        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }
    c->stack_depth++;

    int32_t cur = first_arg;
    for (uint32_t i = 0u; i < argc; i++) {
        eshkol_os_self_host_status_t st = sh_eskb_compile_expr(c, cur, 0);
        if (st != ESHKOL_SH_OK) return st;
        cur = p->nodes[cur].next_sibling;
    }
    if (sh_eskb_emit(c, is_tail ? SH_OP_TAIL_CALL : SH_OP_CALL, (int32_t)argc) < 0) {
        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }
    c->stack_depth -= argc;
    return ESHKOL_SH_OK;
}

/* ── ESKB v2 Serialization Helpers ── */

typedef struct sh_byte_buf {
    uint8_t* data;
    size_t cap;
    size_t len;
} sh_byte_buf_t;

static int sh_buf_u8(sh_byte_buf_t* b, uint8_t v) {
    if (b->len >= b->cap) return -1;
    b->data[b->len++] = v;
    return 0;
}

static int sh_buf_bytes(sh_byte_buf_t* b, const void* src, size_t n) {
    if (n > b->cap - b->len) return -1;
    sh_copy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int sh_buf_u64_le(sh_byte_buf_t* b, uint64_t v) {
    if (8u > b->cap - b->len) return -1;
    sh_put_u64_le(b->data + b->len, v);
    b->len += 8u;
    return 0;
}

static int sh_buf_leb(sh_byte_buf_t* b, uint64_t val) {
    do {
        uint8_t byte = (uint8_t)(val & 0x7Fu);
        val >>= 7;
        if (val != 0u) byte |= 0x80u;
        if (sh_buf_u8(b, byte) < 0) return -1;
    } while (val != 0u);
    return 0;
}

static uint64_t sh_zigzag_i32(int32_t v) {
    uint64_t u = (uint64_t)(int64_t)v;
    return (u << 1) ^ (uint64_t)(v < 0 ? ~0ULL : 0ULL);
}

/* ── Public API: Compile Eshkol Source to ESKB v2 ── */

eshkol_os_self_host_status_t eshkol_os_compile_to_eskb(
    const char* source,
    size_t source_len,
    void* workspace,
    size_t workspace_bytes,
    uint8_t* out_buf,
    size_t out_cap,
    eshkol_os_compile_result_t* out_result) {
    eshkol_os_compile_result_t res;
    sh_zero(&res, sizeof(res));

    if (!source || source_len == 0u || !workspace ||
        workspace_bytes < ESHKOL_OS_SH_MIN_WORKSPACE_BYTES ||
        !out_buf || out_cap < 32u) {
        res.status = ESHKOL_SH_ERR_INVALID_ARG;
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    sh_prog_t prog;
    eshkol_os_self_host_status_t st = sh_parse_program(
        &prog, source, source_len, workspace, workspace_bytes);
    if (st != ESHKOL_SH_OK) {
        res.status = st;
        res.error_line = prog.err_line;
        res.error_col = prog.err_col;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return st;
    }

    sh_eskb_ctx_t ctx;
    sh_zero(&ctx, sizeof(ctx));
    ctx.prog = &prog;
    ctx.consts = (sh_const_entry_t*)sh_arena_alloc(
        &prog.arena, SH_MAX_CONSTS * sizeof(sh_const_entry_t));
    ctx.code = (sh_eskb_instr_t*)sh_arena_alloc(
        &prog.arena, SH_MAX_ESKB_INSTRS * sizeof(sh_eskb_instr_t));
    uint8_t* const_sec_mem = (uint8_t*)sh_arena_alloc(&prog.arena, SH_MAX_CONST_SEC_BYTES);
    uint8_t* code_sec_mem = (uint8_t*)sh_arena_alloc(&prog.arena, SH_MAX_CODE_SEC_BYTES);
    if (!ctx.consts || !ctx.code || !const_sec_mem || !code_sec_mem) {
        res.status = ESHKOL_SH_ERR_WORKSPACE_OOM;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    /* Compile all functions (index 0 = main, plus any lifted named-let helpers) */
    for (uint32_t fi = 0u; fi < prog.n_funcs; fi++) {
        ctx.cur_func_idx = fi;
        ctx.cur_func_start = ctx.code_len;
        ctx.n_locals = 0u;
        ctx.stack_depth = 0u;
        ctx.max_locals = 0u;

        sh_func_def_t* f = &prog.funcs[fi];
        for (uint32_t pi = 0u; pi < f->n_params; pi++) {
            ctx.locals[ctx.n_locals].name_off = f->param_off[pi];
            ctx.locals[ctx.n_locals].name_len = f->param_len[pi];
            ctx.locals[ctx.n_locals].slot = pi;
            ctx.n_locals++;
        }
        ctx.stack_depth = f->n_params;
        ctx.max_locals = f->n_params;

        if (fi == 0u && prog.n_top_exprs > 0u) {
            for (uint32_t ti = 0u; ti < prog.n_top_exprs; ti++) {
                int last = (ti + 1u == prog.n_top_exprs);
                st = sh_eskb_compile_expr(&ctx, prog.top_exprs[ti], last ? 1 : 0);
                if (st != ESHKOL_SH_OK) break;
                if (!last) {
                    if (sh_eskb_emit(&ctx, SH_OP_POP, 0) < 0) {
                        st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
                        break;
                    }
                    ctx.stack_depth--;
                }
            }
        } else if (f->body_count > 0u) {
            st = sh_eskb_compile_seq(&ctx, f->body_first, f->body_count, 1);
        } else {
            int32_t zci = sh_eskb_add_const_int(&ctx, 0, 1);
            if (zci < 0 || sh_eskb_emit(&ctx, SH_OP_CONST, zci) < 0) {
                st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
        }

        if (st == ESHKOL_SH_OK) {
            if (sh_eskb_emit(&ctx, SH_OP_RETURN, 0) < 0) {
                st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
        }
        if (st != ESHKOL_SH_OK) {
            res.status = st;
            res.error_line = prog.err_line;
            res.error_col = prog.err_col;
            res.workspace_peak_bytes = prog.arena.peak;
            sh_arena_rewind(&prog.arena);
            if (out_result) sh_copy(out_result, &res, sizeof(res));
            return st;
        }

        f->code_offset = ctx.cur_func_start;
        f->code_len = ctx.code_len - ctx.cur_func_start;
        f->n_locals = ctx.max_locals;
    }

    /* Patch function closure constants with final global code offsets + arity */
    for (uint32_t fi = 0u; fi < prog.n_funcs; fi++) {
        int32_t ci = prog.funcs[fi].closure_const_idx;
        if (ci >= 0) {
            int64_t encoded = (int64_t)(uint64_t)prog.funcs[fi].code_offset |
                              (((int64_t)prog.funcs[fi].n_params) << 32) |
                              (1LL << 40);
            ctx.consts[ci].as.iv = encoded;
        }
    }

    /* Serialize CONST section */
    sh_byte_buf_t const_sec;
    const_sec.data = const_sec_mem;
    const_sec.cap = SH_MAX_CONST_SEC_BYTES;
    const_sec.len = 0u;
    if (sh_buf_leb(&const_sec, ctx.n_consts) < 0) {
        st = ESHKOL_SH_ERR_WORKSPACE_OOM;
    }
    for (uint32_t i = 0u; st == ESHKOL_SH_OK && i < ctx.n_consts; i++) {
        const sh_const_entry_t* ce = &ctx.consts[i];
        if (sh_buf_u8(&const_sec, ce->type) < 0) { st = ESHKOL_SH_ERR_WORKSPACE_OOM; break; }
        if (ce->type == SH_ESKB_CONST_INT64) {
            if (sh_buf_u64_le(&const_sec, (uint64_t)ce->as.iv) < 0) st = ESHKOL_SH_ERR_WORKSPACE_OOM;
        } else if (ce->type == SH_ESKB_CONST_F64) {
            if (sh_buf_u64_le(&const_sec, ce->as.fbits) < 0) st = ESHKOL_SH_ERR_WORKSPACE_OOM;
        } else if (ce->type == SH_ESKB_CONST_BOOL) {
            if (sh_buf_u8(&const_sec, ce->as.bv) < 0) st = ESHKOL_SH_ERR_WORKSPACE_OOM;
        } else if (ce->type == SH_ESKB_CONST_STRING) {
            if (sh_buf_leb(&const_sec, ce->str_len) < 0 ||
                sh_buf_bytes(&const_sec, prog.strpool + ce->as.str_off, ce->str_len) < 0) {
                st = ESHKOL_SH_ERR_WORKSPACE_OOM;
            }
        }
    }

    /* Serialize CODE section */
    sh_byte_buf_t code_sec;
    code_sec.data = code_sec_mem;
    code_sec.cap = SH_MAX_CODE_SEC_BYTES;
    code_sec.len = 0u;
    if (st == ESHKOL_SH_OK && sh_buf_leb(&code_sec, prog.n_funcs) < 0) {
        st = ESHKOL_SH_ERR_WORKSPACE_OOM;
    }
    for (uint32_t fi = 0u; st == ESHKOL_SH_OK && fi < prog.n_funcs; fi++) {
        const sh_func_def_t* f = &prog.funcs[fi];
        if (sh_buf_leb(&code_sec, f->name_len) < 0 ||
            sh_buf_bytes(&code_sec, prog.strpool + f->name_off, f->name_len) < 0 ||
            sh_buf_u8(&code_sec, (uint8_t)f->n_params) < 0 ||
            sh_buf_leb(&code_sec, f->n_locals) < 0 ||
            sh_buf_leb(&code_sec, 0u) < 0 ||
            sh_buf_leb(&code_sec, f->code_len) < 0) {
            st = ESHKOL_SH_ERR_WORKSPACE_OOM;
            break;
        }
        for (uint32_t ii = 0u; ii < f->code_len; ii++) {
            const sh_eskb_instr_t* ins = &ctx.code[f->code_offset + ii];
            if (sh_buf_u8(&code_sec, ins->op) < 0 ||
                sh_buf_leb(&code_sec, sh_zigzag_i32(ins->operand)) < 0) {
                st = ESHKOL_SH_ERR_WORKSPACE_OOM;
                break;
            }
        }
    }

    if (st != ESHKOL_SH_OK) {
        res.status = st;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return st;
    }

    /* Assemble final ESKB v2 container directly into out_buf */
    sh_byte_buf_t out;
    out.data = out_buf;
    out.cap = out_cap;
    out.len = 0u;
    sh_zero(out_buf, 16u);
    out.len = 16u; /* Reserve 16-byte header */

    if (sh_buf_leb(&out, 2u) < 0 ||
        sh_buf_u8(&out, SH_ESKB_SECTION_CONST) < 0 ||
        sh_buf_leb(&out, const_sec.len) < 0 ||
        sh_buf_u8(&out, SH_ESKB_SECTION_CODE) < 0 ||
        sh_buf_leb(&out, code_sec.len) < 0 ||
        sh_buf_bytes(&out, const_sec.data, const_sec.len) < 0 ||
        sh_buf_bytes(&out, code_sec.data, code_sec.len) < 0) {
        res.status = ESHKOL_SH_ERR_OUTPUT_TOO_SMALL;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    uint32_t crc = sh_crc32(out_buf + 16u, out.len - 16u);
    sh_put_u32_le(out_buf + 0u, SH_ESKB_MAGIC);
    sh_put_u32_le(out_buf + 4u, SH_ESKB_VERSION);
    sh_put_u32_le(out_buf + 8u, 1u);
    sh_put_u32_le(out_buf + 12u, crc);

    res.status = ESHKOL_SH_OK;
    res.crc32 = crc;
    res.bytes_written = out.len;
    res.function_count = prog.n_funcs;
    res.instruction_count = ctx.code_len;
    res.constant_count = ctx.n_consts;
    res.workspace_peak_bytes = prog.arena.peak;

    sh_arena_rewind(&prog.arena);
    if (out_result) sh_copy(out_result, &res, sizeof(res));
    return ESHKOL_SH_OK;
}


const char* eshkol_os_self_host_status_name(eshkol_os_self_host_status_t status) {
    switch (status) {
    case ESHKOL_SH_OK:                   return "ESHKOL_SH_OK";
    case ESHKOL_SH_ERR_INVALID_ARG:      return "ESHKOL_SH_ERR_INVALID_ARG";
    case ESHKOL_SH_ERR_SYNTAX:           return "ESHKOL_SH_ERR_SYNTAX";
    case ESHKOL_SH_ERR_DEPTH_EXCEEDED:   return "ESHKOL_SH_ERR_DEPTH_EXCEEDED";
    case ESHKOL_SH_ERR_UNBOUND_SYMBOL:   return "ESHKOL_SH_ERR_UNBOUND_SYMBOL";
    case ESHKOL_SH_ERR_ARITY:            return "ESHKOL_SH_ERR_ARITY";
    case ESHKOL_SH_ERR_UNSUPPORTED_FORM: return "ESHKOL_SH_ERR_UNSUPPORTED_FORM";
    case ESHKOL_SH_ERR_WORKSPACE_OOM:    return "ESHKOL_SH_ERR_WORKSPACE_OOM";
    case ESHKOL_SH_ERR_OUTPUT_TOO_SMALL: return "ESHKOL_SH_ERR_OUTPUT_TOO_SMALL";
    case ESHKOL_SH_ERR_INVALID_TARGET:   return "ESHKOL_SH_ERR_INVALID_TARGET";
    case ESHKOL_SH_ERR_INVALID_SYSCALL:  return "ESHKOL_SH_ERR_INVALID_SYSCALL";
    case ESHKOL_SH_ERR_DUPLICATE_SYMBOL: return "ESHKOL_SH_ERR_DUPLICATE_SYMBOL";
    case ESHKOL_SH_ERR_LIMIT_EXCEEDED:   return "ESHKOL_SH_ERR_LIMIT_EXCEEDED";
    }
    return "ESHKOL_SH_UNKNOWN";
}

const char* eshkol_os_target_isa_name(eshkol_os_target_isa_t target) {
    switch (target) {
    case ESHKOL_OS_TARGET_X86_64:  return "x86_64";
    case ESHKOL_OS_TARGET_AARCH64: return "aarch64";
    case ESHKOL_OS_TARGET_RISCV64: return "riscv64";
    }
    return "unknown";
}

/* Single freestanding TU inclusion so libeshkol-os-self-host.a has zero
 * cross-object undefined symbols under llvm-nm -u. */
#include "os_self_host_native.inc"
