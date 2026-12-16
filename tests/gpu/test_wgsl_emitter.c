/**
 * @file test_wgsl_emitter.c
 * @brief Standalone pure-C unit & CLI bridge test for `vm_wgsl_emitter.c`.
 *
 * Build & run with zero LLVM dependency:
 *   gcc -std=c99 -Wall -Wextra -Iinc lib/backend/vm_wgsl_emitter.c tests/test_wgsl_emitter.c -lm -o /tmp/test_wgsl_emitter
 *   /tmp/test_wgsl_emitter
 *   /tmp/test_wgsl_emitter --emit-tait-json
 */

#include "eshkol/backend/wgsl_emitter.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static double eval_sym(const EshkolSymNode* n, double j_val, double stiffness, double gamma) {
    assert(n != NULL);
    switch (n->op) {
    case ESYM_CONST: return n->const_val;
    case ESYM_VAR:   return j_val;
    case ESYM_PARAM: return strcmp(n->name, "gamma") == 0 ? gamma : stiffness;
    case ESYM_NEG:   return -eval_sym(n->left, j_val, stiffness, gamma);
    case ESYM_ADD:   return eval_sym(n->left, j_val, stiffness, gamma) + eval_sym(n->right, j_val, stiffness, gamma);
    case ESYM_SUB:   return eval_sym(n->left, j_val, stiffness, gamma) - eval_sym(n->right, j_val, stiffness, gamma);
    case ESYM_MUL:   return eval_sym(n->left, j_val, stiffness, gamma) * eval_sym(n->right, j_val, stiffness, gamma);
    case ESYM_DIV:   return eval_sym(n->left, j_val, stiffness, gamma) / eval_sym(n->right, j_val, stiffness, gamma);
    case ESYM_POW:   return pow(eval_sym(n->left, j_val, stiffness, gamma), eval_sym(n->right, j_val, stiffness, gamma));
    case ESYM_SQRT:  return sqrt(eval_sym(n->left, j_val, stiffness, gamma));
    case ESYM_SIN:   return sin(eval_sym(n->left, j_val, stiffness, gamma));
    case ESYM_COS:   return cos(eval_sym(n->left, j_val, stiffness, gamma));
    case ESYM_EXP:   return exp(eval_sym(n->left, j_val, stiffness, gamma));
    case ESYM_LOG:   return log(eval_sym(n->left, j_val, stiffness, gamma));
    case ESYM_ABS:   return fabs(eval_sym(n->left, j_val, stiffness, gamma));
    default:         assert(0 && "unexpected op"); return 0.0;
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "--emit-tait-json") == 0) {
        EshkolWgslBuf json;
        eshkol_wgsl_buf_init(&json);
        EshkolWgslStatus st = eshkol_wgsl_emit_tait_eos_law_ir_json(0.25, 4.0, &json);
        assert(st == EWGSL_OK);
        fputs(json.data, stdout);
        eshkol_wgsl_buf_free(&json);
        return 0;
    }

    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);

    /* 1. Tait EOS P(J) = B * ((1/J)^gamma - 1) and exact symbolic AD dP/dJ */
    EshkolSymNode* j = eshkol_sym_var(&arena, "j_val");
    EshkolSymNode* p = eshkol_sym_binop(
        &arena, ESYM_MUL,
        eshkol_sym_param(&arena, "stiffnessPa"),
        eshkol_sym_binop(
            &arena, ESYM_SUB,
            eshkol_sym_binop(
                &arena, ESYM_POW,
                eshkol_sym_binop(&arena, ESYM_DIV, eshkol_sym_const(&arena, 1.0), j),
                eshkol_sym_param(&arena, "gamma")
            ),
            eshkol_sym_const(&arena, 1.0)
        )
    );

    EshkolWgslStatus st = EWGSL_OK;
    EshkolSymNode* dp_dj = eshkol_sym_diff(&arena, p, "j_val", &st);
    assert(st == EWGSL_OK && dp_dj != NULL);

    /* Numeric verification against analytic dP/dJ = -B * gamma * J^(-gamma - 1) */
    const double B = 3.04e8;
    const double gamma = 7.0;
    const double j_samples[3] = { 0.85, 0.95, 1.0 };
    for (int i = 0; i < 3; ++i) {
        double jv = j_samples[i];
        double got_p = eval_sym(p, jv, B, gamma);
        double exp_p = B * (pow(1.0 / jv, gamma) - 1.0);
        double got_dp = eval_sym(dp_dj, jv, B, gamma);
        double exp_dp = -B * gamma * pow(jv, -gamma - 1.0);
        assert(fabs(got_p - exp_p) / (fabs(exp_p) + 1.0) < 1e-12);
        assert(fabs(got_dp - exp_dp) / fabs(exp_dp) < 1e-12);
    }

    /* 2. Direct WGSL compute kernel emission */
    EshkolWgslBuf wgsl;
    eshkol_wgsl_buf_init(&wgsl);
    const char* params[2] = { "stiffnessPa", "gamma" };
    EshkolLawEnvelope env = { "j_val", 0.25, 4.0, 1 };
    st = eshkol_wgsl_emit_scalar_ad_kernel("eval_tait_c_ad", "j_val", params, 2, p, dp_dj, &env, &wgsl);
    assert(st == EWGSL_OK);
    assert(strstr(wgsl.data, "@compute @workgroup_size(64, 1, 1)") != NULL);
    assert(strstr(wgsl.data, "fn eval_tait_c_ad") != NULL);
    assert(strstr(wgsl.data, "law_params.stiffnessPa") != NULL);
    assert(strstr(wgsl.data, "law_params.gamma") != NULL);
    assert(strstr(wgsl.data, "atomicAdd(&law_receipt[1], 1u)") != NULL);
    eshkol_wgsl_buf_free(&wgsl);

    /* 3. ULG `peercompute.ulg.law-ir.v1` JSON emission */
    EshkolWgslBuf json;
    eshkol_wgsl_buf_init(&json);
    st = eshkol_wgsl_emit_tait_eos_law_ir_json(0.25, 4.0, &json);
    assert(st == EWGSL_OK);
    assert(strstr(json.data, "\"schema\":\"peercompute.ulg.law-ir.v1\"") != NULL);
    assert(strstr(json.data, "\"letRepresentedVolume\"") != NULL);
    assert(strstr(json.data, "\"resolvedAbsolutePressurePa\"") != NULL);
    assert(strstr(json.data, "\"effectiveBulkModulusPa\"") != NULL);
    eshkol_wgsl_buf_free(&json);

    /* 4. Fail-closed rejection of forbidden non-GPU ops (closure/alloc/recurse) */
    EshkolSymNode* bad = eshkol_sym_unop(&arena, ESYM_CLOSURE, j);
    EshkolWgslBuf bad_out;
    eshkol_wgsl_buf_init(&bad_out);
    assert(eshkol_wgsl_emit_expr(bad, "law_params", &bad_out) == EWGSL_ERR_FORBIDDEN_GPU_OP);
    assert(eshkol_wgsl_emit_expr_json(bad, &bad_out) == EWGSL_ERR_FORBIDDEN_GPU_OP);
    EshkolWgslStatus bad_diff_st = EWGSL_OK;
    assert(eshkol_sym_diff(&arena, bad, "j_val", &bad_diff_st) == NULL);
    assert(bad_diff_st == EWGSL_ERR_FORBIDDEN_GPU_OP);
    eshkol_wgsl_buf_free(&bad_out);

    /* 5. Fail-closed rejection of non-finite constants */
    EshkolSymNode* nan_node = eshkol_sym_const(&arena, NAN);
    EshkolWgslBuf nan_out;
    eshkol_wgsl_buf_init(&nan_out);
    assert(eshkol_wgsl_emit_expr(nan_node, "law_params", &nan_out) == EWGSL_ERR_NON_FINITE_CONST);
    eshkol_wgsl_buf_free(&nan_out);

    /* 6. Multi-slab arena stress (> 600 nodes crossing 256-node slab boundaries):
     *    proves zero pointer invalidation across slab allocations while staying
     *    within the bounded 256-level AST recursion cap. */
    EshkolSymNode* sum = eshkol_sym_var(&arena, "j_val");
    for (int grp = 0; grp < 8; ++grp) {
        EshkolSymNode* chunk = eshkol_sym_const(&arena, 0.0);
        for (int k = 0; k < 40; ++k) {
            chunk = eshkol_sym_binop(&arena, ESYM_ADD, chunk, eshkol_sym_const(&arena, 1.0));
        }
        sum = eshkol_sym_binop(&arena, ESYM_ADD, sum, chunk);
    }
    assert(arena.total_nodes > 640);
    assert(fabs(eval_sym(sum, 2.5, B, gamma) - 322.5) < 1e-12);
    EshkolSymNode* dsum = eshkol_sym_diff(&arena, sum, "j_val", &st);
    assert(st == EWGSL_OK && dsum != NULL);
    assert(fabs(eval_sym(dsum, 2.5, B, gamma) - 1.0) < 1e-12);
    /* Original Tait EOS node allocated in slab 0 remains valid and uncorrupted */
    assert(fabs(eval_sym(p, 0.9, B, gamma) - B * (pow(1.0 / 0.9, gamma) - 1.0)) < 1e-3);

    /* 7. Hardening negative controls: NULL param_names, non-finite envelope bounds,
     *    and deep AST (> 256 depth) failing closed without stack overflow. */
    {
        EshkolWgslBuf neg_out;
        eshkol_wgsl_buf_init(&neg_out);
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", NULL, 1, p, dp_dj, NULL, &neg_out)
               == EWGSL_ERR_INVALID_ARG);
        const char* null_entry[2] = { "stiffnessPa", NULL };
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", null_entry, 2, p, dp_dj, NULL, &neg_out)
               == EWGSL_ERR_INVALID_ARG);
        const char* empty_entry[1] = { "" };
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", empty_entry, 1, p, dp_dj, NULL, &neg_out)
               == EWGSL_ERR_INVALID_ARG);

        EshkolLawEnvelope nan_env = { "j_val", NAN, 4.0, 1 };
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", params, 2, p, dp_dj, &nan_env, &neg_out)
               == EWGSL_ERR_NON_FINITE_CONST);
        EshkolLawEnvelope inf_env = { "j_val", 0.25, INFINITY, 1 };
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", params, 2, p, dp_dj, &inf_env, &neg_out)
               == EWGSL_ERR_NON_FINITE_CONST);
        EshkolLawEnvelope ninf_env = { "j_val", -INFINITY, 4.0, 1 };
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", params, 2, p, dp_dj, &ninf_env, &neg_out)
               == EWGSL_ERR_NON_FINITE_CONST);

        /* Deep AST (>256 depth) must fail closed across validation, emission, AD, and simplify */
        EshkolSymNode* deep = eshkol_sym_var(&arena, "j_val");
        for (int d = 0; d < 300; ++d) {
            deep = eshkol_sym_binop(&arena, ESYM_ADD, deep, eshkol_sym_const(&arena, 1.0));
        }
        assert(eshkol_wgsl_emit_expr(deep, "law_params", &neg_out) == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_wgsl_emit_expr_json(deep, &neg_out) == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_wgsl_emit_scalar_ad_kernel("k", "j_val", params, 2, deep, NULL, NULL, &neg_out)
               == EWGSL_ERR_INVALID_ARG);
        EshkolWgslStatus deep_st = EWGSL_OK;
        assert(eshkol_sym_diff(&arena, deep, "j_val", &deep_st) == NULL);
        assert(deep_st == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_sym_simplify(&arena, deep) == NULL);
        eshkol_wgsl_buf_free(&neg_out);
    }

    eshkol_sym_arena_free(&arena);
    printf("PASS: test_wgsl_emitter (Tait EOS symbolic AD + WGSL + ULG Law-IR JSON + fail-closed GPU guards + multi-slab arena)\n");
    return 0;
}
