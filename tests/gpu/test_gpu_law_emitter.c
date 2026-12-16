/**
 * @file test_gpu_law_emitter.c
 * @brief Standalone zero-LLVM C99 verification suite for Eshkol v1.4.0's
 *        multi-target GPU law compiler (`wgsl_emitter.h` + `gpu_law_emitter.h`).
 *
 * Tests:
 *   1. All fail-closed `.esk` parser & signature invariants (closures, trailing
 *      forms, swapped params, parallel `let` vs `let*`, forbidden optional laws)
 *   2. Guaranteed C99 floating-point literals (zero integer-division truncation)
 *   3. Multi-law `.esk` emission across ALL targets:
 *      - WebGPU WGSL `f32` & 53-bit IEEE-754 `sf64`
 *      - ADR-0003 `SSE1`/`SST1`-native WGSL `f32` & `sf64` (+ sparse-brick atlas)
 *      - Apple Metal MSL 3.0 `f32` & **53-bit IEEE-754 `sf64`**
 *      - Portable C99 (`-ffp-contract=off`)
 *   4. Optional `--emit-metal <f32.metal> <sf64.metal>` CLI mode for `xcrun metal`
 *      zero-warning compilation gates.
 */

#include "eshkol/backend/gpu_law_emitter.h"
#include "eshkol/backend/eshkol_multiphysics_emitter.h"
#include "eshkol/backend/eshkol_facilities_emitter.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* kFullEskLaws =
    "(define (neohookean-iso-pressure J k_vol) (* k_vol (- J 1.0) J))\n"
    "(define (tait-eos-pressure j_val stiffnessPa gamma)\n"
    "  (* stiffnessPa (- (expt (/ 1.0 j_val) gamma) 1.0)))\n"
    "(define (stefan-melt-fraction h_spec h_sol dh_fus)\n"
    "  (min 1.0 (max 0.0 (/ (- h_spec h_sol) dh_fus))))\n"
    "(define (fourier-cond-alpha k_th rho0 cp_mat dt dx_min)\n"
    "  (min 0.20 (max 0.0 (* 2.0 (/ (* (/ k_th (* rho0 cp_mat)) dt) (* dx_min dx_min))))))\n"
    "(define (representative-mass-scale mass_phys rep_count)\n"
    "  (* mass_phys (max 1.0 rep_count)))\n";

static int write_text(const char* path, const char* data, size_t len) {
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    size_t n = fwrite(data, 1, len, f);
    fclose(f);
    return n == len;
}

int main(int argc, char** argv) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);

    /* 1. Fail-closed closure rejection */
    {
        EshkolSymNode* bad = NULL;
        const char* v[1] = { "x" };
        assert(eshkol_sym_parse_esk_define(&arena, "(define (b x) (lambda (y) (+ x y)))", "b", v, 1, &bad)
               == EWGSL_ERR_FORBIDDEN_GPU_OP);
    }
    /* 2. Fail-closed trailing form */
    {
        EshkolSymNode* bad = NULL;
        const char* v[1] = { "x" };
        assert(eshkol_sym_parse_esk_define(&arena, "(define (b x) (+ x 1) (lambda (y) y))", "b", v, 1, &bad)
               != EWGSL_OK);
    }
    /* 3. Fail-closed swapped parameter order */
    {
        EshkolSymNode* bad = NULL;
        const char* v[2] = { "J", "k_vol" };
        assert(eshkol_sym_parse_esk_define(&arena, "(define (p k_vol J) (* k_vol (- J 1)))", "p", v, 2, &bad)
               == EWGSL_ERR_INVALID_ARG);
    }
    /* 4. Parallel `let` vs sequential `let*` scoping */
    {
        EshkolSymNode* n = NULL;
        const char* v[1] = { "x" };
        assert(eshkol_sym_parse_esk_define(&arena, "(define (f x) (let ((a (+ x 1)) (b (+ a 2))) b))", "f", v, 1, &n)
               != EWGSL_OK);
        assert(eshkol_sym_parse_esk_define(&arena, "(define (f x) (let* ((a (+ x 1)) (b (+ a 2))) (* a b)))", "f", v, 1, &n)
               == EWGSL_OK && n != NULL);
    }
    /* 5. Fail-closed optional law forbidden op + Audit #11 exact arity & comment/whitespace safety */
    {
        EshkolMpmKernelSpec sp;
        const char* bad_esk =
            "(define (neohookean-iso-pressure J k_vol) (* k_vol (- J 1.0)))\n"
            "(define (stefan-melt-fraction h_spec h_sol dh_fus) (lambda (z) z))\n";
        assert(eshkol_mpm_spec_from_esk(&arena, bad_esk, EMPM_PREC_F32, &sp) == EWGSL_ERR_FORBIDDEN_GPU_OP);

        EshkolSymNode* extra_bad = NULL;
        const char* v2[2] = { "J", "k_vol" };
        assert(eshkol_sym_parse_esk_define(
            &arena, "(define (neohookean-iso-pressure J k_vol extra) (* k_vol (- J 1.0)))",
            "neohookean-iso-pressure", v2, 2, &extra_bad
        ) == EWGSL_ERR_INVALID_ARG);

        const char* commented_esk =
            ";; (define (stefan-melt-fraction h_spec h_sol dh_fus) (lambda (z) z))\n"
            "(define (neohookean-iso-pressure J k_vol) (* k_vol (- J 1.0) J))\n"
            "(define   (tait-eos-pressure j_val stiffnessPa gamma)\n"
            "  (* 1.25 stiffnessPa (- (expt (/ 1.0 j_val) gamma) 1.0)))\n";
        assert(eshkol_mpm_spec_from_esk(&arena, commented_esk, EMPM_PREC_F32, &sp) == EWGSL_OK);
    }
    /* 6. Guaranteed C99 float literals */
    {
        EshkolSymNode* expr = NULL;
        const char* v[2] = { "J", "k_vol" };
        assert(eshkol_sym_parse_esk_define(&arena, "(define (neohookean-iso-pressure J k_vol) (* k_vol (- (/ 1 J) 1)))",
                                           "neohookean-iso-pressure", v, 2, &expr) == EWGSL_OK);
        EshkolMpmKernelSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.iso_pressure_expr = expr;
        EshkolWgslStatus dst = EWGSL_OK;
        sp.iso_stiffness_expr = eshkol_sym_diff(&arena, expr, "J", &dst);
        assert(dst == EWGSL_OK && sp.iso_stiffness_expr != NULL);
        EshkolWgslBuf cb;
        eshkol_wgsl_buf_init(&cb);
        assert(eshkol_emit_mpm_c99(&sp, &cb) == EWGSL_OK);
        assert(strstr(cb.data, "(1.0 / J)") != NULL);
        eshkol_wgsl_buf_free(&cb);
    }

    /* 7. Full multi-law emission across ALL targets (WGSL, SSE1 WGSL, Metal f32+sf64, C99) */
    EshkolMpmKernelSpec sp_f32, sp_sf64;
    assert(eshkol_mpm_spec_from_esk(&arena, kFullEskLaws, EMPM_PREC_F32, &sp_f32) == EWGSL_OK);
    assert(eshkol_mpm_spec_from_esk(&arena, kFullEskLaws, EMPM_PREC_SF64, &sp_sf64) == EWGSL_OK);
    assert(sp_f32.iso_pressure_expr && sp_f32.iso_stiffness_expr && sp_f32.tait_pressure_expr &&
           sp_f32.tait_stiffness_expr && sp_f32.stefan_melt_expr && sp_f32.fourier_alpha_expr &&
           sp_f32.rep_mass_expr);

    EshkolWgslBuf buf;

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_wgsl(&sp_f32, &buf) == EWGSL_OK && buf.len > 10000);
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_wgsl(&sp_sf64, &buf) == EWGSL_OK && strstr(buf.data, "f64_to_f32") != NULL);
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_sse1_wgsl(&sp_f32, &buf) == EWGSL_OK && strstr(buf.data, "0x53534531u") != NULL);
    assert(strstr(buf.data, "workgroup_size(1)") == NULL); /* Zero serial WG(1)! */
    assert(strstr(buf.data, "ss_dir_aux_safe") != NULL);
    assert(strstr(buf.data, "atomicStore(&brick_dir") != NULL);
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_sse1_wgsl(&sp_sf64, &buf) == EWGSL_OK && strstr(buf.data, "mpm_brick_pack") != NULL);
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_metal(&sp_f32, &buf) == EWGSL_OK && strstr(buf.data, "mpm_cell_reduce_p2g") != NULL);
    if (argc >= 4 && strcmp(argv[1], "--emit-metal") == 0) {
        assert(write_text(argv[2], buf.data, buf.len));
    }
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_metal(&sp_sf64, &buf) == EWGSL_OK && strstr(buf.data, "f64_div(px64, m64)") != NULL);
    if (argc >= 4 && strcmp(argv[1], "--emit-metal") == 0) {
        assert(write_text(argv[3], buf.data, buf.len));
    }
    eshkol_wgsl_buf_free(&buf);

    eshkol_wgsl_buf_init(&buf);
    assert(eshkol_emit_mpm_c99(&sp_f32, &buf) == EWGSL_OK && strstr(buf.data, "eshkol_stefan_melt_f64") != NULL);
    eshkol_wgsl_buf_free(&buf);

    /* 7b. Verify complete 14-stage NVIDIA CUDA (.cu, f32 + native FP64) & Vulkan GLSL 450 (f32 + fp64) */
    {
        static const char* kStages[14] = {
            "mpm_aos_to_soa", "mpm_soa_to_aos", "mpm_bin_clear", "mpm_bin_count",
            "mpm_scan_blocks", "mpm_scan_block_sums", "mpm_scan_add_offsets",
            "mpm_bin_scatter_idx", "mpm_cell_sort_idx", "mpm_cell_reduce_p2g",
            "mpm_node_collect_update", "mpm_g2p_svd",
            "mpm_reduce_metrics_stage1", "mpm_reduce_metrics_stage2"
        };
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_cuda(&sp_f32, &buf) == EWGSL_OK);
        for (int i = 0; i < 14; ++i) assert(strstr(buf.data, kStages[i]) != NULL);
        assert(strstr(buf.data, "safe_mats") != NULL);
        eshkol_wgsl_buf_free(&buf);

        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_cuda(&sp_sf64, &buf) == EWGSL_OK);
        for (int i = 0; i < 14; ++i) assert(strstr(buf.data, kStages[i]) != NULL);
        assert(strstr(buf.data, "double m_acc = 0.0") != NULL);
        assert(strstr(buf.data, "double eshkol_iso_pressure(double J, double k_vol)") != NULL);
        assert(strstr(buf.data, "double eshkol_tait_pressure(double j_val, double stiffnessPa, double gamma)") != NULL);
        eshkol_wgsl_buf_free(&buf);

        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_vulkan_glsl(&sp_f32, &buf) == EWGSL_OK && strstr(buf.data, "#version 450") != NULL);
        for (int i = 0; i < 14; ++i) assert(strstr(buf.data, kStages[i]) != NULL);
        assert(strstr(buf.data, "law_params") == NULL);
        assert(strstr(buf.data, "memoryBarrierShared(); barrier();") != NULL);
        eshkol_wgsl_buf_free(&buf);

        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_vulkan_glsl(&sp_sf64, &buf) == EWGSL_OK && strstr(buf.data, "GL_ARB_gpu_shader_fp64") != NULL);
        for (int i = 0; i < 14; ++i) assert(strstr(buf.data, kStages[i]) != NULL);
        assert(strstr(buf.data, "law_params") == NULL);
        assert(strstr(buf.data, "struct Corner { double px; double py; double pz; double m; float t_num; float t_den; float p2; float p3; };") != NULL);
        assert(strstr(buf.data, "double eshkol_iso_pressure(double J, double k_vol)") != NULL);
        assert(strstr(buf.data, "double eshkol_tait_pressure(double j_val, double stiffnessPa, double gamma)") != NULL);
        eshkol_wgsl_buf_free(&buf);
    }

    /* 7c. Verify arena-owned identifier interning never exhausts a static pool (>200 distinct params) */
    for (int idx = 0; idx < 220; ++idx) {
        EshkolSymArena local_a;
        eshkol_sym_arena_init(&local_a);
        char p0[32], p1[32], fn[32], src_buf[160];
        snprintf(p0, sizeof(p0), "id_x_%d", idx);
        snprintf(p1, sizeof(p1), "id_k_%d", idx);
        snprintf(fn, sizeof(fn), "law_%d", idx);
        snprintf(src_buf, sizeof(src_buf), "(define (%s %s %s) (* %s (- %s 1.0)))", fn, p0, p1, p1, p0);
        const char* vs[2] = { p0, p1 };
        EshkolSymNode* n = NULL;
        assert(eshkol_sym_parse_esk_define(&local_a, src_buf, fn, vs, 2, &n) == EWGSL_OK && n != NULL);
        eshkol_sym_arena_free(&local_a);
    }

    /* 7d. Verify ESYM_PARAM fails closed in Vulkan GLSL & CUDA (zero undeclared law_params.*) */
    {
        EshkolSymArena local_a;
        eshkol_sym_arena_init(&local_a);
        EshkolMpmKernelSpec bad_sp;
        memset(&bad_sp, 0, sizeof(bad_sp));
        bad_sp.precision = EMPM_PREC_SF64;
        bad_sp.iso_pressure_expr = eshkol_sym_binop(
            &local_a, ESYM_MUL, eshkol_sym_param(&local_a, "bad_p"), eshkol_sym_var(&local_a, "J")
        );
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_vulkan_glsl(&bad_sp, &buf) == EWGSL_ERR_FORBIDDEN_GPU_OP);
        eshkol_wgsl_buf_free(&buf);
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_cuda(&bad_sp, &buf) == EWGSL_ERR_FORBIDDEN_GPU_OP);
        eshkol_wgsl_buf_free(&buf);
        eshkol_sym_arena_free(&local_a);
    }

    /* 8. Verify C-string Emscripten/WASM entrypoints */
    {
        char* s1 = eshkol_mpm_compile_esk_to_sse1_wgsl_alloc(kFullEskLaws, 1);
        char* s2 = eshkol_mpm_compile_esk_to_metal_alloc(kFullEskLaws, 1);
        assert(s1 != NULL && strstr(s1, "mpm_sse1_cell_reduce_p2g") != NULL);
        assert(s2 != NULL && strstr(s2, "f64_add") != NULL);
        free(s1);
        free(s2);
    }

    /* 9. Hardening negative controls: NULL/empty var_names, shared arena slab
     *    zero-init, lexer error propagation, and >256 AST depth cap fail-closed. */
    {
        EshkolSymArena local_a;
        eshkol_sym_arena_init(&local_a);
        EshkolSymNode* out_n = NULL;

        /* NULL var_names / NULL entry / empty entry in both parsers */
        assert(eshkol_sym_parse_esk_define(&local_a, "(define (f x) x)", "f", NULL, 1, &out_n)
               == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_mp_parse_esk_define(&local_a, "(define (f x) x)", "f", NULL, 1, &out_n)
               == EWGSL_ERR_INVALID_ARG);
        const char* null_v[2] = { "x", NULL };
        assert(eshkol_sym_parse_esk_define(&local_a, "(define (f x y) (+ x y))", "f", null_v, 2, &out_n)
               == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_mp_parse_esk_define(&local_a, "(define (f x y) (+ x y))", "f", null_v, 2, &out_n)
               == EWGSL_ERR_INVALID_ARG);
        const char* empty_v[1] = { "" };
        assert(eshkol_sym_parse_esk_define(&local_a, "(define (f x) x)", "f", empty_v, 1, &out_n)
               == EWGSL_ERR_INVALID_ARG);
        assert(eshkol_mp_parse_esk_define(&local_a, "(define (f x) x)", "f", empty_v, 1, &out_n)
               == EWGSL_ERR_INVALID_ARG);

        /* Shared EshkolSymArena across gpu_law_emitter and multiphysics_emitter:
         * must not read uninitialized slab.nodes[0].name under ASan/UBSan. */
        const char* v_jk[2] = { "J", "k_vol" };
        assert(eshkol_sym_parse_esk_define(
            &local_a, "(define (p J k_vol) (* k_vol (- J 1.0)))", "p", v_jk, 2, &out_n) == EWGSL_OK);
        const char* v_ab[2] = { "a", "b" };
        assert(eshkol_mp_parse_esk_define(
            &local_a, "(define (q a b) (+ a b))", "q", v_ab, 2, &out_n) == EWGSL_OK);

        /* Unterminated string literal lexer error must fail closed in mp_esk_has_define */
        EshkolPressureMgSpec pspec;
        const char* bad_lex_pressure =
            "(define (face-mobility inv_rho_a inv_rho_b) (/ (* 2.0 (* inv_rho_a inv_rho_b)) (+ inv_rho_a inv_rho_b)))\n"
            "(define (helmholtz-diag inv_h2 mob_sum sigma) (+ (* inv_h2 mob_sum) sigma))\n"
            "(define (pressure-flux-step inv_rho_face dp dt inv_h) (* (* dt inv_rho_face) (* dp inv_h)))\n"
            "\"unterminated_string_literal\n";
        assert(eshkol_mp_pressure_spec_from_esk(&local_a, bad_lex_pressure, &pspec) == EWGSL_ERR_INVALID_ARG);

        /* Deep AST (>256 depth) fails closed across C99 / GLSL / sf64 / facilities emitters */
        EshkolSymNode* deep = eshkol_sym_var(&local_a, "J");
        for (int d = 0; d < 300; ++d) {
            deep = eshkol_sym_binop(&local_a, ESYM_ADD, deep, eshkol_sym_const(&local_a, 1.0));
        }
        EshkolMpmKernelSpec deep_mpm;
        memset(&deep_mpm, 0, sizeof(deep_mpm));
        deep_mpm.iso_pressure_expr = deep;
        deep_mpm.iso_stiffness_expr = eshkol_sym_const(&local_a, 1.0);
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_c99(&deep_mpm, &buf) == EWGSL_ERR_INVALID_ARG);
        eshkol_wgsl_buf_free(&buf);
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_mpm_vulkan_glsl(&deep_mpm, &buf) == EWGSL_ERR_INVALID_ARG);
        eshkol_wgsl_buf_free(&buf);
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_sf64_verify_wgsl(deep, NULL, &buf) == EWGSL_ERR_INVALID_ARG);
        eshkol_wgsl_buf_free(&buf);

        EshkolFacilitiesSpec deep_fac;
        assert(eshkol_fac_spec_from_esk(&local_a, NULL, &deep_fac) == EWGSL_OK);
        deep_fac.fvm_ideal_p_expr = deep;
        eshkol_wgsl_buf_init(&buf);
        assert(eshkol_emit_facilities_c99(&deep_fac, &buf) == EWGSL_ERR_INVALID_ARG);
        eshkol_wgsl_buf_free(&buf);

        eshkol_sym_arena_free(&local_a);
    }

    eshkol_sym_arena_free(&arena);
    printf("PASS: Eshkol v1.4.0 GPU law emitter verified (WGSL f32/sf64 + SSE1 + Metal f32/sf64 + C99)\n");
    return 0;
}
