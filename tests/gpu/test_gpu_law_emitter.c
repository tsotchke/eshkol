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

    /* 8. Verify C-string Emscripten/WASM entrypoints */
    {
        char* s1 = eshkol_mpm_compile_esk_to_sse1_wgsl_alloc(kFullEskLaws, 1);
        char* s2 = eshkol_mpm_compile_esk_to_metal_alloc(kFullEskLaws, 1);
        assert(s1 != NULL && strstr(s1, "mpm_sse1_cell_reduce_p2g") != NULL);
        assert(s2 != NULL && strstr(s2, "f64_add") != NULL);
        free(s1);
        free(s2);
    }

    eshkol_sym_arena_free(&arena);
    printf("PASS: Eshkol v1.4.0 GPU law emitter verified (WGSL f32/sf64 + SSE1 + Metal f32/sf64 + C99)\n");
    return 0;
}
