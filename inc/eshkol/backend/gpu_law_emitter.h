/**
 * @file eshkol_mpm_emitter.h
 * @brief Multi-target Eshkol Law-Kernel MLS-MPM emitter built on Colin's
 *        zero-LLVM C99 `wgsl_emitter.h` (`fc771717d`).
 *
 * Parses pure Eshkol constitutive-law definitions from `.esk` source into
 * `EshkolSymArena`, runs fail-closed GPU validation & symbolic AD
 * (`eshkol_sym_diff`), and emits synchronized zero-CAS SoA MLS-MPM kernels for:
 *   1. WebGPU WGSL (`f32` fast tier + Eshkol 53-bit IEEE-754 `sf64` exact tier)
 *   2. Apple Metal Shading Language (MSL 3.0)
 *   3. Portable `-std=c99 -ffp-contract=off` FP64/FP32 CPU reference & MMS
 */

#ifndef ESHKOL_BACKEND_GPU_LAW_EMITTER_H
#define ESHKOL_BACKEND_GPU_LAW_EMITTER_H

#include "eshkol/backend/wgsl_emitter.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EMPM_PREC_F32 = 0,   /* Fast native f32 compute shaders */
    EMPM_PREC_SF64 = 1   /* Exact Eshkol vec2<u32> IEEE-754 binary64 accumulation */
} EshkolMpmPrecision;

typedef struct EshkolMpmKernelSpec {
    EshkolMpmPrecision precision;
    uint32_t workgroup_size_1d;   /* Default: 64 */
    uint32_t max_cell_sort_len;   /* Default: 256 (shell-sort fallback above) */
    int enable_cell_sort;         /* 1 = bitwise deterministic ascending pidx sort */
    const EshkolSymNode* iso_pressure_expr; /* P_iso(J, k_vol) parsed from .esk */
    const EshkolSymNode* iso_stiffness_expr;/* K_iso(J, k_vol) = dP/dJ */
    const EshkolSymNode* tait_pressure_expr;/* Tait EOS P(j_val, stiffnessPa, gamma) */
    const EshkolSymNode* tait_stiffness_expr;/* dP_tait/dj_val via symbolic AD */
    const EshkolSymNode* stefan_melt_expr;  /* melt_f(h_spec, h_sol, dh_fus) */
    const EshkolSymNode* fourier_alpha_expr;/* alpha(k_th, rho0, cp_mat, dt, dx_min) */
    const EshkolSymNode* rep_mass_expr;     /* m_eff(mass_phys, rep_count) */
} EshkolMpmKernelSpec;

/* Parse a pure Eshkol `(define (fn_name p0 p1 ...) body)` from `.esk` source
 * into `arena`. Supports `+ - * / expt sqrt sin cos exp log abs min max` and
 * `let*` / unary `-`. Variables in `var_names[0..var_count-1]` become ESYM_VAR;
 * other parameters become ESYM_PARAM. Rejects closures/alloc/recursion fail-closed. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_sym_parse_esk_define(
    EshkolSymArena* arena,
    const char* esk_source,
    const char* define_name,
    const char* const* var_names,
    size_t var_count,
    EshkolSymNode** out_expr
);

/* Populate default MPM spec by parsing constitutive laws from `esk_source`
 * (or building canonical Neo-Hookean + Tait laws if `esk_source == NULL`). */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_mpm_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolMpmPrecision precision,
    EshkolMpmKernelSpec* out_spec
);

/* Emit complete zero-CAS SoA MLS-MPM WebGPU WGSL shader module
 * (<= 6/8 storage bindings per pass, <= 16 KiB SRAM, 0 CAS spin loops). */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_wgsl(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit standalone 0-ULP IEEE-754 sf64 WGSL constitutive-law & exact reduction
 * verification shader using Eshkol v1.4.0's `vec2<u32>` softfloat algorithms. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_sf64_verify_wgsl(
    const EshkolSymNode* expr,
    const EshkolSymNode* deriv_expr,
    EshkolWgslBuf* out
);

/* Emit complete zero-CAS SoA MLS-MPM Apple Metal Shading Language (MSL 3.0)
 * shader module from the identical Eshkol law spec. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_metal(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit portable C99 (`-ffp-contract=off`) constitutive-law & reference SoA
 * MPM kernel header compiled directly into native/MMS/parity test binaries. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_c99(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit complete zero-CAS SoA MLS-MPM NVIDIA CUDA (`.cu`) kernels with native
 * hardware IEEE-754 binary64 (`double`) accumulation when precision == SF64. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_cuda(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit complete zero-CAS SoA MLS-MPM Vulkan GLSL 450 (`#version 450`, SPIR-V)
 * compute shader modules with native `GL_ARB_gpu_shader_fp64` when precision == SF64. */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_vulkan_glsl(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit canonical ADR-0003 SSE1/SST1-native zero-CAS SoA MLS-MPM + Sparse-Brick
 * Marching-Cubes Atlas WGSL module (consumes schroederSpatialDirectoryGpu's
 * single-buffer `0x53534531`/`0x53535431` directory directly; <= 5/8 storage bufs). */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_mpm_sse1_wgsl(
    const EshkolMpmKernelSpec* spec,
    EshkolWgslBuf* out
);

/* Emit complete WebGPU WGSL visual shader module (compute + render + exact AD
 * + pure-Eshkol shading functions) directly from a `.esk` source file.
 * Supported visual_id values: "ad_gradient_landscape", "wave_interference",
 * "orbital_nbody", "lorenz_attractor". */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_visual_wgsl_from_esk(
    const char* visual_id,
    const char* esk_source,
    const char* esk_rel_path,
    const char* esk_sha256,
    EshkolWgslBuf* out
);

/* Emscripten/WASM convenience entrypoint for in-browser live Eshkol -> WGSL
 * visual compilation (caller frees returned string with free()). */
ESHKOL_WGSL_API char* eshkol_visual_compile_esk_to_wgsl_alloc(
    const char* visual_id,
    const char* esk_source
);

/* Emscripten/WASM convenience C-string entrypoints (caller frees with free()). */
ESHKOL_WGSL_API char* eshkol_mpm_compile_esk_to_wgsl_alloc(const char* esk_source, int use_sf64);
ESHKOL_WGSL_API char* eshkol_mpm_compile_esk_to_sse1_wgsl_alloc(const char* esk_source, int use_sf64);
ESHKOL_WGSL_API char* eshkol_mpm_compile_esk_to_metal_alloc(const char* esk_source, int use_sf64);
ESHKOL_WGSL_API char* eshkol_mpm_compile_esk_to_cuda_alloc(const char* esk_source, int use_sf64);
ESHKOL_WGSL_API char* eshkol_mpm_compile_esk_to_vulkan_glsl_alloc(const char* esk_source, int use_sf64);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_BACKEND_GPU_LAW_EMITTER_H */
