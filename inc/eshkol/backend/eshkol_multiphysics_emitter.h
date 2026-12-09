/**
 * @file eshkol_multiphysics_emitter.h
 * @brief Zero-LLVM C99 Multiphysics Law-Kernel Emitter built on `wgsl_emitter.h`.
 *
 * Parses pure Eshkol constitutive & PDE law definitions from `.esk` sources into
 * `EshkolSymArena`, runs fail-closed GPU validation & symbolic automatic
 * differentiation (`eshkol_sym_diff`), and emits WebGPU WGSL compute modules
 * and portable `-std=c99 -ffp-contract=off` reference kernels for all 5 Step-5
 * multiphysics solvers:
 *   1. Scalar Pressure-Space Geometric Multigrid PCG (`pressure_mg_pcg.esk`)
 *   2. Unified IPC-PPF Contact Solver (`ipc_ppf_contact.esk`, zero CAS loops)
 *   3. DEC Maxwell / MHD + 3D FFT Biot-Savart (`dec_maxwell_mhd.esk`)
 *   4. 9-Limb 288-Bit Exact Ledger Workgroup Tree-Reduction (`exact_ledger_tree.esk`)
 *   5. Dirac-KS & SCF Plane-Wave DFT XC / Pseudopotential laws (`dirac_ks_scf_dft.esk`)
 */

#ifndef ULG_CORE_ESHKOL_MULTIPHYSICS_EMITTER_H
#define ULG_CORE_ESHKOL_MULTIPHYSICS_EMITTER_H

#include "eshkol/backend/wgsl_emitter.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Spec Structures Parsed from Pure Eshkol (.esk) Sources
 * ========================================================================== */

typedef struct EshkolPressureMgSpec {
    uint32_t workgroup_size_1d;           /* Default: 64 */
    uint32_t workgroup_dim_3d;            /* Default: 4 -> (4,4,4) = 64 */
    const EshkolSymNode* face_mobility_expr;   /* face-mobility(inv_rho_a, inv_rho_b) */
    const EshkolSymNode* helmholtz_diag_expr;  /* helmholtz-diag(inv_h2, mob_sum, sigma) */
    const EshkolSymNode* flux_step_expr;       /* pressure-flux-step(inv_rho_face, dp, dt, inv_h) */
    const EshkolSymNode* mms_pressure_expr;    /* mms-analytic-pressure(x, y, z) */
    const EshkolSymNode* mms_rhs_expr;         /* mms-analytic-rhs(x, y, z) */
} EshkolPressureMgSpec;

typedef struct EshkolIpcContactSpec {
    uint32_t workgroup_size_1d;           /* Default: 64 */
    const EshkolSymNode* barrier_expr;         /* b(d, d_hat) parsed from .esk */
    const EshkolSymNode* barrier_d1_expr;      /* b'(d, d_hat) via eshkol_sym_diff */
    const EshkolSymNode* barrier_d2_expr;      /* b''(d, d_hat) via 2nd eshkol_sym_diff */
    const EshkolSymNode* implicit_denom_expr;  /* ipc-implicit-step-denom(dt, kappa, hess, w_nn) */
    const EshkolSymNode* restitution_expr;     /* delassus-restitution-impulse(vn, restitution, w_nn) */
} EshkolIpcContactSpec;

typedef struct EshkolDecMaxwellSpec {
    uint32_t workgroup_size_1d;           /* Default: 64 */
    uint32_t workgroup_dim_3d;            /* Default: 4 -> (4,4,4) = 64 */
    const EshkolSymNode* hodge_dual_h_expr;    /* hodge-dual-h(b_val, inv_mu0, mu_r) */
    const EshkolSymNode* faraday_expr;         /* faraday-edge-update(b_old, dt, curl_e) */
    const EshkolSymNode* ampere_expr;          /* ampere-face-update(e_old, dt, inv_eps, curl_h, j_curr) */
    const EshkolSymNode* biot_savart_g_expr;   /* biot-savart-greens(mu0, k2) */
    const EshkolSymNode* maxwell_mag_p_expr;   /* maxwell-magnetic-pressure(b2, inv_mu0) */
    const EshkolSymNode* harmonic_sigma_expr;  /* harmonic-face-sigma(sigma_a, sigma_b) */
} EshkolDecMaxwellSpec;

typedef struct EshkolExactLedgerSpec {
    uint32_t word_count;                  /* Canonical: 9 limbs (288-bit signed) */
    int32_t quantum_exponent;             /* Canonical: -149 (exact IEEE-754 f32 ULP) */
    uint32_t workgroup_size_1d;           /* Canonical: 64 */
    const EshkolSymNode* drift_expr;           /* ledger-conservation-drift(total_after, total_before) */
} EshkolExactLedgerSpec;

typedef struct EshkolDiracDftSpec {
    const EshkolSymNode* slater_ex_expr;       /* eps_x(rs) */
    const EshkolSymNode* slater_ex_drs_expr;   /* d(eps_x)/drs via eshkol_sym_diff */
    const EshkolSymNode* pz81_hi_expr;         /* eps_c(rs >= 1) */
    const EshkolSymNode* pz81_hi_drs_expr;     /* d(eps_c)/drs (rs >= 1) via eshkol_sym_diff */
    const EshkolSymNode* pz81_lo_expr;         /* eps_c(rs < 1) */
    const EshkolSymNode* pz81_lo_drs_expr;     /* d(eps_c)/drs (rs < 1) via eshkol_sym_diff */
    const EshkolSymNode* dirac_h1s_expr;       /* dirac-hydrogen-1s(Z, c_light) */
    const EshkolSymNode* local_pp_expr;        /* local-pseudopotential-g(Zv, omega, g2, rc) */
} EshkolDiracDftSpec;

/* ============================================================================
 * Fail-Closed Pure Eshkol (.esk) Parser -> EshkolSymArena
 * ========================================================================== */

ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_parse_esk_define(
    EshkolSymArena* arena,
    const char* esk_source,
    const char* define_name,
    const char* const* var_names,
    size_t var_count,
    EshkolSymNode** out_expr
);

/* Spec constructors (NULL esk_source builds canonical default laws) */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_pressure_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolPressureMgSpec* out_spec
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_ipc_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolIpcContactSpec* out_spec
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_dec_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolDecMaxwellSpec* out_spec
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_ledger_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolExactLedgerSpec* out_spec
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_mp_dirac_dft_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolDiracDftSpec* out_spec
);

/* ============================================================================
 * Multi-Target Code Emitters (WebGPU WGSL + Portable C99 FP64 Reference)
 * ========================================================================== */

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_pressure_mg_pcg_wgsl(
    const EshkolPressureMgSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_ipc_ppf_contact_wgsl(
    const EshkolIpcContactSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_dec_maxwell_mhd_wgsl(
    const EshkolDecMaxwellSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_exact_ledger_tree_wgsl(
    const EshkolExactLedgerSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_exact_ledger_c99(
    const EshkolExactLedgerSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_multiphysics_c99(
    const EshkolPressureMgSpec* pressure_spec,
    const EshkolIpcContactSpec* ipc_spec,
    const EshkolDecMaxwellSpec* dec_spec,
    const EshkolDiracDftSpec* dft_spec,
    EshkolWgslBuf* out
);

/* Convenience heap-allocated C-string entrypoints (caller frees with free()). */
ESHKOL_WGSL_API char* eshkol_mp_compile_pressure_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_mp_compile_ipc_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_mp_compile_dec_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_mp_compile_ledger_wgsl_alloc(const char* esk_source);

#ifdef __cplusplus
}
#endif

#endif /* ULG_CORE_ESHKOL_MULTIPHYSICS_EMITTER_H */
