/**
 * @file eshkol_facilities_emitter.h
 * @brief ULG 2.0 Phase 2 — Zero-LLVM C99 Emitter for the 4 Remaining Facility
 *        Operators & Phase-Segregated Helmholtz Free-Energy EOS Closure.
 *
 * Parses `facilities_laws.esk` into `EshkolSymArena`, performs fail-closed GPU
 * validation and automatic symbolic differentiation (`eshkol_sym_diff`) of
 * Helmholtz free energy `F(V, T, X)` wrt `V`, `T`, `X`, and emits WebGPU WGSL
 * (`@workgroup_size(64)` — ZERO `@workgroup_size(1)`) + portable `-std=c99
 * -ffp-contract=off` FP64 reference kernels for:
 *   1. Compressible Multiphase FVM (HLLC Riemann + MUSCL-Hancock van Leer TVD)
 *   2. 6-Group Discrete-Ordinates (S_N / P1) Neutronics + 6 Delayed Precursors
 *   3. Stiff Chemical Kinetics (Rosenbrock-2 + exact analytical Jacobian)
 *   4. Relativistic Accelerator Optics (Vay / Boris symplectic Lorentz pusher)
 *   5. Phase-Segregated Helmholtz Free-Energy EOS F(V, T, X) + C^1 cavitation
 */

#ifndef ULG_CORE_ESHKOL_FACILITIES_EMITTER_H
#define ULG_CORE_ESHKOL_FACILITIES_EMITTER_H

#if defined(__has_include)
#  if __has_include("eshkol/backend/eshkol_multiphysics_emitter.h")
#    include "eshkol/backend/eshkol_multiphysics_emitter.h"
#  else
#    include "eshkol_multiphysics_emitter.h"
#  endif
#else
#  include "eshkol_multiphysics_emitter.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EshkolFacilitiesSpec {
    uint32_t workgroup_size_1d; /* Canonical: 64 */
    /* 1. Compressible Multiphase FVM */
    const EshkolSymNode* fvm_ideal_p_expr;      /* fvm-ideal-pressure(rho, e_int, gamma) */
    const EshkolSymNode* fvm_sound_c_expr;      /* fvm-sound-speed(gamma, p, rho) */
    const EshkolSymNode* fvm_vanleer_expr;      /* fvm-vanleer-limiter(r) */
    const EshkolSymNode* fvm_hllc_sstar_expr;   /* fvm-hllc-sstar(p_l, p_r, rho_l, rho_r, u_l, u_r, s_l, s_r) */
    /* 2. 6-Group Neutronics */
    const EshkolSymNode* nuc_fiss_src_expr;     /* neutronics-fission-source(nu_sigf_g, phi_g, chi_g) */
    const EshkolSymNode* nuc_prec_decay_expr;   /* neutronics-precursor-decay(c_old, dt, lam_i, beta_i, fission_rate) */
    const EshkolSymNode* nuc_keff_upd_expr;     /* neutronics-keff-update(k_old, fiss_new, fiss_old) */
    /* 3. Stiff Chemical Kinetics */
    const EshkolSymNode* chem_arrhenius_expr;   /* arrhenius-rate(A_pre, T, b_exp, Ea_R) */
    const EshkolSymNode* chem_ros2_gamma_expr;  /* rosenbrock2-gamma(unit_one) */
    /* 4. Relativistic Accelerator Optics */
    const EshkolSymNode* accel_gamma_expr;      /* relativistic-gamma(u2, inv_c2) */
    const EshkolSymNode* accel_kick_expr;       /* lorentz-kick-half(u_in, q_over_m, dt, e_field) */
    /* 5. Phase-Segregated Helmholtz Free-Energy EOS F(V, T, X) + Symbolic AD */
    const EshkolSymNode* helmholtz_F_expr;      /* F(V, T, X, R_g, c_v, T_ref, a0, a1, b0, b1, w_mix) */
    const EshkolSymNode* helmholtz_P_expr;      /* P = -(dF/dV)_{T,X} via eshkol_sym_diff */
    const EshkolSymNode* helmholtz_S_expr;      /* S = -(dF/dT)_{V,X} via eshkol_sym_diff */
    const EshkolSymNode* helmholtz_muX_expr;    /* mu_X = (dF/dX)_{V,T} via eshkol_sym_diff */
    const EshkolSymNode* helmholtz_dPdV_expr;   /* (dP/dV)_{T,X} = -(d^2 F / dV^2) via eshkol_sym_diff */
    const EshkolSymNode* helmholtz_dPdT_expr;   /* (dP/dT)_{V,X} = -(d^2 F / dTdV) via eshkol_sym_diff */
    const EshkolSymNode* helmholtz_dSdV_expr;   /* (dS/dV)_{T,X} = -(d^2 F / dVdT) via eshkol_sym_diff */
} EshkolFacilitiesSpec;

/* Parse all facility + Helmholtz laws from `.esk` (NULL uses canonical defaults) */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_fac_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolFacilitiesSpec* out_spec
);

/* WGSL emitters (ALL @workgroup_size(64), ZERO @workgroup_size(1), <= 7 storage buffers/stage) */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_fvm_hllc_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_neutronics_6group_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_stiff_chem_rosenbrock_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_accel_vay_boris_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_helmholtz_phase_eos_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

/* Portable C99 (-ffp-contract=off) FP64 reference header emitter */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_emit_facilities_c99(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
);

/* Convenience heap-allocated string entrypoints (caller frees with free()) */
ESHKOL_WGSL_API char* eshkol_fac_compile_fvm_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_fac_compile_neutronics_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_fac_compile_chem_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_fac_compile_accel_wgsl_alloc(const char* esk_source);
ESHKOL_WGSL_API char* eshkol_fac_compile_helmholtz_wgsl_alloc(const char* esk_source);

#ifdef __cplusplus
}
#endif

#endif /* ULG_CORE_ESHKOL_FACILITIES_EMITTER_H */
