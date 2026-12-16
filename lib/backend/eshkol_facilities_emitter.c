/**
 * @file eshkol_facilities_emitter.c
 * @brief ULG 2.0 Phase 2 — Zero-LLVM C99 Emitter for the 4 Remaining Facility
 *        Operators & Phase-Segregated Helmholtz Free-Energy EOS Closure.
 *
 * Emits verified WebGPU WGSL (@workgroup_size(64) — ZERO @workgroup_size(1),
 * <= 7 storage buffers/stage Apple Metal safe) and portable C99
 * (`-std=c99 -ffp-contract=off`) FP64 reference code directly from
 * `ulg-core/operators/facilities_laws.esk` with Eshkol symbolic AD.
 */

#if defined(__has_include)
#  if __has_include("eshkol/backend/eshkol_facilities_emitter.h")
#    include "eshkol/backend/eshkol_facilities_emitter.h"
#  else
#    include "eshkol_facilities_emitter.h"
#  endif
#else
#  include "eshkol_facilities_emitter.h"
#endif

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Overflow-Safe Buffer Helpers
 * ========================================================================== */

static int fac_buf_reserve(EshkolWgslBuf* buf, size_t extra) {
    if (!buf || buf->oom) return 0;
    if (extra > SIZE_MAX - buf->len - 1u) {
        buf->oom = 1;
        return 0;
    }
    size_t needed = buf->len + extra + 1u;
    if (needed <= buf->cap) return 1;
    size_t next_cap = buf->cap ? buf->cap : 4096u;
    while (next_cap < needed) {
        if (next_cap > SIZE_MAX / 2u) { next_cap = needed; break; }
        next_cap *= 2u;
    }
    char* next = (char*)realloc(buf->data, next_cap);
    if (!next) { buf->oom = 1; return 0; }
    buf->data = next;
    buf->cap = next_cap;
    return 1;
}

static void fac_cat(EshkolWgslBuf* buf, const char* s) {
    if (!s) return;
    size_t n = strlen(s);
    if (!fac_buf_reserve(buf, n)) return;
    memcpy(buf->data + buf->len, s, n);
    buf->len += n;
    buf->data[buf->len] = '\0';
}

#define FAC_EMIT_MAX_DEPTH 256

static void fac_fmt(EshkolWgslBuf* buf, const char* fmt, ...) {
    if (!buf || buf->oom) return;
    va_list ap;
    va_start(ap, fmt);
    va_list ap_copy;
    va_copy(ap_copy, ap);
    int needed = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (needed < 0) { buf->oom = 1; va_end(ap_copy); return; }
    if (!fac_buf_reserve(buf, (size_t)needed)) { va_end(ap_copy); return; }
    int written = vsnprintf(buf->data + buf->len, (size_t)needed + 1u, fmt, ap_copy);
    va_end(ap_copy);
    if (written < 0) { buf->oom = 1; return; }
    buf->len += (size_t)needed;
}

static EshkolWgslStatus fac_emit_c99_expr_depth(const EshkolSymNode* expr, EshkolWgslBuf* out, int depth) {
    if (!expr || !out) return EWGSL_ERR_NULL;
    if (depth > FAC_EMIT_MAX_DEPTH) return EWGSL_ERR_INVALID_ARG;
    switch (expr->op) {
    case ESYM_CONST: {
        if (!isfinite(expr->const_val)) return EWGSL_ERR_NON_FINITE_CONST;
        char tmp[64];
        snprintf(tmp, sizeof(tmp), "%.17g", expr->const_val);
        fac_cat(out, tmp);
        if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E')) fac_cat(out, ".0");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_VAR:
    case ESYM_PARAM:
        if (!expr->name || !expr->name[0]) return EWGSL_ERR_INVALID_ARG;
        fac_cat(out, expr->name);
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    case ESYM_NEG: {
        fac_cat(out, "(-(");
        EshkolWgslStatus s = fac_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, "))");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        const char* sym = expr->op == ESYM_ADD ? " + "
                        : expr->op == ESYM_SUB ? " - "
                        : expr->op == ESYM_MUL ? " * " : " / ";
        fac_cat(out, "(");
        EshkolWgslStatus s = fac_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, sym);
        s = fac_emit_c99_expr_depth(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    case ESYM_POW:
    case ESYM_MIN:
    case ESYM_MAX: {
        const char* fn = expr->op == ESYM_POW ? "pow("
                       : expr->op == ESYM_MIN ? "fmin(" : "fmax(";
        fac_cat(out, fn);
        EshkolWgslStatus s = fac_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, ", ");
        s = fac_emit_c99_expr_depth(expr->right, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, ")");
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
        fac_cat(out, fn);
        EshkolWgslStatus s = fac_emit_c99_expr_depth(expr->left, out, depth + 1);
        if (s != EWGSL_OK) return s;
        fac_cat(out, ")");
        return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
    }
    default:
        return EWGSL_ERR_FORBIDDEN_GPU_OP;
    }
}

static EshkolWgslStatus fac_emit_c99_expr(const EshkolSymNode* expr, EshkolWgslBuf* out) {
    return fac_emit_c99_expr_depth(expr, out, 0);
}

/* ============================================================================
 * Default Pure-Eshkol Laws + Fail-Closed Spec Parser with Symbolic AD
 * ========================================================================== */

static const char* DEFAULT_FACILITIES_ESK =
    "(define (fvm-ideal-pressure rho e_int gamma) (* (- gamma 1.0) (* rho e_int)))\n"
    "(define (fvm-sound-speed gamma p rho) (sqrt (/ (* gamma p) rho)))\n"
    "(define (fvm-vanleer-limiter r) (/ (* 2.0 (max r 0.0)) (+ 1.0 (max r 0.0))))\n"
    "(define (fvm-hllc-sstar p_l p_r rho_l rho_r u_l u_r s_l s_r)\n"
    "  (/ (+ (- p_r p_l) (- (* (* rho_l u_l) (- s_l u_l)) (* (* rho_r u_r) (- s_r u_r))))\n"
    "     (- (* rho_l (- s_l u_l)) (* rho_r (- s_r u_r)))))\n"
    "(define (neutronics-fission-source nu_sigf_g phi_g chi_g) (* chi_g (* nu_sigf_g phi_g)))\n"
    "(define (neutronics-precursor-decay c_old dt lam_i beta_i fission_rate)\n"
    "  (/ (+ c_old (* (* dt beta_i) fission_rate)) (+ 1.0 (* dt lam_i))))\n"
    "(define (neutronics-keff-update k_old fiss_new fiss_old) (* k_old (/ fiss_new fiss_old)))\n"
    "(define (arrhenius-rate A_pre T b_exp Ea_R) (* (* A_pre (expt T b_exp)) (exp (/ (- Ea_R) T))))\n"
    "(define (rosenbrock2-gamma unit_one) (* (- 1.0 (* 0.5 (sqrt 2.0))) unit_one))\n"
    "(define (relativistic-gamma u2 inv_c2) (sqrt (+ 1.0 (* u2 inv_c2))))\n"
    "(define (lorentz-kick-half u_in q_over_m dt e_field) (+ u_in (* (* (* 0.5 dt) q_over_m) e_field)))\n"
    "(define (helmholtz-free-energy V T X R_g c_v T_ref a0 a1 b0 b1 w_mix)\n"
    "  (+ (- (* (- R_g) (* T (log (- V (+ b0 (* b1 X)))))) (/ (+ a0 (* a1 X)) V))\n"
    "     (* (- c_v) (* T (log (/ T T_ref))))\n"
    "     (* (* R_g T) (+ (* X (log X)) (* (- 1.0 X) (log (- 1.0 X)))))\n"
    "     (* w_mix (* X (- 1.0 X)))))\n";

EshkolWgslStatus eshkol_fac_spec_from_esk(
    EshkolSymArena* arena,
    const char* esk_source,
    EshkolFacilitiesSpec* out_spec
) {
    if (!arena || !out_spec) return EWGSL_ERR_INVALID_ARG;
    memset(out_spec, 0, sizeof(*out_spec));
    out_spec->workgroup_size_1d = 64u;
    const char* src = esk_source ? esk_source : DEFAULT_FACILITIES_ESK;

    EshkolSymNode* n = NULL;
    EshkolWgslStatus st;

    const char* v_fvm_p[3]   = { "rho", "e_int", "gamma" };
    const char* v_fvm_c[3]   = { "gamma", "p", "rho" };
    const char* v_fvm_vl[1]  = { "r" };
    const char* v_fvm_ss[8]  = { "p_l", "p_r", "rho_l", "rho_r", "u_l", "u_r", "s_l", "s_r" };
    const char* v_nuc_fs[3]  = { "nu_sigf_g", "phi_g", "chi_g" };
    const char* v_nuc_pr[5]  = { "c_old", "dt", "lam_i", "beta_i", "fission_rate" };
    const char* v_nuc_ke[3]  = { "k_old", "fiss_new", "fiss_old" };
    const char* v_arr[4]     = { "A_pre", "T", "b_exp", "Ea_R" };
    const char* v_rosg[1]    = { "unit_one" };
    const char* v_gam[2]     = { "u2", "inv_c2" };
    const char* v_kick[4]    = { "u_in", "q_over_m", "dt", "e_field" };
    const char* v_hel[11]    = { "V", "T", "X", "R_g", "c_v", "T_ref", "a0", "a1", "b0", "b1", "w_mix" };

    st = eshkol_mp_parse_esk_define(arena, src, "fvm-ideal-pressure", v_fvm_p, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->fvm_ideal_p_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "fvm-sound-speed", v_fvm_c, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->fvm_sound_c_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "fvm-vanleer-limiter", v_fvm_vl, 1, &n);
    if (st != EWGSL_OK) return st;
    out_spec->fvm_vanleer_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "fvm-hllc-sstar", v_fvm_ss, 8, &n);
    if (st != EWGSL_OK) return st;
    out_spec->fvm_hllc_sstar_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "neutronics-fission-source", v_nuc_fs, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->nuc_fiss_src_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "neutronics-precursor-decay", v_nuc_pr, 5, &n);
    if (st != EWGSL_OK) return st;
    out_spec->nuc_prec_decay_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "neutronics-keff-update", v_nuc_ke, 3, &n);
    if (st != EWGSL_OK) return st;
    out_spec->nuc_keff_upd_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "arrhenius-rate", v_arr, 4, &n);
    if (st != EWGSL_OK) return st;
    out_spec->chem_arrhenius_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "rosenbrock2-gamma", v_rosg, 1, &n);
    if (st != EWGSL_OK) return st;
    out_spec->chem_ros2_gamma_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "relativistic-gamma", v_gam, 2, &n);
    if (st != EWGSL_OK) return st;
    out_spec->accel_gamma_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "lorentz-kick-half", v_kick, 4, &n);
    if (st != EWGSL_OK) return st;
    out_spec->accel_kick_expr = n;

    st = eshkol_mp_parse_esk_define(arena, src, "helmholtz-free-energy", v_hel, 11, &n);
    if (st != EWGSL_OK) return st;
    out_spec->helmholtz_F_expr = n;

    /* Automatic Symbolic Differentiation of Helmholtz Free Energy F(V, T, X) */
    EshkolSymNode* dFdV = eshkol_sym_diff(arena, n, "V", &st);
    if (st != EWGSL_OK || !dFdV) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* P_node = eshkol_sym_simplify(arena, eshkol_sym_unop(arena, ESYM_NEG, dFdV));
    if (!P_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_P_expr = P_node;

    EshkolSymNode* dFdT = eshkol_sym_diff(arena, n, "T", &st);
    if (st != EWGSL_OK || !dFdT) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* S_node = eshkol_sym_simplify(arena, eshkol_sym_unop(arena, ESYM_NEG, dFdT));
    if (!S_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_S_expr = S_node;

    EshkolSymNode* dFdX = eshkol_sym_diff(arena, n, "X", &st);
    if (st != EWGSL_OK || !dFdX) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* muX_node = eshkol_sym_simplify(arena, dFdX);
    if (!muX_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_muX_expr = muX_node;

    EshkolSymNode* dPdV = eshkol_sym_diff(arena, P_node, "V", &st);
    if (st != EWGSL_OK || !dPdV) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* dPdV_node = eshkol_sym_simplify(arena, dPdV);
    if (!dPdV_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_dPdV_expr = dPdV_node;

    EshkolSymNode* dPdT = eshkol_sym_diff(arena, P_node, "T", &st);
    if (st != EWGSL_OK || !dPdT) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* dPdT_node = eshkol_sym_simplify(arena, dPdT);
    if (!dPdT_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_dPdT_expr = dPdT_node;

    EshkolSymNode* dSdV = eshkol_sym_diff(arena, S_node, "V", &st);
    if (st != EWGSL_OK || !dSdV) return st != EWGSL_OK ? st : EWGSL_ERR_UNSUPPORTED_DIFF;
    EshkolSymNode* dSdV_node = eshkol_sym_simplify(arena, dSdV);
    if (!dSdV_node) return EWGSL_ERR_ALLOC;
    out_spec->helmholtz_dSdV_expr = dSdV_node;

    return EWGSL_OK;
}

/* ============================================================================
 * 1. Compressible Multiphase FVM WGSL Emitter (HLLC + MUSCL-Hancock TVD)
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_fvm_hllc_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->fvm_ideal_p_expr || !spec->fvm_sound_c_expr ||
        !spec->fvm_vanleer_expr || !spec->fvm_hllc_sstar_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    EshkolWgslStatus st;

    fac_cat(out,
        "// Auto-emitted by eshkol_facilities_emitter.c from facilities_laws.esk\n"
        "// Compressible Multiphase FVM: HLLC Riemann + MUSCL-Hancock TVD + Positivity\n"
        "// Zero single-thread workgroups; Apple Metal <= 7 storage buffers/stage.\n\n"
        "struct FvmParams {\n"
        "  n_cells: u32,\n"
        "  num_groups: u32,\n"
        "  bc_mode: u32,\n"
        "  pad0: u32,\n"
        "  dt: f32,\n"
        "  dx: f32,\n"
        "  gamma: f32,\n"
        "  rho_floor: f32,\n"
        "  p_floor: f32,\n"
        "  pad1: f32,\n"
        "  pad2: f32,\n"
        "  pad3: f32,\n"
        "};\n\n"
        "fn eshkol_fvm_ideal_pressure(rho: f32, e_int: f32, gamma: f32) -> f32 {\n  return "
    );
    st = eshkol_wgsl_emit_expr(spec->fvm_ideal_p_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_fvm_sound_speed(gamma: f32, p: f32, rho: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->fvm_sound_c_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_fvm_vanleer(r: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->fvm_vanleer_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_fvm_hllc_sstar(p_l: f32, p_r: f32, rho_l: f32, rho_r: f32, u_l: f32, u_r: f32, s_l: f32, s_r: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->fvm_hllc_sstar_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\n");

    fac_fmt(out,
        "// === MODULE: fvm_hllc_muscl ===\n"
        "@group(0) @binding(0) var<uniform> fp: FvmParams;\n"
        "@group(0) @binding(1) var<storage, read> u_in: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> u_out: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> flux_partials: array<vec4<f32>>;\n\n"
        "fn clamp_idx(i: i32, n: i32) -> u32 {\n"
        "  if (fp.bc_mode == 1u) {\n"
        "    var k = i %% n;\n"
        "    if (k < 0) { k = k + n; }\n"
        "    return u32(k);\n"
        "  }\n"
        "  return u32(clamp(i, 0, n - 1));\n"
        "}\n\n"
        "fn cons_pressure(U: vec4<f32>) -> f32 {\n"
        "  if (!(U.x > fp.rho_floor)) { return -1.0; }\n"
        "  let u = U.y / U.x;\n"
        "  let eint = U.z - 0.5 * U.x * u * u;\n"
        "  return (fp.gamma - 1.0) * eint;\n"
        "}\n\n"
        "fn cons_to_prim(U: vec4<f32>) -> vec4<f32> {\n"
        "  let rho = max(U.x, fp.rho_floor);\n"
        "  let u = U.y / rho;\n"
        "  let e_int = max((U.z - 0.5 * rho * u * u) / rho, fp.p_floor / max(1e-6, (fp.gamma - 1.0) * rho));\n"
        "  let p = max(eshkol_fvm_ideal_pressure(rho, e_int, fp.gamma), fp.p_floor);\n"
        "  let alpha = clamp(U.w / rho, 0.0, 1.0);\n"
        "  return vec4<f32>(rho, u, p, alpha);\n"
        "}\n\n"
        "fn prim_to_cons(W: vec4<f32>) -> vec4<f32> {\n"
        "  let rho = max(W.x, fp.rho_floor);\n"
        "  let u = W.y;\n"
        "  let p = max(W.z, fp.p_floor);\n"
        "  let E = p / max(1e-6, fp.gamma - 1.0) + 0.5 * rho * u * u;\n"
        "  return vec4<f32>(rho, rho * u, E, rho * clamp(W.w, 0.0, 1.0));\n"
        "}\n\n"
        "fn euler_flux(W: vec4<f32>) -> vec4<f32> {\n"
        "  let U = prim_to_cons(W);\n"
        "  return vec4<f32>(U.y, U.y * W.y + W.z, (U.z + W.z) * W.y, U.w * W.y);\n"
        "}\n\n"
        "fn tvd_slope_comp(dl: f32, dr: f32) -> f32 {\n"
        "  if (!((dl > 0.0 && dr > 0.0) || (dl < 0.0 && dr < 0.0))) { return 0.0; }\n"
        "  let adr = abs(dr);\n"
        "  if (adr <= 1e-30) { return 0.0; }\n"
        "  let adl = abs(dl);\n"
        "  if (adl >= 1e15 * adr) { return 2.0 * dr; }\n"
        "  let r = dl / dr;\n"
        "  if (!(r > 0.0 && r < 1e15)) { return 2.0 * dr; }\n"
        "  return eshkol_fvm_vanleer(r) * dr;\n"
        "}\n\n"
        "fn tvd_slope(wm: vec4<f32>, wc: vec4<f32>, wp: vec4<f32>) -> vec4<f32> {\n"
        "  let dl = wc - wm;\n"
        "  let dr = wp - wc;\n"
        "  return vec4<f32>(\n"
        "    tvd_slope_comp(dl.x, dr.x),\n"
        "    tvd_slope_comp(dl.y, dr.y),\n"
        "    tvd_slope_comp(dl.z, dr.z),\n"
        "    tvd_slope_comp(dl.w, dr.w)\n"
        "  );\n"
        "}\n\n"
        "fn hllc_flux(WL: vec4<f32>, WR: vec4<f32>) -> vec4<f32> {\n"
        "  let rhoL = max(WL.x, fp.rho_floor); let uL = WL.y; let pL = max(WL.z, fp.p_floor); let aL = clamp(WL.w, 0.0, 1.0);\n"
        "  let rhoR = max(WR.x, fp.rho_floor); let uR = WR.y; let pR = max(WR.z, fp.p_floor); let aR = clamp(WR.w, 0.0, 1.0);\n"
        "  let cL = eshkol_fvm_sound_speed(fp.gamma, pL, rhoL);\n"
        "  let cR = eshkol_fvm_sound_speed(fp.gamma, pR, rhoR);\n"
        "  let SL = min(uL - cL, uR - cR);\n"
        "  let SR = max(uL + cL, uR + cR);\n"
        "  let UL = prim_to_cons(vec4<f32>(rhoL, uL, pL, aL));\n"
        "  let UR = prim_to_cons(vec4<f32>(rhoR, uR, pR, aR));\n"
        "  let FL = euler_flux(vec4<f32>(rhoL, uL, pL, aL));\n"
        "  let FR = euler_flux(vec4<f32>(rhoR, uR, pR, aR));\n"
        "  if (SL >= 0.0) { return FL; }\n"
        "  if (SR <= 0.0) { return FR; }\n"
        "  let dSL = SL - uL;\n"
        "  let dSR = SR - uR;\n"
        "  let denom = rhoL * dSL - rhoR * dSR;\n"
        "  let sstar_raw = select(0.5 * (uL + uR), eshkol_fvm_hllc_sstar(pL, pR, rhoL, rhoR, uL, uR, SL, SR), abs(denom) > 1e-12);\n"
        "  let Sstar = clamp(sstar_raw, SL, SR);\n"
        "  if (Sstar >= 0.0) {\n"
        "    let dL = SL - Sstar;\n"
        "    if (abs(dL) < 1e-12 || abs(dSL) < 1e-12 || abs(rhoL * dSL) < 1e-18) { return FL; }\n"
        "    let fac = rhoL * dSL / dL;\n"
        "    let eL_star = UL.z / rhoL + (Sstar - uL) * (Sstar + pL / (rhoL * dSL));\n"
        "    let UL_star = vec4<f32>(fac, fac * Sstar, fac * eL_star, fac * aL);\n"
        "    return FL + SL * (UL_star - UL);\n"
        "  }\n"
        "  let dR = SR - Sstar;\n"
        "  if (abs(dR) < 1e-12 || abs(dSR) < 1e-12 || abs(rhoR * dSR) < 1e-18) { return FR; }\n"
        "  let fac = rhoR * dSR / dR;\n"
        "  let eR_star = UR.z / rhoR + (Sstar - uR) * (Sstar + pR / (rhoR * dSR));\n"
        "  let UR_star = vec4<f32>(fac, fac * Sstar, fac * eR_star, fac * aR);\n"
        "  return FR + SR * (UR_star - UR);\n"
        "}\n\n"
        "fn reconstruct_face_states(i: i32, n: i32) -> array<vec4<f32>, 2> {\n"
        "  let wm = cons_to_prim(u_in[clamp_idx(i - 1, n)]);\n"
        "  let wc = cons_to_prim(u_in[clamp_idx(i, n)]);\n"
        "  let wp = cons_to_prim(u_in[clamp_idx(i + 1, n)]);\n"
        "  let slope = tvd_slope(wm, wc, wp);\n"
        "  var wL = wc - 0.5 * slope;\n"
        "  var wR = wc + 0.5 * slope;\n"
        "  wL.x = max(wL.x, fp.rho_floor); wL.z = max(wL.z, fp.p_floor); wL.w = clamp(wL.w, 0.0, 1.0);\n"
        "  wR.x = max(wR.x, fp.rho_floor); wR.z = max(wR.z, fp.p_floor); wR.w = clamp(wR.w, 0.0, 1.0);\n"
        "  // MUSCL-Hancock half-step predictor with exact pressure positivity check\n"
        "  let half_dtdx = 0.5 * fp.dt / fp.dx;\n"
        "  let dF = euler_flux(wR) - euler_flux(wL);\n"
        "  let uL_h = prim_to_cons(wL) - half_dtdx * dF;\n"
        "  let uR_h = prim_to_cons(wR) - half_dtdx * dF;\n"
        "  let ok_L = (uL_h.x > fp.rho_floor) && (cons_pressure(uL_h) > fp.p_floor);\n"
        "  let ok_R = (uR_h.x > fp.rho_floor) && (cons_pressure(uR_h) > fp.p_floor);\n"
        "  let wL_h = select(wc, cons_to_prim(uL_h), ok_L);\n"
        "  let wR_h = select(wc, cons_to_prim(uR_h), ok_R);\n"
        "  return array<vec4<f32>, 2>(wL_h, wR_h);\n"
        "}\n\n"
        "fn positivity_theta_side(U_cell: vec4<f32>, sign_2lam: f32, F1: vec4<f32>, F2: vec4<f32>) -> f32 {\n"
        "  // Hu-Adams-Shu (2013) convex positivity-preserving face flux limiter.\n"
        "  // Guarantees U_cell + sign_2lam * mix(F1, F2, theta) stays strictly admissible.\n"
        "  let U2 = U_cell + sign_2lam * F2;\n"
        "  if (U2.x > fp.rho_floor && cons_pressure(U2) > fp.p_floor) { return 1.0; }\n"
        "  let U1 = U_cell + sign_2lam * F1;\n"
        "  if (!(U1.x > fp.rho_floor && cons_pressure(U1) > fp.p_floor)) { return 0.0; }\n"
        "  var hi: f32 = 1.0;\n"
        "  if (U2.x <= fp.rho_floor) {\n"
        "    hi = clamp((U1.x - fp.rho_floor) / max(U1.x - U2.x, 1e-30), 0.0, 1.0);\n"
        "  }\n"
        "  let Uhi = mix(U1, U2, hi);\n"
        "  if (Uhi.x > fp.rho_floor && cons_pressure(Uhi) > fp.p_floor) { return hi; }\n"
        "  var lo: f32 = 0.0;\n"
        "  for (var it: u32 = 0u; it < 12u; it = it + 1u) {\n"
        "    let mid = 0.5 * (lo + hi);\n"
        "    let Um = mix(U1, U2, mid);\n"
        "    let ok = (Um.x > fp.rho_floor) && (cons_pressure(Um) > fp.p_floor);\n"
        "    lo = select(lo, mid, ok);\n"
        "    hi = select(mid, hi, ok);\n"
        "  }\n"
        "  return lo;\n"
        "}\n\n"
        "fn limited_face_flux(iL_raw: i32, iR_raw: i32, n: i32, lam: f32) -> vec4<f32> {\n"
        "  let cL = clamp_idx(iL_raw, n);\n"
        "  let cR = clamp_idx(iR_raw, n);\n"
        "  let UL = u_in[cL];\n"
        "  let UR = u_in[cR];\n"
        "  let sL = reconstruct_face_states(i32(cL), n);\n"
        "  let sR = reconstruct_face_states(i32(cR), n);\n"
        "  let F2 = hllc_flux(sL[1], sR[0]);\n"
        "  let F1 = hllc_flux(cons_to_prim(UL), cons_to_prim(UR));\n"
        "  let th_L = positivity_theta_side(UL, -2.0 * lam, F1, F2);\n"
        "  let th_R = positivity_theta_side(UR,  2.0 * lam, F1, F2);\n"
        "  let theta = min(th_L, th_R);\n"
        "  return mix(F1, F2, theta);\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fvm_hllc_muscl_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= fp.n_cells) { return; }\n"
        "  let n = i32(fp.n_cells);\n"
        "  let ii = i32(i);\n"
        "  let lam = fp.dt / max(fp.dx, 1e-12);\n"
        "  // Identical conservative theta-limited flux evaluated on both sides of every face\n"
        "  let F_left = limited_face_flux(ii - 1, ii, n, lam);\n"
        "  let F_right = limited_face_flux(ii, ii + 1, n, lam);\n"
        "  u_out[i] = u_in[i] - lam * (F_right - F_left);\n"
        "}\n\n"
        "var<workgroup> sh_fvm: array<vec4<f32>, 64>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fvm_conserved_reduce_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x; let tid = lid.x;\n"
        "  var v = vec4<f32>(0.0, 0.0, 0.0, 1e30);\n"
        "  if (i < fp.n_cells) {\n"
        "    let U = u_in[i];\n"
        "    let W = cons_to_prim(U);\n"
        "    v = vec4<f32>(U.x * fp.dx, U.y * fp.dx, U.z * fp.dx, W.z);\n"
        "  }\n"
        "  sh_fvm[tid] = v;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) {\n"
        "      let a = sh_fvm[tid]; let b = sh_fvm[tid + s];\n"
        "      sh_fvm[tid] = vec4<f32>(a.x + b.x, a.y + b.y, a.z + b.z, min(a.w, b.w));\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { flux_partials[wid.x] = sh_fvm[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn fvm_conserved_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  var acc = vec4<f32>(0.0, 0.0, 0.0, 1e30);\n"
        "  for (var i = tid; i < fp.num_groups; i = i + 64u) {\n"
        "    let b = flux_partials[i];\n"
        "    acc = vec4<f32>(acc.x + b.x, acc.y + b.y, acc.z + b.z, min(acc.w, b.w));\n"
        "  }\n"
        "  sh_fvm[tid] = acc;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) {\n"
        "      let a = sh_fvm[tid]; let b = sh_fvm[tid + s];\n"
        "      sh_fvm[tid] = vec4<f32>(a.x + b.x, a.y + b.y, a.z + b.z, min(a.w, b.w));\n"
        "    }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { flux_partials[0] = sh_fvm[0]; }\n"
        "}\n",
        wg, wg, wg
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 2. 6-Group Discrete-Ordinates (S_N / P1) Multigroup Neutronics WGSL Emitter
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_neutronics_6group_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->nuc_fiss_src_expr || !spec->nuc_prec_decay_expr ||
        !spec->nuc_keff_upd_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    EshkolWgslStatus st;

    fac_cat(out,
        "// Auto-emitted by eshkol_facilities_emitter.c from facilities_laws.esk\n"
        "// 6-Group Discrete-Ordinates (S_N) / P1 Neutronics + 6 Delayed Precursors\n"
        "// Deterministic @workgroup_size(64) tree reduction; zero single-thread workgroups.\n\n"
        "const N_GROUPS: u32 = 6u;\n"
        "const N_PREC: u32 = 6u;\n\n"
        "struct Nuc6Params {\n"
        "  n_cells: u32,\n"
        "  num_groups: u32,\n"
        "  bc_mode: u32,\n"
        "  transient_mode: u32,\n"
        "  dx: f32,\n"
        "  dt: f32,\n"
        "  k_eff: f32,\n"
        "  beta_tot: f32,\n"
        "};\n\n"
        "fn eshkol_nuc_fission_src(nu_sigf_g: f32, phi_g: f32, chi_g: f32) -> f32 {\n  return "
    );
    st = eshkol_wgsl_emit_expr(spec->nuc_fiss_src_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_nuc_prec_decay(c_old: f32, dt: f32, lam_i: f32, beta_i: f32, fission_rate: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->nuc_prec_decay_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_nuc_keff_update(k_old: f32, fiss_new: f32, fiss_old: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->nuc_keff_upd_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\n");

    /* xs_data layout: 6*4 = 24 floats [D_g, sig_t_g, nu_sig_f_g, chi_g] + 36 floats sig_s[from*6+to] + 12 floats [beta_0..5, lam_0..5] + 6 floats inv_v_g = 78 floats */
    fac_fmt(out,
        "// === MODULE: neutronics_6group_sn ===\n"
        "@group(0) @binding(0) var<uniform> np: Nuc6Params;\n"
        "@group(0) @binding(1) var<storage, read> xs_data: array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> phi_in: array<f32>;\n"
        "@group(0) @binding(3) var<storage, read_write> phi_out: array<f32>;\n"
        "@group(0) @binding(4) var<storage, read_write> precursors: array<f32>;\n"
        "@group(0) @binding(5) var<storage, read_write> fiss_cell: array<f32>;\n"
        "@group(0) @binding(6) var<storage, read_write> red_partials: array<vec4<f32>>;\n\n"
        "fn xs_D(g: u32) -> f32 { return xs_data[g * 4u + 0u]; }\n"
        "fn xs_sigt(g: u32) -> f32 { return xs_data[g * 4u + 1u]; }\n"
        "fn xs_nusigf(g: u32) -> f32 { return xs_data[g * 4u + 2u]; }\n"
        "fn xs_chi(g: u32) -> f32 { return xs_data[g * 4u + 3u]; }\n"
        "fn xs_sigs(g_from: u32, g_to: u32) -> f32 { return xs_data[24u + g_from * 6u + g_to]; }\n"
        "fn xs_beta(i: u32) -> f32 { return xs_data[60u + i]; }\n"
        "fn xs_lam(i: u32) -> f32 { return xs_data[66u + i]; }\n"
        "fn xs_inv_v(g: u32) -> f32 { return xs_data[72u + g]; }\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn neutronics_init_outer_state(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let c = gid.x;\n"
        "  if (c >= np.n_cells) { return; }\n"
        "  var fiss_total: f32 = 0.0;\n"
        "  for (var g: u32 = 0u; g < 6u; g = g + 1u) {\n"
        "    fiss_total = fiss_total + xs_nusigf(g) * phi_in[c * 6u + g];\n"
        "  }\n"
        "  fiss_cell[c] = fiss_total;\n"
        "  if (c == 0u) {\n"
        "    red_partials[np.num_groups] = vec4<f32>(0.0, max(np.k_eff, 1e-6), 0.0, 0.0);\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn neutronics_6group_sn_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let c = gid.x;\n"
        "  let n = np.n_cells;\n"
        "  if (c >= n) { return; }\n"
        "  let inv_dx2 = 1.0 / max(np.dx * np.dx, 1e-12);\n"
        "  // Inner spatial sweep holds outer fission source & delayed precursors fixed!\n"
        "  let fiss_fixed = fiss_cell[c];\n"
        "  var delayed_src: f32 = 0.0;\n"
        "  if (np.transient_mode != 0u) {\n"
        "    for (var i: u32 = 0u; i < 6u; i = i + 1u) {\n"
        "      delayed_src = delayed_src + xs_lam(i) * precursors[c * 6u + i];\n"
        "    }\n"
        "  }\n"
        "  let k_live_raw = red_partials[np.num_groups].y;\n"
        "  let k_live = select(max(np.k_eff, 1e-6), k_live_raw, k_live_raw > 1e-6);\n"
        "  let inv_k = 1.0 / k_live;\n"
        "  // Clamp/wrap neighbor cell indices BEFORE indexing phi_in (zero OOB select evaluation)\n"
        "  let has_l = c > 0u;\n"
        "  let has_r = (c + 1u) < n;\n"
        "  let c_l = select(select(0u, n - 1u, np.bc_mode == 1u), c - 1u, has_l);\n"
        "  let c_r = select(select(n - 1u, 0u, np.bc_mode == 1u), c + 1u, has_r);\n"
        "  let is_bnd = (!has_l) || (!has_r);\n"
        "  for (var g: u32 = 0u; g < 6u; g = g + 1u) {\n"
        "    let Dg = xs_D(g);\n"
        "    let sigt = xs_sigt(g);\n"
        "    var scat_in: f32 = 0.0;\n"
        "    for (var gp: u32 = 0u; gp < 6u; gp = gp + 1u) {\n"
        "      scat_in = scat_in + xs_sigs(gp, g) * phi_in[c * 6u + gp];\n"
        "    }\n"
        "    let chi_g = xs_chi(g);\n"
        "    var f_src: f32 = 0.0;\n"
        "    if (np.transient_mode == 0u) {\n"
        "      // S_N / P1 eigenvalue fission source iteration: (1/k) * chi_g * F_outer\n"
        "      f_src = eshkol_nuc_fission_src(inv_k, fiss_fixed, chi_g);\n"
        "    } else {\n"
        "      f_src = chi_g * ((1.0 - np.beta_tot) * fiss_fixed + delayed_src);\n"
        "    }\n"
        "    let phi_c = phi_in[c * 6u + g];\n"
        "    let phi_l_raw = phi_in[c_l * 6u + g];\n"
        "    let phi_r_raw = phi_in[c_r * 6u + g];\n"
        "    // bc_mode == 0u: Marshak vacuum; 1u: Periodic wrap; 2u: Reflective Neumann\n"
        "    let phi_l = select(select(0.0, phi_l_raw, np.bc_mode != 0u), phi_l_raw, has_l);\n"
        "    let phi_r = select(select(0.0, phi_r_raw, np.bc_mode != 0u), phi_r_raw, has_r);\n"
        "    let leak_coeff = Dg * inv_dx2;\n"
        "    let diag_bc = select(2.0 * leak_coeff, (2.0 * leak_coeff) + (0.5 / max(np.dx, 1e-6)), (np.bc_mode == 0u) && is_bnd);\n"
        "    let time_term = select(0.0, xs_inv_v(g) / max(np.dt, 1e-12), np.transient_mode != 0u);\n"
        "    let diag = sigt + diag_bc + time_term;\n"
        "    let rhs = scat_in + f_src + leak_coeff * (phi_l + phi_r) + time_term * phi_c;\n"
        "    phi_out[c * 6u + g] = max(0.0, rhs / max(diag, 1e-12));\n"
        "  }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn neutronics_update_outer_state(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let c = gid.x;\n"
        "  if (c >= np.n_cells) { return; }\n"
        "  if (np.transient_mode == 0u) {\n"
        "    // Normalize post-sweep flux and refresh outer fission source once per power iteration\n"
        "    let f_tot_new = max(red_partials[np.num_groups].x, 1e-30);\n"
        "    let inv_norm = f32(np.n_cells) / f_tot_new;\n"
        "    var fiss_norm: f32 = 0.0;\n"
        "    for (var g: u32 = 0u; g < 6u; g = g + 1u) {\n"
        "      let ph = phi_out[c * 6u + g] * inv_norm;\n"
        "      phi_out[c * 6u + g] = ph;\n"
        "      fiss_norm = fiss_norm + xs_nusigf(g) * ph;\n"
        "    }\n"
        "    fiss_cell[c] = fiss_norm;\n"
        "  } else {\n"
        "    // Advance delayed precursors ONCE per transient time step from post-sweep phi_out\n"
        "    var fiss_new: f32 = 0.0;\n"
        "    for (var g: u32 = 0u; g < 6u; g = g + 1u) {\n"
        "      fiss_new = fiss_new + xs_nusigf(g) * phi_out[c * 6u + g];\n"
        "    }\n"
        "    for (var i: u32 = 0u; i < 6u; i = i + 1u) {\n"
        "      precursors[c * 6u + i] = eshkol_nuc_prec_decay(precursors[c * 6u + i], np.dt, xs_lam(i), xs_beta(i), fiss_new);\n"
        "    }\n"
        "    fiss_cell[c] = fiss_new;\n"
        "  }\n"
        "}\n\n"
        "var<workgroup> sh_nuc: array<vec4<f32>, 64>;\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn neutronics_fission_reduce_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x; let tid = lid.x;\n"
        "  var v = vec4<f32>(0.0);\n"
        "  if (i < np.n_cells) {\n"
        "    var f_new: f32 = 0.0; var p_sum: f32 = 0.0; var c_sum: f32 = 0.0;\n"
        "    for (var g: u32 = 0u; g < 6u; g = g + 1u) {\n"
        "      // Reduce POST-SWEEP phi_out (not stale phi_in!)\n"
        "      let ph = phi_out[i * 6u + g];\n"
        "      f_new = f_new + xs_nusigf(g) * ph;\n"
        "      p_sum = p_sum + ph;\n"
        "      c_sum = c_sum + precursors[i * 6u + g];\n"
        "    }\n"
        "    v = vec4<f32>(f_new, fiss_cell[i], p_sum, c_sum);\n"
        "  }\n"
        "  sh_nuc[tid] = v;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_nuc[tid] = sh_nuc[tid] + sh_nuc[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { red_partials[wid.x] = sh_nuc[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn neutronics_fission_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  var acc = vec4<f32>(0.0);\n"
        "  for (var i = tid; i < np.num_groups; i = i + 64u) {\n"
        "    acc = acc + red_partials[i];\n"
        "  }\n"
        "  sh_nuc[tid] = acc;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_nuc[tid] = sh_nuc[tid] + sh_nuc[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) {\n"
        "    let tot = sh_nuc[0];\n"
        "    let k_prev_raw = red_partials[np.num_groups].y;\n"
        "    let k_prev = select(max(np.k_eff, 1e-6), k_prev_raw, k_prev_raw > 1e-6);\n"
        "    let k_next = eshkol_nuc_keff_update(k_prev, max(tot.x, 1e-30), max(tot.y, 1e-30));\n"
        "    let out_v = vec4<f32>(tot.x, k_next, tot.z, tot.w);\n"
        "    red_partials[0] = out_v;\n"
        "    red_partials[np.num_groups] = out_v;\n"
        "  }\n"
        "}\n",
        wg, wg, wg, wg, wg
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 3. Stiff Chemical Kinetics WGSL Emitter (Rosenbrock-2 + Exact Jacobian)
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_stiff_chem_rosenbrock_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->chem_arrhenius_expr || !spec->chem_ros2_gamma_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    EshkolWgslStatus st;

    fac_cat(out,
        "// Auto-emitted by eshkol_facilities_emitter.c from facilities_laws.esk\n"
        "// Stiff Chemical Kinetics: L-Stable Rosenbrock-2 + Exact Analytical Jacobian\n"
        "// Enforces exact elemental conservation (C, H, O, N, Fe) & non-negativity.\n\n"
        "struct ChemParams {\n"
        "  n_cells: u32,\n"
        "  n_substeps: u32,\n"
        "  pad0: u32,\n"
        "  pad1: u32,\n"
        "  dt: f32,\n"
        "  temp_k: f32,\n"
        "  pad2: f32,\n"
        "  pad3: f32,\n"
        "  // 3 reversible Arrhenius reactions: (A_f, b_f, Ea_R_f, K_eq_inv)\n"
        "  r0: vec4<f32>,\n"
        "  r1: vec4<f32>,\n"
        "  r2: vec4<f32>,\n"
        "};\n\n"
        "fn eshkol_arrhenius_rate(A_pre: f32, T: f32, b_exp: f32, Ea_R: f32) -> f32 {\n  return "
    );
    st = eshkol_wgsl_emit_expr(spec->chem_arrhenius_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_rosenbrock2_gamma(unit_one: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->chem_ros2_gamma_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\n");

    fac_fmt(out,
        "// === MODULE: chem_rosenbrock2 ===\n"
        "@group(0) @binding(0) var<uniform> cp: ChemParams;\n"
        "// 8 species per cell: s0=(CH4, O2, CO2, H2O), s1=(Fe, FeO, H2, N2)\n"
        "@group(0) @binding(1) var<storage, read_write> spec0: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> spec1: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> elem_diag: array<vec4<f32>>;\n\n"
        "fn solve3x3(m0: vec3<f32>, m1: vec3<f32>, m2: vec3<f32>, rhs: vec3<f32>) -> vec3<f32> {\n"
        "  // Row-equilibrated partially-pivoted 3x3 Gaussian elimination:\n"
        "  // normalizing each row by its infinity-norm eliminates f32 overflow\n"
        "  // even under extreme stiffness (gh * kf > 1e14).\n"
        "  var a: array<vec4<f32>, 3>;\n"
        "  let s0 = max(max(abs(m0.x), abs(m0.y)), abs(m0.z));\n"
        "  let s1 = max(max(abs(m1.x), abs(m1.y)), abs(m1.z));\n"
        "  let s2 = max(max(abs(m2.x), abs(m2.y)), abs(m2.z));\n"
        "  if (!(s0 > 1e-35 && s1 > 1e-35 && s2 > 1e-35)) { return vec3<f32>(0.0); }\n"
        "  a[0] = vec4<f32>(m0 / s0, rhs.x / s0);\n"
        "  a[1] = vec4<f32>(m1 / s1, rhs.y / s1);\n"
        "  a[2] = vec4<f32>(m2 / s2, rhs.z / s2);\n"
        "  var piv0: u32 = 0u;\n"
        "  var best0 = abs(a[0].x);\n"
        "  if (abs(a[1].x) > best0) { best0 = abs(a[1].x); piv0 = 1u; }\n"
        "  if (abs(a[2].x) > best0) { best0 = abs(a[2].x); piv0 = 2u; }\n"
        "  if (!(best0 > 1e-30)) { return vec3<f32>(0.0); }\n"
        "  if (piv0 != 0u) { let t = a[0]; a[0] = a[piv0]; a[piv0] = t; }\n"
        "  a[1] = a[1] - (a[1].x / a[0].x) * a[0];\n"
        "  a[2] = a[2] - (a[2].x / a[0].x) * a[0];\n"
        "  if (abs(a[2].y) > abs(a[1].y)) { let t = a[1]; a[1] = a[2]; a[2] = t; }\n"
        "  if (!(abs(a[1].y) > 1e-30)) { return vec3<f32>(0.0); }\n"
        "  a[2] = a[2] - (a[2].y / a[1].y) * a[1];\n"
        "  if (!(abs(a[2].z) > 1e-30)) { return vec3<f32>(0.0); }\n"
        "  let x2 = a[2].w / a[2].z;\n"
        "  let x1 = (a[1].w - a[1].z * x2) / a[1].y;\n"
        "  let x0 = (a[0].w - a[0].y * x1 - a[0].z * x2) / a[0].x;\n"
        "  if (!(abs(x0) < 1e34 && abs(x1) < 1e34 && abs(x2) < 1e34)) { return vec3<f32>(0.0); }\n"
        "  return vec3<f32>(x0, x1, x2);\n"
        "}\n\n"
        "fn apply_stoich0(s0: vec4<f32>, dxi: vec3<f32>) -> vec4<f32> {\n"
        "  // R0: CH4 + 2 O2 -> CO2 + 2 H2O; R1: 2 H2 + O2 -> 2 H2O; R2: Fe + H2O -> FeO + H2\n"
        "  return vec4<f32>(\n"
        "    s0.x - dxi.x,\n"
        "    s0.y - 2.0 * dxi.x - dxi.y,\n"
        "    s0.z + dxi.x,\n"
        "    s0.w + 2.0 * dxi.x + 2.0 * dxi.y - dxi.z\n"
        "  );\n"
        "}\n\n"
        "fn apply_stoich1(s1: vec4<f32>, dxi: vec3<f32>) -> vec4<f32> {\n"
        "  return vec4<f32>(\n"
        "    s1.x - dxi.z,\n"
        "    s1.y + dxi.z,\n"
        "    s1.z - 2.0 * dxi.y + dxi.z,\n"
        "    s1.w\n"
        "  );\n"
        "}\n\n"
        "fn eval_rates(s0: vec4<f32>, s1: vec4<f32>, kf: vec3<f32>, kr: vec3<f32>) -> vec3<f32> {\n"
        "  let ch4 = max(s0.x, 0.0); let o2 = max(s0.y, 0.0); let co2 = max(s0.z, 0.0); let h2o = max(s0.w, 0.0);\n"
        "  let fe = max(s1.x, 0.0); let feo = max(s1.y, 0.0); let h2 = max(s1.z, 0.0);\n"
        "  return vec3<f32>(\n"
        "    kf.x * ch4 * o2 - kr.x * co2 * h2o,\n"
        "    kf.y * h2 * o2 - kr.y * h2o,\n"
        "    kf.z * fe * h2o - kr.z * feo * h2\n"
        "  );\n"
        "}\n\n"
        "fn species_all_nonneg(s0: vec4<f32>, s1: vec4<f32>) -> bool {\n"
        "  return s0.x >= 0.0 && s0.y >= 0.0 && s0.z >= 0.0 && s0.w >= 0.0 &&\n"
        "         s1.x >= 0.0 && s1.y >= 0.0 && s1.z >= 0.0 && s1.w >= 0.0;\n"
        "}\n\n"
        "fn patankar_damp_dxi(s0: vec4<f32>, s1: vec4<f32>, dxi_in: vec3<f32>) -> vec3<f32> {\n"
        "  // Per-reaction positivity / Patankar demand-sharing damper:\n"
        "  // never freezes unrelated reactions when a species in another reaction is 0,\n"
        "  // while preserving exact stoichiometry & C/H/O/N/Fe conservation.\n"
        "  let ch4 = max(s0.x, 0.0); let o2 = max(s0.y, 0.0); let co2 = max(s0.z, 0.0); let h2o = max(s0.w, 0.0);\n"
        "  let fe = max(s1.x, 0.0); let feo = max(s1.y, 0.0); let h2 = max(s1.z, 0.0);\n"
        "  var d = dxi_in;\n"
        "  d.x = clamp(d.x, -min(co2, 0.5 * h2o), min(ch4, 0.5 * o2));\n"
        "  d.y = clamp(d.y, -0.5 * h2o, min(0.5 * h2, o2));\n"
        "  d.z = clamp(d.z, -min(feo, h2), min(fe, h2o));\n"
        "  // 2-pass per-species Patankar demand scaling only on consuming reactions\n"
        "  for (var pass_i: u32 = 0u; pass_i < 2u; pass_i = pass_i + 1u) {\n"
        "    // Shared O2: delta = -2*d.x - d.y\n"
        "    let c_o2 = max(2.0 * d.x, 0.0) + max(d.y, 0.0);\n"
        "    let p_o2 = max(-2.0 * d.x, 0.0) + max(-d.y, 0.0);\n"
        "    if (c_o2 > o2 + p_o2 && c_o2 > 1e-30) {\n"
        "      let sc = 0.999999 * (o2 + p_o2) / c_o2;\n"
        "      if (d.x > 0.0) { d.x = d.x * sc; }\n"
        "      if (d.y > 0.0) { d.y = d.y * sc; }\n"
        "    }\n"
        "    // Shared H2O: delta = 2*d.x + 2*d.y - d.z\n"
        "    let c_h2o = max(-2.0 * d.x, 0.0) + max(-2.0 * d.y, 0.0) + max(d.z, 0.0);\n"
        "    let p_h2o = max(2.0 * d.x, 0.0) + max(2.0 * d.y, 0.0) + max(-d.z, 0.0);\n"
        "    if (c_h2o > h2o + p_h2o && c_h2o > 1e-30) {\n"
        "      let sc = 0.999999 * (h2o + p_h2o) / c_h2o;\n"
        "      if (d.x < 0.0) { d.x = d.x * sc; }\n"
        "      if (d.y < 0.0) { d.y = d.y * sc; }\n"
        "      if (d.z > 0.0) { d.z = d.z * sc; }\n"
        "    }\n"
        "    // Shared H2: delta = -2*d.y + d.z\n"
        "    let c_h2 = max(2.0 * d.y, 0.0) + max(-d.z, 0.0);\n"
        "    let p_h2 = max(-2.0 * d.y, 0.0) + max(d.z, 0.0);\n"
        "    if (c_h2 > h2 + p_h2 && c_h2 > 1e-30) {\n"
        "      let sc = 0.999999 * (h2 + p_h2) / c_h2;\n"
        "      if (d.y > 0.0) { d.y = d.y * sc; }\n"
        "      if (d.z < 0.0) { d.z = d.z * sc; }\n"
        "    }\n"
        "  }\n"
        "  return d;\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn chem_rosenbrock2_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= cp.n_cells) { return; }\n"
        "  let T = max(cp.temp_k, 200.0);\n"
        "  let kf = vec3<f32>(\n"
        "    eshkol_arrhenius_rate(cp.r0.x, T, cp.r0.y, cp.r0.z),\n"
        "    eshkol_arrhenius_rate(cp.r1.x, T, cp.r1.y, cp.r1.z),\n"
        "    eshkol_arrhenius_rate(cp.r2.x, T, cp.r2.y, cp.r2.z)\n"
        "  );\n"
        "  let kr = vec3<f32>(kf.x * cp.r0.w, kf.y * cp.r1.w, kf.z * cp.r2.w);\n"
        "  let gam = eshkol_rosenbrock2_gamma(1.0);\n"
        "  var s0 = spec0[i];\n"
        "  var s1 = spec1[i];\n"
        "  let nsub = max(1u, cp.n_substeps);\n"
        "  let h_nom = cp.dt / f32(nsub);\n"
        "  for (var sub: u32 = 0u; sub < nsub; sub = sub + 1u) {\n"
        "    var t_rem = h_nom;\n"
        "    var ht = h_nom;\n"
        "    var halves: u32 = 0u;\n"
        "    for (var attempt: u32 = 0u; attempt < 24u; attempt = attempt + 1u) {\n"
        "      if (t_rem <= 1e-12 * h_nom) { break; }\n"
        "      ht = min(ht, t_rem);\n"
        "      let ch4 = max(s0.x, 0.0); let o2 = max(s0.y, 0.0); let co2 = max(s0.z, 0.0); let h2o = max(s0.w, 0.0);\n"
        "      let fe = max(s1.x, 0.0); let feo = max(s1.y, 0.0); let h2 = max(s1.z, 0.0);\n"
        "      // Exact analytical reaction-extent Jacobian J_xi = (dr/dy) * S\n"
        "      let j00 = -(kf.x * (o2 + 2.0 * ch4) + kr.x * (h2o + 2.0 * co2));\n"
        "      let j01 = -(kf.x * ch4 + 2.0 * kr.x * co2);\n"
        "      let j02 = kr.x * co2;\n"
        "      let j10 = -(2.0 * kf.y * h2 + 2.0 * kr.y);\n"
        "      let j11 = -(kf.y * (2.0 * o2 + h2) + 2.0 * kr.y);\n"
        "      let j12 = kf.y * o2 + kr.y;\n"
        "      let j20 = 2.0 * kf.z * fe;\n"
        "      let j21 = 2.0 * (kf.z * fe + kr.z * feo);\n"
        "      let j22 = -(kf.z * (h2o + fe) + kr.z * (h2 + feo));\n"
        "      let gh = gam * ht;\n"
        "      let m0 = vec3<f32>(1.0 - gh * j00, -gh * j01, -gh * j02);\n"
        "      let m1 = vec3<f32>(-gh * j10, 1.0 - gh * j11, -gh * j12);\n"
        "      let m2 = vec3<f32>(-gh * j20, -gh * j21, 1.0 - gh * j22);\n"
        "      let r_n = eval_rates(s0, s1, kf, kr);\n"
        "      // Consistent 2-stage L-stable Rosenbrock-2 trial step\n"
        "      let k1 = solve3x3(m0, m1, m2, ht * r_n);\n"
        "      let s0_1 = apply_stoich0(s0, k1);\n"
        "      let s1_1 = apply_stoich1(s1, k1);\n"
        "      var accepted = false;\n"
        "      if (species_all_nonneg(s0_1, s1_1)) {\n"
        "        let r_1 = eval_rates(s0_1, s1_1, kf, kr);\n"
        "        let k2 = solve3x3(m0, m1, m2, ht * r_1 - 2.0 * k1);\n"
        "        let dxi = 1.5 * k1 + 0.5 * k2;\n"
        "        let s0_2 = apply_stoich0(s0, dxi);\n"
        "        let s1_2 = apply_stoich1(s1, dxi);\n"
        "        if (species_all_nonneg(s0_2, s1_2)) {\n"
        "          s0 = s0_2; s1 = s1_2;\n"
        "          t_rem = t_rem - ht;\n"
        "          ht = min(t_rem, ht * 2.0);\n"
        "          halves = 0u;\n"
        "          accepted = true;\n"
        "        }\n"
        "      }\n"
        "      if (!accepted) {\n"
        "        if (halves < 6u && attempt < 22u && ht > 1e-6 * h_nom) {\n"
        "          ht = 0.5 * ht;\n"
        "          halves = halves + 1u;\n"
        "        } else {\n"
        "          // Boundary-pinned fallback: L-stable implicit Euler + per-reaction Patankar damping\n"
        "          let h_fb = select(ht, t_rem, attempt >= 23u);\n"
        "          let ie0 = vec3<f32>(1.0 - h_fb * j00, -h_fb * j01, -h_fb * j02);\n"
        "          let ie1 = vec3<f32>(-h_fb * j10, 1.0 - h_fb * j11, -h_fb * j12);\n"
        "          let ie2 = vec3<f32>(-h_fb * j20, -h_fb * j21, 1.0 - h_fb * j22);\n"
        "          let dxi_ie = solve3x3(ie0, ie1, ie2, h_fb * r_n);\n"
        "          let dxi_safe = patankar_damp_dxi(s0, s1, dxi_ie);\n"
        "          s0 = apply_stoich0(s0, dxi_safe);\n"
        "          s1 = apply_stoich1(s1, dxi_safe);\n"
        "          t_rem = t_rem - h_fb;\n"
        "          ht = min(t_rem, h_fb * 2.0);\n"
        "          halves = 0u;\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  spec0[i] = s0;\n"
        "  spec1[i] = s1;\n"
        "  // Elemental conservation totals: (C, H, O, Fe) with N = 2*s1.w invariant\n"
        "  elem_diag[i] = vec4<f32>(\n"
        "    s0.x + s0.z,\n"
        "    4.0 * s0.x + 2.0 * s0.w + 2.0 * s1.z,\n"
        "    2.0 * s0.y + 2.0 * s0.z + s0.w + s1.y,\n"
        "    s1.x + s1.y\n"
        "  );\n"
        "}\n",
        wg
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Compact Bit-Exact IEEE-754 Binary64 (sf64 vec2<u32>) WGSL Helper Library
 * Used by Relativistic Accelerator Optics (HIGH-13) and Helmholtz EOS (MED-7)
 * ========================================================================== */

static const char* FAC_SF64_LIB =
    "const F64_ZERO: vec2<u32>   = vec2<u32>(0x00000000u, 0x00000000u);\n"
    "const F64_QTR: vec2<u32>    = vec2<u32>(0x00000000u, 0x3FD00000u);\n"
    "const F64_HALF: vec2<u32>   = vec2<u32>(0x00000000u, 0x3FE00000u);\n"
    "const F64_ONE: vec2<u32>    = vec2<u32>(0x00000000u, 0x3FF00000u);\n"
    "const F64_TWO: vec2<u32>    = vec2<u32>(0x00000000u, 0x40000000u);\n"
    "const F64_THREE: vec2<u32>  = vec2<u32>(0x00000000u, 0x40080000u);\n"
    "const F64_FOUR: vec2<u32>   = vec2<u32>(0x00000000u, 0x40100000u);\n"
    "const F64_1E_9: vec2<u32>   = vec2<u32>(0xE826D695u, 0x3E112E0Bu);\n"
    "const F64_1M1E_9: vec2<u32> = vec2<u32>(0xFF768FA1u, 0x3FEFFFFFu);\n"
    "const F64_1P0002: vec2<u32> = vec2<u32>(0xB71758E2u, 0x3FF000D1u);\n"
    "const F64_0P05: vec2<u32>   = vec2<u32>(0x9999999Au, 0x3FA99999u);\n"
    "const F64_1E30: vec2<u32>   = vec2<u32>(0x39A08CEAu, 0x46293E59u);\n"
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
    "fn f64_is_inf(a: vec2<u32>) -> bool { return f64_exp(a) == 0x7FFu && u64_zero(f64_frac(a)); }\n"
    "fn f64_is_zero(a: vec2<u32>) -> bool { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }\n"
    "fn f64_abs(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0x7FFFFFFFu); }\n"
    "fn f64_neg(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y ^ 0x80000000u); }\n"
    "fn f64_signed(neg: bool, bits_hi: u32) -> vec2<u32> { return vec2<u32>(0u, bits_hi | select(0u, 0x80000000u, neg)); }\n"
    "fn f64_qnan() -> vec2<u32> { return vec2<u32>(0u, 0x7FF80000u); }\n"
    "fn f64_nan(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n"
    "  if (f64_is_nan(a)) { return vec2<u32>(a.x, a.y | 0x80000u); }\n"
    "  return vec2<u32>(b.x, b.y | 0x80000u);\n"
    "}\n"
    "fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {\n"
    "  if (f64_is_nan(a) || f64_is_nan(b)) { return false; }\n"
    "  if (f64_is_zero(a) && f64_is_zero(b)) { return false; }\n"
    "  let na = f64_neg_bit(a); let nb = f64_neg_bit(b);\n"
    "  if (na != nb) { return na; }\n"
    "  if (na) { return u64_lt(f64_abs(b), f64_abs(a)); }\n"
    "  return u64_lt(f64_abs(a), f64_abs(b));\n"
    "}\n"
    "fn f64_gt(a: vec2<u32>, b: vec2<u32>) -> bool { return f64_lt(b, a); }\n"
    "fn f64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(b, a, f64_lt(a, b)); }\n"
    "fn f64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(b, a, f64_gt(a, b)); }\n"
    "fn f64_from_f32(x: f32) -> vec2<u32> {\n"
    "  let bits = bitcast<u32>(x);\n"
    "  let sign = bits & 0x80000000u;\n"
    "  let exp = (bits >> 23u) & 0xFFu;\n"
    "  let frac = bits & 0x7FFFFFu;\n"
    "  if (exp == 0u) {\n"
    "    if (frac == 0u) { return vec2<u32>(0u, sign); }\n"
    "    let sh = countLeadingZeros(frac) - 8u;\n"
    "    let nf = (frac << sh) & 0x7FFFFFu;\n"
    "    let e64 = u32(1023 - 126 - i32(sh));\n"
    "    return vec2<u32>(nf << 29u, sign | (e64 << 20u) | (nf >> 3u));\n"
    "  }\n"
    "  if (exp == 0xFFu) { return vec2<u32>(frac << 29u, sign | 0x7FF00000u | (frac >> 3u)); }\n"
    "  let e64 = exp + 896u;\n"
    "  return vec2<u32>(frac << 29u, sign | (e64 << 20u) | (frac >> 3u));\n"
    "}\n"
    "fn f64_to_f32(a: vec2<u32>) -> f32 {\n"
    "  let sign = a.y & 0x80000000u;\n"
    "  let exp64 = (a.y >> 20u) & 0x7FFu;\n"
    "  let frac_hi = a.y & 0xFFFFFu;\n"
    "  if (exp64 == 0x7FFu) {\n"
    "    if (frac_hi != 0u || a.x != 0u) { var nb: u32 = 0x7FC00000u; return bitcast<f32>(nb); }\n"
    "    var ib: u32 = sign | 0x7F800000u;\n"
    "    return bitcast<f32>(ib);\n"
    "  }\n"
    "  if (exp64 == 0u) { return bitcast<f32>(sign); }\n"
    "  let e32 = i32(exp64) - 896;\n"
    "  if (e32 >= 255) { return bitcast<f32>(sign | 0x7F800000u); }\n"
    "  let sig23 = (frac_hi << 3u) | (a.x >> 29u);\n"
    "  let rem = a.x & 0x1FFFFFFFu;\n"
    "  if (e32 <= 0) {\n"
    "    let shift = u32(1 - e32);\n"
    "    if (shift >= 25u) { return bitcast<f32>(sign); }\n"
    "    let full = 0x800000u | sig23;\n"
    "    let q = full >> shift;\n"
    "    let half = 1u << (shift - 1u);\n"
    "    let lost = full & ((1u << shift) - 1u);\n"
    "    let round_up = (lost > half) || (lost == half && (rem != 0u || (q & 1u) != 0u));\n"
    "    return bitcast<f32>(sign | (q + select(0u, 1u, round_up)));\n"
    "  }\n"
    "  let round_up = (rem > 0x10000000u) || (rem == 0x10000000u && (sig23 & 1u) != 0u);\n"
    "  let packed = (u32(e32) << 23u) | sig23;\n"
    "  return bitcast<f32>(sign | (packed + select(0u, 1u, round_up)));\n"
    "}\n"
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
    "fn f64_sqrt(x: vec2<u32>) -> vec2<u32> {\n"
    "  if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }\n"
    "  if (f64_is_zero(x)) { return x; }\n"
    "  if (f64_neg_bit(x)) { return f64_qnan(); }\n"
    "  if (f64_is_inf(x)) { return x; }\n"
    "  let nx = f64_norm(x);\n"
    "  let e_unbiased = nx.e - 1023;\n"
    "  let k = e_unbiased >> 1u;\n"
    "  let odd = (e_unbiased & 1) != 0;\n"
    "  let m_exp = select(1023u, 1024u, odd);\n"
    "  let m = vec2<u32>(nx.sig.x, (m_exp << 20u) | (nx.sig.y & 0xFFFFFu));\n"
    "  var y = select(f64_add(f64_mul(m, F64_HALF), F64_HALF), f64_add(f64_mul(m, F64_QTR), F64_ONE), odd);\n"
    "  for (var it = 0u; it < 6u; it = it + 1u) {\n"
    "    y = f64_mul(f64_add(y, f64_div(m, y)), F64_HALF);\n"
    "  }\n"
    "  let out_exp = u32(i32(f64_exp(y)) + k);\n"
    "  return vec2<u32>(y.x, (out_exp << 20u) | (y.y & 0xFFFFFu));\n"
    "}\n\n";

/* ============================================================================
 * 4. Relativistic Accelerator Optics WGSL Emitter (Vay / Boris Pusher)
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_accel_vay_boris_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->accel_gamma_expr || !spec->accel_kick_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    EshkolWgslStatus st;

    fac_cat(out,
        "// Auto-emitted by eshkol_facilities_emitter.c from facilities_laws.esk\n"
        "// Relativistic Accelerator Optics: Vay (2008) & Boris Symplectic Pusher\n"
        "// Exact energy conservation in pure B fields (|dgamma|/gamma0 < 1e-6 GPU).\n\n"
        "struct AccelParams {\n"
        "  n_particles: u32,\n"
        "  num_groups: u32,\n"
        "  pusher_mode: u32,\n"
        "  n_substeps: u32,\n"
        "  dt: f32,\n"
        "  c_light: f32,\n"
        "  inv_c2: f32,\n"
        "  pad0: f32,\n"
        "  e_field: vec4<f32>,\n"
        "  b_field: vec4<f32>,\n"
        "};\n\n"
        "fn eshkol_rel_gamma(u2: f32, inv_c2: f32) -> f32 {\n  return "
    );
    st = eshkol_wgsl_emit_expr(spec->accel_gamma_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\nfn eshkol_lorentz_kick_half(u_in: f32, q_over_m: f32, dt: f32, e_field: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->accel_kick_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\n");

    fac_cat(out, FAC_SF64_LIB);

    fac_fmt(out,
        "// === MODULE: accel_vay_boris ===\n"
        "@group(0) @binding(0) var<uniform> ap: AccelParams;\n"
        "@group(0) @binding(1) var<storage, read_write> pos_qm: array<vec4<f32>>;\n"
        "@group(0) @binding(2) var<storage, read_write> u_gamma: array<vec4<f32>>;\n"
        "@group(0) @binding(3) var<storage, read_write> beam_partials: array<vec4<f32>>;\n\n"
        "struct Vec3f64 { x: vec2<u32>, y: vec2<u32>, z: vec2<u32> };\n"
        "fn v3d_from_f32(v: vec3<f32>) -> Vec3f64 { return Vec3f64(f64_from_f32(v.x), f64_from_f32(v.y), f64_from_f32(v.z)); }\n"
        "fn v3d_to_f32(v: Vec3f64) -> vec3<f32> { return vec3<f32>(f64_to_f32(v.x), f64_to_f32(v.y), f64_to_f32(v.z)); }\n"
        "fn v3d_add(a: Vec3f64, b: Vec3f64) -> Vec3f64 { return Vec3f64(f64_add(a.x, b.x), f64_add(a.y, b.y), f64_add(a.z, b.z)); }\n"
        "fn v3d_scale(v: Vec3f64, s: vec2<u32>) -> Vec3f64 { return Vec3f64(f64_mul(v.x, s), f64_mul(v.y, s), f64_mul(v.z, s)); }\n"
        "fn v3d_dot(a: Vec3f64, b: Vec3f64) -> vec2<u32> {\n"
        "  return f64_add(f64_add(f64_mul(a.x, b.x), f64_mul(a.y, b.y)), f64_mul(a.z, b.z));\n"
        "}\n"
        "fn v3d_cross(a: Vec3f64, b: Vec3f64) -> Vec3f64 {\n"
        "  return Vec3f64(\n"
        "    f64_sub(f64_mul(a.y, b.z), f64_mul(a.z, b.y)),\n"
        "    f64_sub(f64_mul(a.z, b.x), f64_mul(a.x, b.z)),\n"
        "    f64_sub(f64_mul(a.x, b.y), f64_mul(a.y, b.x))\n"
        "  );\n"
        "}\n"
        "fn f64_gamma_m1(u2_c2: vec2<u32>) -> vec2<u32> {\n"
        "  // Cancellation-free gamma - 1 = (u^2/c^2) / (1 + sqrt(1 + u^2/c^2))\n"
        "  let g = f64_sqrt(f64_add(F64_ONE, u2_c2));\n"
        "  return f64_div(u2_c2, f64_add(F64_ONE, g));\n"
        "}\n"
        "fn f64_gamma_from_u(u: Vec3f64, inv_c2: vec2<u32>) -> vec2<u32> {\n"
        "  let u2_c2 = f64_mul(v3d_dot(u, u), inv_c2);\n"
        "  return f64_add(F64_ONE, f64_gamma_m1(u2_c2));\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn accel_vay_boris_step(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= ap.n_particles) { return; }\n"
        "  if (!(ap.c_light > 0.0) || !(ap.inv_c2 > 0.0)) { return; }\n"
        "  let pq = pos_qm[i];\n"
        "  let ug = u_gamma[i];\n"
        "  var x = v3d_from_f32(pq.xyz);\n"
        "  let qm = f64_from_f32(pq.w);\n"
        "  var u = v3d_from_f32(ug.xyz);\n"
        "  let E = v3d_from_f32(ap.e_field.xyz);\n"
        "  let B = v3d_from_f32(ap.b_field.xyz);\n"
        "  let nsub = max(1u, ap.n_substeps);\n"
        "  let dt = f64_div(f64_from_f32(ap.dt), f64_from_f32(f32(nsub)));\n"
        "  let half_dt = f64_mul(F64_HALF, dt);\n"
        "  let half_dt_qm = f64_mul(half_dt, qm);\n"
        "  let e_kick = v3d_scale(E, half_dt_qm);\n"
        "  let c_f64 = f64_from_f32(ap.c_light);\n"
        "  let inv_c = f64_div(F64_ONE, c_f64);\n"
        "  let inv_c2 = f64_div(F64_ONE, f64_mul(c_f64, c_f64));\n"
        "  for (var s: u32 = 0u; s < nsub; s = s + 1u) {\n"
        "    let gam0 = f64_gamma_from_u(u, inv_c2);\n"
        "    // Symplectic kick-drift-kick: first half drift in 53-bit sf64\n"
        "    x = v3d_add(x, v3d_scale(u, f64_div(half_dt, gam0)));\n"
        "    if (ap.pusher_mode == 0u) {\n"
        "      // Vay (2008) Lorentz-invariant relativistic pusher in full 53-bit sf64\n"
        "      let tau = v3d_scale(B, half_dt_qm);\n"
        "      let u_over_g0 = v3d_scale(u, f64_div(F64_ONE, gam0));\n"
        "      let u_half = v3d_add(v3d_add(u, e_kick), v3d_cross(u_over_g0, tau));\n"
        "      let u_prime = v3d_add(u_half, e_kick);\n"
        "      let gam_p2 = f64_add(F64_ONE, f64_mul(v3d_dot(u_prime, u_prime), inv_c2));\n"
        "      let tau2 = v3d_dot(tau, tau);\n"
        "      let u_star = f64_mul(v3d_dot(u_prime, tau), inv_c);\n"
        "      let sig = f64_sub(gam_p2, tau2);\n"
        "      let q_term = f64_add(tau2, f64_mul(u_star, u_star));\n"
        "      let disc = f64_sqrt(f64_add(f64_mul(sig, sig), f64_mul(F64_FOUR, q_term)));\n"
        "      // Cancellation-free positive root for gam_new^2\n"
        "      let gam_new2 = select(\n"
        "        f64_div(f64_mul(F64_TWO, q_term), f64_sub(disc, sig)),\n"
        "        f64_mul(F64_HALF, f64_add(sig, disc)),\n"
        "        !f64_neg_bit(sig)\n"
        "      );\n"
        "      let gam_new = f64_sqrt(gam_new2);\n"
        "      let t_vec = v3d_scale(tau, f64_div(F64_ONE, gam_new));\n"
        "      let s_fac = f64_div(F64_ONE, f64_add(F64_ONE, v3d_dot(t_vec, t_vec)));\n"
        "      let u_dot_t = v3d_dot(u_prime, t_vec);\n"
        "      let num = v3d_add(v3d_add(u_prime, v3d_scale(t_vec, u_dot_t)), v3d_cross(u_prime, t_vec));\n"
        "      u = v3d_scale(num, s_fac);\n"
        "    } else {\n"
        "      // Boris relativistic pusher (exact orthogonal rotation in 53-bit sf64)\n"
        "      let u_minus = v3d_add(u, e_kick);\n"
        "      let gam_m = f64_gamma_from_u(u_minus, inv_c2);\n"
        "      let t_vec = v3d_scale(B, f64_div(half_dt_qm, gam_m));\n"
        "      let s_vec = v3d_scale(t_vec, f64_div(F64_TWO, f64_add(F64_ONE, v3d_dot(t_vec, t_vec))));\n"
        "      let u_prime = v3d_add(u_minus, v3d_cross(u_minus, t_vec));\n"
        "      let u_plus = v3d_add(u_minus, v3d_cross(u_prime, s_vec));\n"
        "      u = v3d_add(u_plus, e_kick);\n"
        "    }\n"
        "    let gam1 = f64_gamma_from_u(u, inv_c2);\n"
        "    // Second half drift\n"
        "    x = v3d_add(x, v3d_scale(u, f64_div(half_dt, gam1)));\n"
        "  }\n"
        "  let gam_final = f64_gamma_from_u(u, inv_c2);\n"
        "  pos_qm[i] = vec4<f32>(v3d_to_f32(x), pq.w);\n"
        "  u_gamma[i] = vec4<f32>(v3d_to_f32(u), f64_to_f32(gam_final));\n"
        "}\n\n"
        "var<workgroup> sh_beam: array<vec4<f32>, 64>;\n\n"
        "fn safe_vec3_len(v: vec3<f32>) -> f32 {\n"
        "  let m = max(max(abs(v.x), abs(v.y)), abs(v.z));\n"
        "  if (m <= 0.0) { return 0.0; }\n"
        "  let s = v / m;\n"
        "  return m * sqrt(dot(s, s));\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn accel_beam_reduce_pass1(\n"
        "  @builtin(global_invocation_id) gid: vec3<u32>,\n"
        "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
        "  @builtin(workgroup_id) wid: vec3<u32>\n"
        ") {\n"
        "  let i = gid.x; let tid = lid.x;\n"
        "  var v = vec4<f32>(0.0);\n"
        "  if (i < ap.n_particles) {\n"
        "    let ug = u_gamma[i];\n"
        "    let r2 = dot(pos_qm[i].xyz, pos_qm[i].xyz);\n"
        "    v = vec4<f32>(ug.w, r2, safe_vec3_len(ug.xyz), 1.0);\n"
        "  }\n"
        "  sh_beam[tid] = v;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_beam[tid] = sh_beam[tid] + sh_beam[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { beam_partials[wid.x] = sh_beam[0]; }\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn accel_beam_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {\n"
        "  let tid = lid.x;\n"
        "  var acc = vec4<f32>(0.0);\n"
        "  for (var i = tid; i < ap.num_groups; i = i + 64u) {\n"
        "    acc = acc + beam_partials[i];\n"
        "  }\n"
        "  sh_beam[tid] = acc;\n"
        "  workgroupBarrier();\n"
        "  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
        "    if (tid < s) { sh_beam[tid] = sh_beam[tid] + sh_beam[tid + s]; }\n"
        "    workgroupBarrier();\n"
        "  }\n"
        "  if (tid == 0u) { beam_partials[0] = sh_beam[0]; }\n"
        "}\n",
        wg, wg, wg
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 5. Phase-Segregated Helmholtz Free-Energy EOS WGSL Emitter + C^1 Cavitation
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_helmholtz_phase_eos_wgsl(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->helmholtz_F_expr || !spec->helmholtz_P_expr ||
        !spec->helmholtz_S_expr || !spec->helmholtz_muX_expr ||
        !spec->helmholtz_dPdV_expr || !spec->helmholtz_dPdT_expr ||
        !spec->helmholtz_dSdV_expr) {
        return EWGSL_ERR_INVALID_ARG;
    }
    uint32_t wg = spec->workgroup_size_1d ? spec->workgroup_size_1d : 64u;
    EshkolWgslStatus st;

    fac_cat(out,
        "// Auto-emitted by eshkol_facilities_emitter.c from facilities_laws.esk\n"
        "// Phase-Segregated Helmholtz Free-Energy EOS F(V, T, X) via Eshkol Symbolic AD\n"
        "// Exact Maxwell relation (dP/dT)_V == (dS/dV)_T + C^1 smooth cavitation regularization.\n\n"
        "struct HelmholtzParams {\n"
        "  count: u32,\n"
        "  pad0: u32,\n"
        "  pad1: u32,\n"
        "  pad2: u32,\n"
        "  R_g: f32,\n"
        "  c_v: f32,\n"
        "  T_ref: f32,\n"
        "  a0: f32,\n"
        "  a1: f32,\n"
        "  b0: f32,\n"
        "  b1: f32,\n"
        "  w_mix: f32,\n"
        "  p_cav_min: f32,\n"
        "  p_cav_onset: f32,\n"
        "  k_floor: f32,\n"
        "  pad3: f32,\n"
        "};\n\n"
        "fn eshkol_helmholtz_F(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return "
    );
    st = eshkol_wgsl_emit_expr(spec->helmholtz_F_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_P(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_P_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_S(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_S_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_muX(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_muX_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_dPdV(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_dPdV_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_dPdT(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_dPdT_expr, NULL, out);
    if (st != EWGSL_OK) return st;

    fac_cat(out, ";\n}\n\nfn eshkol_helmholtz_dSdV(V: f32, T: f32, X: f32, R_g: f32, c_v: f32, T_ref: f32, a0: f32, a1: f32, b0: f32, b1: f32, w_mix: f32) -> f32 {\n  return ");
    st = eshkol_wgsl_emit_expr(spec->helmholtz_dSdV_expr, NULL, out);
    if (st != EWGSL_OK) return st;
    fac_cat(out, ";\n}\n\n");

    fac_cat(out, FAC_SF64_LIB);

    fac_fmt(out,
        "// === MODULE: helmholtz_phase_eos ===\n"
        "@group(0) @binding(0) var<uniform> hp: HelmholtzParams;\n"
        "// state_vtx[i] = vec4<f32>(V, T, X, pad)\n"
        "@group(0) @binding(1) var<storage, read> state_vtx: array<vec4<f32>>;\n"
        "// thermo_out[i] = vec4<f32>(F, P_reg, S, e_int)\n"
        "@group(0) @binding(2) var<storage, read_write> thermo_out: array<vec4<f32>>;\n"
        "// diag_out[i]   = vec4<f32>(mu_X, K_reg, c2_reg, maxwell_err)\n"
        "@group(0) @binding(3) var<storage, read_write> diag_out: array<vec4<f32>>;\n\n"
        "fn is_f32_finite(x: f32) -> bool {\n"
        "  return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;\n"
        "}\n\n"
        "fn raw_p_sf64(V: vec2<u32>, T: vec2<u32>, Rg: vec2<u32>, a_eff: vec2<u32>, b_eff: vec2<u32>) -> vec2<u32> {\n"
        "  // 53-bit sf64 pressure evaluation eliminates critical spinodal cancellation\n"
        "  let vm = f64_sub(V, b_eff);\n"
        "  return f64_sub(f64_div(f64_mul(Rg, T), vm), f64_div(a_eff, f64_mul(V, V)));\n"
        "}\n\n"
        "fn raw_dpdv_sf64(V: vec2<u32>, T: vec2<u32>, Rg: vec2<u32>, a_eff: vec2<u32>, b_eff: vec2<u32>) -> vec2<u32> {\n"
        "  let vm = f64_sub(V, b_eff);\n"
        "  let t1 = f64_neg(f64_div(f64_mul(Rg, T), f64_mul(vm, vm)));\n"
        "  let v3 = f64_mul(f64_mul(V, V), V);\n"
        "  let t2 = f64_div(f64_mul(F64_TWO, a_eff), v3);\n"
        "  return f64_add(t1, t2);\n"
        "}\n\n"
        "struct CavOnset64 {\n"
        "  has_onset: bool,\n"
        "  all_cav: bool,\n"
        "  v_onset: vec2<u32>,\n"
        "};\n\n"
        "fn find_cavitation_onset_sf64(T: vec2<u32>, Rg: vec2<u32>, a_eff: vec2<u32>, b_eff: vec2<u32>) -> CavOnset64 {\n"
        "  let k_floor = f64_from_f32(hp.k_floor);\n"
        "  let p_onset = f64_from_f32(hp.p_cav_onset);\n"
        "  let v_crit = f64_mul(F64_THREE, b_eff);\n"
        "  let p_crit = raw_p_sf64(v_crit, T, Rg, a_eff, b_eff);\n"
        "  let k_crit = f64_neg(f64_mul(v_crit, raw_dpdv_sf64(v_crit, T, Rg, a_eff, b_eff)));\n"
        "  if (!f64_gt(a_eff, F64_ZERO) || (f64_gt(k_crit, k_floor) && f64_gt(p_crit, p_onset))) {\n"
        "    return CavOnset64(false, false, F64_1E30);\n"
        "  }\n"
        "  let lo0 = f64_mul(b_eff, F64_1P0002);\n"
        "  let p_lo0 = raw_p_sf64(lo0, T, Rg, a_eff, b_eff);\n"
        "  let k_lo0 = f64_neg(f64_mul(lo0, raw_dpdv_sf64(lo0, T, Rg, a_eff, b_eff)));\n"
        "  if (!(f64_gt(k_lo0, k_floor) && f64_gt(p_lo0, p_onset))) {\n"
        "    // Entire [lo0, +inf) lies on the single smooth regularized branch (exact C^1 everywhere)\n"
        "    return CavOnset64(true, true, lo0);\n"
        "  }\n"
        "  var lo = lo0;\n"
        "  var hi = v_crit;\n"
        "  for (var it: u32 = 0u; it < 48u; it = it + 1u) {\n"
        "    let mid = f64_mul(F64_HALF, f64_add(lo, hi));\n"
        "    let pm = raw_p_sf64(mid, T, Rg, a_eff, b_eff);\n"
        "    let km = f64_neg(f64_mul(mid, raw_dpdv_sf64(mid, T, Rg, a_eff, b_eff)));\n"
        "    let ok = f64_gt(km, k_floor) && f64_gt(pm, p_onset);\n"
        "    lo = select(lo, mid, ok);\n"
        "    hi = select(mid, hi, ok);\n"
        "  }\n"
        "  return CavOnset64(true, false, lo);\n"
        "}\n\n"
        "@compute @workgroup_size(%u)\n"
        "fn helmholtz_eos_eval_batch(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
        "  let i = gid.x;\n"
        "  if (i >= hp.count) { return; }\n"
        "  let st = state_vtx[i];\n"
        "  // Explicit NaN / non-finite propagation guard (WGSL clamp/max would swallow NaN)\n"
        "  if (!is_f32_finite(st.x) || !is_f32_finite(st.y) || !is_f32_finite(st.z)) {\n"
        "    var qnan_bits: u32 = 0x7FC00000u;\n"
        "    let qnan = bitcast<f32>(qnan_bits);\n"
        "    thermo_out[i] = vec4<f32>(qnan, qnan, qnan, qnan);\n"
        "    diag_out[i] = vec4<f32>(qnan, qnan, qnan, qnan);\n"
        "    return;\n"
        "  }\n"
        "  // Unified [1e-9, 1 - 1e-9] clamp in 53-bit sf64 (exact parity with Float64 reference)\n"
        "  let X64 = f64_min(F64_1M1E_9, f64_max(F64_1E_9, f64_from_f32(st.z)));\n"
        "  let omX64 = f64_sub(F64_ONE, X64);\n"
        "  let Rg64 = f64_from_f32(hp.R_g);\n"
        "  let a0_64 = f64_from_f32(hp.a0); let a1_64 = f64_from_f32(hp.a1);\n"
        "  let b0_64 = f64_from_f32(hp.b0); let b1_64 = f64_from_f32(hp.b1);\n"
        "  let a_eff64 = f64_add(a0_64, f64_mul(a1_64, X64));\n"
        "  let b_eff64 = f64_max(f64_add(b0_64, f64_mul(b1_64, X64)), F64_1E_9);\n"
        "  let lo0_64 = f64_mul(b_eff64, F64_1P0002);\n"
        "  let V64 = f64_max(f64_from_f32(st.x), lo0_64);\n"
        "  let T64 = f64_max(f64_from_f32(st.y), F64_ONE);\n"
        "  let V = f64_to_f32(V64);\n"
        "  let T = f64_to_f32(T64);\n"
        "  let X = f64_to_f32(X64);\n"
        "  let omX = f64_to_f32(omX64);\n"
        "  var F: f32;\n"
        "  var S: f32;\n"
        "  var mu_X: f32;\n"
        "  if (X <= 0.999999) {\n"
        "    F = eshkol_helmholtz_F(V, T, X, hp.R_g, hp.c_v, hp.T_ref, hp.a0, hp.a1, hp.b0, hp.b1, hp.w_mix);\n"
        "    S = eshkol_helmholtz_S(V, T, X, hp.R_g, hp.c_v, hp.T_ref, hp.a0, hp.a1, hp.b0, hp.b1, hp.w_mix);\n"
        "    mu_X = eshkol_helmholtz_muX(V, T, X, hp.R_g, hp.c_v, hp.T_ref, hp.a0, hp.a1, hp.b0, hp.b1, hp.w_mix);\n"
        "  } else {\n"
        "    // Near X = 1 - 1e-9 where f32(1 - X) rounds to 0, use exact sf64 omX >= 1e-9\n"
        "    let vm_f = f64_to_f32(f64_sub(V64, b_eff64));\n"
        "    let a_f = f64_to_f32(a_eff64);\n"
        "    let mix_ent = X * log(X) + omX * log(omX);\n"
        "    F = -hp.R_g * T * log(vm_f) - a_f / V - hp.c_v * T * log(T / hp.T_ref) + hp.R_g * T * mix_ent + hp.w_mix * X * omX;\n"
        "    S = hp.R_g * log(vm_f) + hp.c_v * (log(T / hp.T_ref) + 1.0) - hp.R_g * mix_ent;\n"
        "    mu_X = (hp.R_g * T * hp.b1) / vm_f - hp.a1 / V + hp.R_g * T * log(X / omX) + hp.w_mix * (omX - X);\n"
        "  }\n"
        "  let e_int = F + T * S;\n"
        "  let dPdT = eshkol_helmholtz_dPdT(V, T, X, hp.R_g, hp.c_v, hp.T_ref, hp.a0, hp.a1, hp.b0, hp.b1, hp.w_mix);\n"
        "  let dSdV = eshkol_helmholtz_dSdV(V, T, X, hp.R_g, hp.c_v, hp.T_ref, hp.a0, hp.a1, hp.b0, hp.b1, hp.w_mix);\n"
        "  let maxwell_err = abs(dPdT - dSdV);\n"
        "  let cav = find_cavitation_onset_sf64(T64, Rg64, a_eff64, b_eff64);\n"
        "  var P_reg64 = raw_p_sf64(V64, T64, Rg64, a_eff64, b_eff64);\n"
        "  var dPdV_reg64 = raw_dpdv_sf64(V64, T64, Rg64, a_eff64, b_eff64);\n"
        "  if (cav.has_onset && (cav.all_cav || f64_gt(V64, cav.v_onset))) {\n"
        "    let v0 = cav.v_onset;\n"
        "    let p0 = raw_p_sf64(v0, T64, Rg64, a_eff64, b_eff64);\n"
        "    let s0_raw = f64_neg(raw_dpdv_sf64(v0, T64, Rg64, a_eff64, b_eff64));\n"
        "    let s0 = f64_max(s0_raw, f64_div(f64_from_f32(hp.k_floor), v0));\n"
        "    let p_margin = f64_max(F64_ONE, f64_mul(F64_0P05, f64_abs(p0)));\n"
        "    let p_floor = f64_min(f64_from_f32(hp.p_cav_min), f64_sub(p0, p_margin));\n"
        "    let dp = f64_max(f64_sub(p0, p_floor), F64_ONE);\n"
        "    let dv = f64_max(f64_sub(V64, v0), F64_ZERO);\n"
        "    let u = f64_add(F64_ONE, f64_mul(f64_div(s0, dp), dv));\n"
        "    P_reg64 = f64_add(p_floor, f64_div(dp, u));\n"
        "    dPdV_reg64 = f64_neg(f64_div(s0, f64_mul(u, u)));\n"
        "  }\n"
        "  let K_reg64 = f64_neg(f64_mul(V64, dPdV_reg64));\n"
        "  let c2_reg64 = f64_mul(V64, K_reg64);\n"
        "  thermo_out[i] = vec4<f32>(F, f64_to_f32(P_reg64), S, e_int);\n"
        "  diag_out[i] = vec4<f32>(mu_X, f64_to_f32(K_reg64), f64_to_f32(c2_reg64), maxwell_err);\n"
        "}\n",
        wg
    );

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * 6. Portable C99 (-ffp-contract=off) FP64 Reference Header Emitter
 * ========================================================================== */

EshkolWgslStatus eshkol_emit_facilities_c99(
    const EshkolFacilitiesSpec* spec,
    EshkolWgslBuf* out
) {
    if (!spec || !out || !spec->helmholtz_F_expr) return EWGSL_ERR_INVALID_ARG;
    EshkolWgslStatus st;

    fac_cat(out,
        "/* Auto-emitted portable C99 (-ffp-contract=off) facility & Helmholtz EOS laws */\n"
        "#ifndef ULG_FACILITIES_EMITTED_C99_H\n"
        "#define ULG_FACILITIES_EMITTED_C99_H\n"
        "#include <math.h>\n\n"
    );

    fac_cat(out, "static inline double eshkol_c99_fvm_ideal_pressure(double rho, double e_int, double gamma) { return ");
    st = fac_emit_c99_expr(spec->fvm_ideal_p_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_fvm_sound_speed(double gamma, double p, double rho) { return ");
    st = fac_emit_c99_expr(spec->fvm_sound_c_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_fvm_vanleer(double r) { return ");
    st = fac_emit_c99_expr(spec->fvm_vanleer_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_fvm_hllc_sstar(double p_l, double p_r, double rho_l, double rho_r, double u_l, double u_r, double s_l, double s_r) { return ");
    st = fac_emit_c99_expr(spec->fvm_hllc_sstar_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_nuc_fission_src(double nu_sigf_g, double phi_g, double chi_g) { return ");
    st = fac_emit_c99_expr(spec->nuc_fiss_src_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_nuc_prec_decay(double c_old, double dt, double lam_i, double beta_i, double fission_rate) { return ");
    st = fac_emit_c99_expr(spec->nuc_prec_decay_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_nuc_keff_update(double k_old, double fiss_new, double fiss_old) { return ");
    st = fac_emit_c99_expr(spec->nuc_keff_upd_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_arrhenius_rate(double A_pre, double T, double b_exp, double Ea_R) { return ");
    st = fac_emit_c99_expr(spec->chem_arrhenius_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_rosenbrock2_gamma(double unit_one) { return ");
    st = fac_emit_c99_expr(spec->chem_ros2_gamma_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_rel_gamma(double u2, double inv_c2) { return ");
    st = fac_emit_c99_expr(spec->accel_gamma_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_lorentz_kick_half(double u_in, double q_over_m, double dt, double e_field) { return ");
    st = fac_emit_c99_expr(spec->accel_kick_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n\n");

    const char* hel_voids = "(void)V;(void)T;(void)X;(void)R_g;(void)c_v;(void)T_ref;(void)a0;(void)a1;(void)b0;(void)b1;(void)w_mix; ";

    fac_cat(out, "static inline double eshkol_c99_helmholtz_F(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_F_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_P(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_P_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_S(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_S_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_muX(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_muX_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_dPdV(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_dPdV_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_dPdT(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_dPdT_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n");

    fac_cat(out, "static inline double eshkol_c99_helmholtz_dSdV(double V, double T, double X, double R_g, double c_v, double T_ref, double a0, double a1, double b0, double b1, double w_mix) { ");
    fac_cat(out, hel_voids); fac_cat(out, "return ");
    st = fac_emit_c99_expr(spec->helmholtz_dSdV_expr, out); if (st != EWGSL_OK) return st;
    fac_cat(out, "; }\n\n#endif /* ULG_FACILITIES_EMITTED_C99_H */\n");

    return out->oom ? EWGSL_ERR_ALLOC : EWGSL_OK;
}

/* ============================================================================
 * Heap-Allocated Convenience Wrappers
 * ========================================================================== */

static char* fac_compile_helper(
    const char* esk_source,
    EshkolWgslStatus (*emit_fn)(const EshkolFacilitiesSpec*, EshkolWgslBuf*)
) {
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolFacilitiesSpec sp;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    if (eshkol_fac_spec_from_esk(&arena, esk_source, &sp) == EWGSL_OK &&
        emit_fn(&sp, &buf) == EWGSL_OK && !buf.oom) {
        eshkol_sym_arena_free(&arena);
        return buf.data;
    }
    eshkol_wgsl_buf_free(&buf);
    eshkol_sym_arena_free(&arena);
    return NULL;
}

char* eshkol_fac_compile_fvm_wgsl_alloc(const char* esk_source) {
    return fac_compile_helper(esk_source, eshkol_emit_fvm_hllc_wgsl);
}

char* eshkol_fac_compile_neutronics_wgsl_alloc(const char* esk_source) {
    return fac_compile_helper(esk_source, eshkol_emit_neutronics_6group_wgsl);
}

char* eshkol_fac_compile_chem_wgsl_alloc(const char* esk_source) {
    return fac_compile_helper(esk_source, eshkol_emit_stiff_chem_rosenbrock_wgsl);
}

char* eshkol_fac_compile_accel_wgsl_alloc(const char* esk_source) {
    return fac_compile_helper(esk_source, eshkol_emit_accel_vay_boris_wgsl);
}

char* eshkol_fac_compile_helmholtz_wgsl_alloc(const char* esk_source) {
    return fac_compile_helper(esk_source, eshkol_emit_helmholtz_phase_eos_wgsl);
}
