/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Generalized Ozaki Scheme II (arXiv:2609.37693 — Mazumder, Calotoiu, Hoefler)
 * Portable C11 implementation (no __int128 required; exact 256-bit CRT).
 */

#include "eshkol/backend/gpu/ozaki_scheme.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

const int ESHKOL_OZAKI_COPRIME_MODULI[ESHKOL_OZAKI_MAX_MODULI_POOL] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
    223, 217, 211, 199, 197, 193, 191, 181, 179, 173,
    167, 163, 157, 151, 149, 139, 137, 131, 127, 113,
    109, 107, 103, 101,  97,  89,  83,  79,  73,  71,
     67,  61,  59,  53,  47,  43,  41,  37,  29
};

/* ============================================================================
 * Exact 256-bit unsigned integer arithmetic (4 x 64-bit little-endian limbs)
 * ============================================================================ */

typedef struct {
    uint64_t w[4]; /* w[0] = LSB, w[3] = MSB */
} U256;

static U256 u256_from_u64(uint64_t v) {
    U256 r;
    r.w[0] = v; r.w[1] = 0; r.w[2] = 0; r.w[3] = 0;
    return r;
}

/* Multiply U256 by uint32_t; returns carry out (non-zero => overflow). */
static uint64_t u256_mul_u32(U256* a, uint32_t m) {
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        /* Portable 64x32 -> 96 bit multiply without __int128. */
        uint64_t lo = a->w[i] & 0xFFFFFFFFULL;
        uint64_t hi = a->w[i] >> 32;
        uint64_t p0 = lo * (uint64_t)m + carry;
        uint64_t p1 = hi * (uint64_t)m + (p0 >> 32);
        a->w[i] = (p0 & 0xFFFFFFFFULL) | (p1 << 32);
        carry = p1 >> 32;
    }
    return carry;
}

/* Divide U256 by uint32_t (m > 0); returns remainder. */
static uint32_t u256_divmod_u32(const U256* a, uint32_t m, U256* q_out) {
    uint64_t rem = 0;
    U256 q = u256_from_u64(0);
    for (int i = 3; i >= 0; --i) {
        /* Two 32-bit half-steps so (rem << 32 | half) < 2^64. */
        uint64_t hi = (rem << 32) | (a->w[i] >> 32);
        uint64_t qhi = hi / (uint64_t)m;
        rem = hi % (uint64_t)m;
        uint64_t lo = (rem << 32) | (a->w[i] & 0xFFFFFFFFULL);
        uint64_t qlo = lo / (uint64_t)m;
        rem = lo % (uint64_t)m;
        q.w[i] = (qhi << 32) | qlo;
    }
    if (q_out) *q_out = q;
    return (uint32_t)rem;
}

static int u256_cmp(const U256* a, const U256* b) {
    for (int i = 3; i >= 0; --i) {
        if (a->w[i] < b->w[i]) return -1;
        if (a->w[i] > b->w[i]) return 1;
    }
    return 0;
}

/* Assumes a >= b. */
static U256 u256_sub(const U256* a, const U256* b) {
    U256 r;
    uint64_t borrow = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t sub = b->w[i] + borrow;
        uint64_t next_borrow = (sub < b->w[i]) || (a->w[i] < sub) ? 1ULL : 0ULL;
        r.w[i] = a->w[i] - sub;
        borrow = next_borrow;
    }
    return r;
}

static double u256_to_double(const U256* a) {
    /* ldexp(1.0, 64) == 2^64 exact in IEEE-754 double. */
    const double two64 = 18446744073709551616.0;
    double v = (double)a->w[3];
    v = v * two64 + (double)a->w[2];
    v = v * two64 + (double)a->w[1];
    v = v * two64 + (double)a->w[0];
    return v;
}

/* Convert an exact non-negative integer double d < 2^256 into U256. */
static U256 u256_from_exact_double(double d) {
    U256 r = u256_from_u64(0);
    if (d <= 0.0 || !isfinite(d)) return r;
    int exp = 0;
    double frac = frexp(d, &exp); /* d = frac * 2^exp, 0.5 <= frac < 1 */
    if (exp <= 0) return r;
    /* Extract 53-bit significand as uint64_t: sig = frac * 2^53. */
    uint64_t sig = (uint64_t)ldexp(frac, 53);
    int shift = exp - 53;
    if (shift < 0) {
        if (-shift < 64) r.w[0] = sig >> (-shift);
        return r;
    }
    int limb = shift / 64;
    int bit = shift % 64;
    if (limb < 4) r.w[limb] |= (sig << bit);
    if (bit > 0 && limb + 1 < 4) r.w[limb + 1] |= (sig >> (64 - bit));
    return r;
}

/* Signed residual (a - b_dbl) as double, exact to 53 bits of the difference. */
static double u256_minus_exact_double(const U256* a, double b_dbl) {
    U256 b = u256_from_exact_double(b_dbl);
    int c = u256_cmp(a, &b);
    if (c == 0) return 0.0;
    if (c > 0) {
        U256 diff = u256_sub(a, &b);
        return u256_to_double(&diff);
    } else {
        U256 diff = u256_sub(&b, a);
        return -u256_to_double(&diff);
    }
}

static int64_t gcd_i64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static int64_t ext_gcd_i64(int64_t a, int64_t b, int64_t* x, int64_t* y) {
    if (a == 0) { *x = 0; *y = 1; return b; }
    int64_t x1 = 0, y1 = 0;
    int64_t g = ext_gcd_i64(b % a, a, &x1, &y1);
    *x = y1 - (b / a) * x1;
    *y = x1;
    return g;
}

static int mod_inv_i32(int64_t a, int64_t m) {
    int64_t x = 0, y = 0;
    int64_t g = ext_gcd_i64((a % m + m) % m, m, &x, &y);
    if (g != 1) return -1;
    return (int)((x % m + m) % m);
}

/* ============================================================================
 * 256-bit CRT Precomputation
 * ============================================================================ */

int eshkol_ozaki_precompute_crt_moduli(const int* moduli, int N,
                                       EshkolOzakiCRT256* out) {
    if (!moduli || !out || N < 2 || N > ESHKOL_OZAKI_MAX_CHANNELS) return -1;
    memset(out, 0, sizeof(*out));
    out->num_moduli = N;

    /* Validate positive & pairwise coprime, and compute P = prod(m_l) in U256. */
    U256 P = u256_from_u64(1);
    double log2P = 0.0;
    for (int l = 0; l < N; ++l) {
        int ml = moduli[l];
        if (ml < 2) return -1;
        for (int j = 0; j < l; ++j) {
            if (gcd_i64(ml, moduli[j]) != 1) return -1;
        }
        out->moduli[l] = ml;
        if (u256_mul_u32(&P, (uint32_t)ml) != 0) return -1; /* > 256 bits */
        log2P += log2((double)ml);
    }

    double P_dbl = u256_to_double(&P);
    out->P1 = P_dbl;
    out->P2 = u256_minus_exact_double(&P, P_dbl);
    out->Pinv = 1.0 / P_dbl;
    out->log2P = log2P;

    int bits_to_remove = 8 + (int)ceil(log2((double)N));
    if (bits_to_remove > 26) bits_to_remove = 26;
    double factor = (double)(1ULL << (bits_to_remove + 1)) + 1.0;

    for (int l = 0; l < N; ++l) {
        uint32_t p = (uint32_t)moduli[l];
        U256 Pp;
        (void)u256_divmod_u32(&P, p, &Pp);
        uint32_t Pp_mod_p = u256_divmod_u32(&Pp, p, NULL);
        int q = mod_inv_i32((int64_t)Pp_mod_p, (int64_t)p);
        if (q < 0) return -1;
        out->q[l] = q;

        U256 s = Pp;
        if (u256_mul_u32(&s, (uint32_t)q) != 0) return -1;
        double s_dbl = u256_to_double(&s);
        double t = factor * s_dbl;
        double sl1 = t - (t - s_dbl);
        out->sl1[l] = sl1;
        out->sl2[l] = u256_minus_exact_double(&s, sl1);

        /* Exact double-double split of P / m_l for fractional CRT:
         * w_l = centered_mod(r_l * q_l, m_l), k = rint(sum(w_l / m_l)),
         * C' = sum(w_l * (pm1_l + pm2_l)) - k * (P1 + P2). */
        double pm_dbl = u256_to_double(&Pp);
        out->pm1[l] = pm_dbl;
        out->pm2[l] = u256_minus_exact_double(&Pp, pm_dbl);
    }
    return 0;
}

int eshkol_ozaki_precompute_crt(int N, EshkolOzakiCRT256* out) {
    if (N < 2 || N > ESHKOL_OZAKI_MAX_CHANNELS || N > ESHKOL_OZAKI_MAX_MODULI_POOL)
        return -1;
    return eshkol_ozaki_precompute_crt_moduli(ESHKOL_OZAKI_COPRIME_MODULI, N, out);
}

/* ============================================================================
 * Combinatorial Multi-Format Scheme Selection (arXiv:2609.37693 Table I / IV)
 *
 * Exactness condition (Eq. 2 & III-C):
 *   For FP64 (53-bit significand), |A'B'| < K * 2^106, so CRT needs
 *   P = prod(m_l) > 2 * K * 2^106 = K * 2^107, i.e., log2(P) > 107 + log2(K).
 * ============================================================================ */

static void scheme_add_channel(EshkolOzakiScheme* s, int m,
                               EshkolOzakiFormKind form, int base) {
    if (s->num_channels >= ESHKOL_OZAKI_MAX_CHANNELS) return;
    EshkolOzakiChannel* ch = &s->channels[s->num_channels++];
    ch->modulus = m;
    ch->form = form;
    ch->base = base;
    ch->rank = (int)form;
    s->total_gemms += ch->rank;
    s->log2_P += log2((double)m);
}

int eshkol_ozaki_select_scheme(EshkolOzakiFormat format, uint64_t K,
                               EshkolOzakiScheme* out) {
    if (!out || K == 0) return -1;
    memset(out, 0, sizeof(*out));
    out->format = format;
    out->reduce_before_combine = 1; /* Always R |> C per arXiv:2609.37693 */

    const double required_bits = 107.0 + log2((double)K) + 0.5;

    switch (format) {
    case ESHKOL_OZAKI_FMT_INT8: {
        /* INT8 {-128..127} with INT32 accumulator: 1 GEMM per modulus <= 256.
         * Table I: Q=16 for K <= 2^16 (log2 P = 125.4), Q=18 for K <= 2^18. */
        if (K > (1ULL << 18)) return -1;
        int n = 0;
        double bits = 0.0;
        while (n < ESHKOL_OZAKI_MAX_CHANNELS && bits < required_bits) {
            int m = ESHKOL_OZAKI_COPRIME_MODULI[n++];
            scheme_add_channel(out, m, ESHKOL_OZAKI_FORM_ONE_LIMB, 1);
            bits = out->log2_P;
        }
        out->k_max = (uint64_t)floor(exp2(out->log2_P - 107.5));
        if (out->k_max < K) out->k_max = K;
        return 0;
    }

    case ESHKOL_OZAKI_FMT_FP8_E4M3:
    case ESHKOL_OZAKI_FMT_FP6_E2M3: {
        /* Section IV-A of arXiv:2609.37693: E4M3 and E2M3 share the same
         * optimal mixed 1-limb + 2-limb Toom-2 configurations above K=3236.
         * All moduli in kOneLimb + kToom2 are strictly pairwise coprime. */
        if (K > (1ULL << 18)) return -1;
        static const int kOneLimb[] = {
            32, 31, 29, 27, 25, 23, 19, 17, 13, 11, 7
        };
        static const int kToom2[] = {
            251, 241, 239, 233, 229, 227, 223, 211, 199, 197,
            193, 191, 181, 179, 173, 167, 163, 157, 151, 149
        };
        int toom_base = (K <= (1ULL << 16)) ? 16 : 13;
        int n_one = (int)(sizeof(kOneLimb) / sizeof(kOneLimb[0]));
        for (int i = 0; i < n_one && out->log2_P < required_bits; ++i) {
            double half = (double)(kOneLimb[i] / 2);
            if ((double)K * half * half < 16777216.0) {
                scheme_add_channel(out, kOneLimb[i], ESHKOL_OZAKI_FORM_ONE_LIMB, 1);
            }
        }
        int n_toom = (int)(sizeof(kToom2) / sizeof(kToom2[0]));
        for (int i = 0; i < n_toom && out->log2_P < required_bits; ++i) {
            scheme_add_channel(out, kToom2[i], ESHKOL_OZAKI_FORM_TOOM2, toom_base);
        }
        if (out->log2_P < required_bits) return -1;
        out->k_max = K;
        return 0;
    }

    case ESHKOL_OZAKI_FMT_FP4_E2M1: {
        /* Section IV-B of arXiv:2609.37693: E2M1 alphabet scaled by 2 is
         * {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}. Mixing 1-limb channels
         * (small coprime moduli <= 9) with per-channel-base Toom-2 channels
         * reaches Q=58..62 (vs 75 in OzII-FP4). */
        if (K > (1ULL << 18)) return -1;
        static const int kFp4One[] = { 9, 8, 7, 5 };
        static const int kFp4Toom[] = {
            139, 137, 131, 127, 113, 109, 107, 103, 101, 97,
             89,  83,  79,  73,  71,  67,  61,  59,  53, 47,
             43,  41,  37,  31,  29,  23,  19,  17
        };
        for (int i = 0; i < (int)(sizeof(kFp4One)/sizeof(kFp4One[0])) && out->log2_P < required_bits; ++i) {
            scheme_add_channel(out, kFp4One[i], ESHKOL_OZAKI_FORM_ONE_LIMB, 1);
        }
        for (int i = 0; i < (int)(sizeof(kFp4Toom)/sizeof(kFp4Toom[0])) && out->log2_P < required_bits; ++i) {
            int m = kFp4Toom[i];
            int base = (m > 120) ? 12 : (m > 80) ? 11 : 9;
            scheme_add_channel(out, m, ESHKOL_OZAKI_FORM_TOOM2, base);
        }
        if (out->log2_P < required_bits) return -1;
        out->k_max = K;
        return 0;
    }

    case ESHKOL_OZAKI_FMT_INT4: {
        /* Section IV-C of arXiv:2609.37693: INT4 {-8..7}, INT32 accumulator.
         * 1-limb channels up to 15, Toom-2 channels (base 15) up to 223.
         * Q=49..52 for K=2^12..2^18. */
        if (K > (1ULL << 18)) return -1;
        static const int kInt4One[] = { 16, 15, 13, 11, 7 };
        static const int kInt4Toom[] = {
            211, 199, 197, 193, 191, 181, 179, 173, 167, 163,
            157, 151, 149, 139, 137, 131, 127, 113, 109, 107
        };
        for (int i = 0; i < (int)(sizeof(kInt4One)/sizeof(kInt4One[0])) && out->log2_P < required_bits; ++i) {
            scheme_add_channel(out, kInt4One[i], ESHKOL_OZAKI_FORM_ONE_LIMB, 1);
        }
        for (int i = 0; i < (int)(sizeof(kInt4Toom)/sizeof(kInt4Toom[0])) && out->log2_P < required_bits; ++i) {
            scheme_add_channel(out, kInt4Toom[i], ESHKOL_OZAKI_FORM_TOOM2, 15);
        }
        if (out->log2_P < required_bits) return -1;
        out->k_max = K;
        return 0;
    }
    }
    return -1;
}

/* ============================================================================
 * Output Slab Geometry (Section V-B)
 * ============================================================================ */

void eshkol_ozaki_choose_slab_dims(uint64_t M, uint64_t N, int num_channels,
                                   size_t elem_bytes, size_t scratch_budget_bytes,
                                   uint64_t* out_slab_m, uint64_t* out_slab_n) {
    if (!out_slab_m || !out_slab_n) return;
    if (M == 0 || N == 0 || num_channels <= 0 || elem_bytes == 0) {
        *out_slab_m = M;
        *out_slab_n = N;
        return;
    }
    if (scratch_budget_bytes == 0) {
        /* Default 128 MiB bounded output-slab scratch budget. */
        scratch_budget_bytes = (size_t)128ULL * 1024ULL * 1024ULL;
    }
    size_t bytes_per_cell = (size_t)num_channels * elem_bytes;
    uint64_t max_cells = (uint64_t)(scratch_budget_bytes / bytes_per_cell);
    if (max_cells < 64) max_cells = 64;

    if (M <= max_cells / (N > 0 ? N : 1)) {
        *out_slab_m = M;
        *out_slab_n = N;
        return;
    }

    /* Square-ish slab aligned to 64-element tile multiples for Tensor Core /
     * simdgroup_matrix efficiency. */
    uint64_t side = (uint64_t)floor(sqrt((double)max_cells));
    side = (side / 64ULL) * 64ULL;
    if (side < 64ULL) side = 64ULL;

    uint64_t sm = (M < side) ? M : side;
    uint64_t sn = (N < side) ? N : side;
    /* Expand the other dimension if one dimension is smaller than side. */
    if (sm < side && sm > 0) {
        uint64_t expand_n = ((max_cells / sm) / 64ULL) * 64ULL;
        if (expand_n > sn) sn = (N < expand_n) ? N : expand_n;
    } else if (sn < side && sn > 0) {
        uint64_t expand_m = ((max_cells / sn) / 64ULL) * 64ULL;
        if (expand_m > sm) sm = (M < expand_m) ? M : expand_m;
    }
    if (sm == 0) sm = 1;
    if (sn == 0) sn = 1;
    *out_slab_m = sm;
    *out_slab_n = sn;
}

/* ============================================================================
 * Skewed-Row / Skewed-Column Dynamic-Range Guard (Section VIII-E)
 * ============================================================================ */

int eshkol_ozaki_check_operand_skew(const double* A, const double* B,
                                    uint64_t M, uint64_t K, uint64_t N,
                                    int max_skew_bits) {
    if (!A || !B || M == 0 || K == 0 || N == 0) return 1;
    if (max_skew_bits <= 0) max_skew_bits = 44; /* Leaves >= 9 bits of mantissa */

    /* Check per-row exponent spread of A (row-major M x K). */
    for (uint64_t i = 0; i < M; ++i) {
        int max_exp = -2048, min_exp = 2048;
        int has_nz = 0;
        const double* row = A + i * K;
        for (uint64_t k = 0; k < K; ++k) {
            double v = fabs(row[k]);
            if (!isfinite(v)) return 0;
            if (v == 0.0) continue;
            int e = 0;
            (void)frexp(v, &e);
            if (!has_nz || e > max_exp) max_exp = e;
            if (!has_nz || e < min_exp) min_exp = e;
            has_nz = 1;
        }
        if (has_nz && (max_exp - min_exp) > max_skew_bits) return 0;
    }

    /* Check per-col exponent spread of B (row-major K x N). */
    for (uint64_t j = 0; j < N; ++j) {
        int max_exp = -2048, min_exp = 2048;
        int has_nz = 0;
        for (uint64_t k = 0; k < K; ++k) {
            double v = fabs(B[k * N + j]);
            if (!isfinite(v)) return 0;
            if (v == 0.0) continue;
            int e = 0;
            (void)frexp(v, &e);
            if (!has_nz || e > max_exp) max_exp = e;
            if (!has_nz || e < min_exp) min_exp = e;
            has_nz = 1;
        }
        if (has_nz && (max_exp - min_exp) > max_skew_bits) return 0;
    }
    return 1;
}

/* ============================================================================
 * Hardware-Aware Precision Auto-Dispatch
 * ============================================================================ */

void eshkol_ozaki_select_backend_plan(EshkolOzakiArch arch,
                                      uint64_t M, uint64_t K, uint64_t N,
                                      double accuracy_budget,
                                      size_t scratch_budget_bytes,
                                      EshkolOzakiDispatchPlan* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->slab_m = M;
    out->slab_n = N;

    /* Small matrices don't amortize reduce/reconstruct overhead. */
    double flops = 2.0 * (double)M * (double)K * (double)N;
    if (K == 0 || K > (1ULL << 18) || flops < 2.0e8) {
        out->use_ozaki2 = 0;
        out->reason = "below Ozaki-II crossover or K > 2^18; use native FP64";
        return;
    }
    (void)accuracy_budget;

    EshkolOzakiFormat fmt = ESHKOL_OZAKI_FMT_INT8;
    const char* why = "INT8 Ozaki-II";

    switch (arch) {
    case ESHKOL_OZAKI_ARCH_METAL:
        fmt = ESHKOL_OZAKI_FMT_INT8;
        why = "Metal simdgroup_matrix/MPS K-adaptive Ozaki-II";
        break;
    case ESHKOL_OZAKI_ARCH_AMPERE:
        fmt = ESHKOL_OZAKI_FMT_INT8;
        why = "Ampere (sm_80/sm_86) INT8 Tensor Core Ozaki-II";
        break;
    case ESHKOL_OZAKI_ARCH_ADA:
        fmt = (K <= (1ULL << 14)) ? ESHKOL_OZAKI_FMT_FP8_E4M3 : ESHKOL_OZAKI_FMT_INT8;
        why = (fmt == ESHKOL_OZAKI_FMT_FP8_E4M3)
            ? "Ada (sm_89) FP8 E4M3 Toom-2 Ozaki-II"
            : "Ada (sm_89) INT8 Ozaki-II (large K)";
        break;
    case ESHKOL_OZAKI_ARCH_HOPPER:
        fmt = ESHKOL_OZAKI_FMT_INT8;
        why = "Hopper (sm_90) INT8 Ozaki-II";
        break;
    case ESHKOL_OZAKI_ARCH_BLACKWELL:
        /* sm_100 / sm_120 (B200 / RTX 5060 / RTX PRO 6000): FP8 Toom-2 (30 GEMMs)
         * or FP4 E2M1 Toom-2 (59 GEMMs) at large M,N,K. */
        fmt = (M >= 4096 && N >= 4096 && K <= (1ULL << 16))
            ? ESHKOL_OZAKI_FMT_FP4_E2M1
            : ESHKOL_OZAKI_FMT_FP8_E4M3;
        why = (fmt == ESHKOL_OZAKI_FMT_FP4_E2M1)
            ? "Blackwell (sm_100/sm_120) FP4 E2M1 Toom-2 Ozaki-II"
            : "Blackwell (sm_100/sm_120) FP8 E4M3 Toom-2 Ozaki-II";
        break;
    case ESHKOL_OZAKI_ARCH_B300:
        /* B300 (sm_103) cuts INT8 rate to 167 TOP/s; FP4/FP8 beat native up to 83x. */
        fmt = (M >= 2048 && N >= 2048)
            ? ESHKOL_OZAKI_FMT_FP4_E2M1
            : ESHKOL_OZAKI_FMT_FP8_E4M3;
        why = (fmt == ESHKOL_OZAKI_FMT_FP4_E2M1)
            ? "Blackwell B300 (sm_103) FP4 E2M1 Toom-2 Ozaki-II (INT8 throttled)"
            : "Blackwell B300 (sm_103) FP8 E4M3 Toom-2 Ozaki-II (INT8 throttled)";
        break;
    }

    EshkolOzakiScheme scheme;
    if (eshkol_ozaki_select_scheme(fmt, K, &scheme) != 0) {
        out->use_ozaki2 = 0;
        out->reason = "scheme selection failed; fall back to native FP64";
        return;
    }

    out->use_ozaki2 = 1;
    out->format = fmt;
    out->total_gemms = scheme.total_gemms;
    out->num_channels = scheme.num_channels;
    out->reason = why;

    eshkol_ozaki_choose_slab_dims(M, N, scheme.num_channels, sizeof(int32_t),
                                  scratch_budget_bytes,
                                  &out->slab_m, &out->slab_n);
}

/* ============================================================================
 * Portable Reference Execution of Any EshkolOzakiScheme (1-limb & Toom-2 R|>C)
 * ============================================================================ */

static int64_t centered_mod(int64_t x, int64_t m) {
    int64_t r = x % m;
    if (r < 0) r += m;
    if (r > m / 2) r -= m;
    return r;
}

static int64_t pos_mod(int64_t x, int64_t m) {
    int64_t r = x % m;
    return (r < 0) ? (r + m) : r;
}

static int ozaki_mul_size_overflow(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

int eshkol_ozaki_reference_matmul_f64(const EshkolOzakiScheme* scheme,
                                      const double* A, const double* B, double* C,
                                      uint64_t M, uint64_t K, uint64_t N) {
    if (!scheme || !A || !B || !C || M == 0 || K == 0 || N == 0) return -1;
    if (scheme->num_channels < 2 || scheme->num_channels > ESHKOL_OZAKI_MAX_CHANNELS)
        return -1;
    if (M > (uint64_t)SIZE_MAX || K > (uint64_t)SIZE_MAX || N > (uint64_t)SIZE_MAX)
        return -1;

    size_t mk = 0, kn = 0, mn = 0, tmp = 0;
    size_t n_mod = (size_t)scheme->num_channels;
    if (ozaki_mul_size_overflow((size_t)M, (size_t)K, &mk) ||
        ozaki_mul_size_overflow((size_t)K, (size_t)N, &kn) ||
        ozaki_mul_size_overflow((size_t)M, (size_t)N, &mn) ||
        ozaki_mul_size_overflow(n_mod, mk, &tmp) ||
        ozaki_mul_size_overflow(n_mod, kn, &tmp) ||
        ozaki_mul_size_overflow(mk, sizeof(int64_t), &tmp) ||
        ozaki_mul_size_overflow(kn, sizeof(int64_t), &tmp) ||
        ozaki_mul_size_overflow(mn, sizeof(double), &tmp)) {
        return -1;
    }

    /* Preserve IEEE-754 NaN/Inf semantics instead of corrupting via llround(ldexp(...)). */
    int has_nonfinite = 0;
    for (size_t idx = 0; idx < mk; ++idx) {
        if (!isfinite(A[idx])) { has_nonfinite = 1; break; }
    }
    if (!has_nonfinite) {
        for (size_t idx = 0; idx < kn; ++idx) {
            if (!isfinite(B[idx])) { has_nonfinite = 1; break; }
        }
    }
    if (has_nonfinite) {
        for (uint64_t i = 0; i < M; ++i) {
            for (uint64_t j = 0; j < N; ++j) {
                double sum = 0.0;
                for (uint64_t k = 0; k < K; ++k) {
                    sum += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = sum;
            }
        }
        return 0;
    }

    int moduli[ESHKOL_OZAKI_MAX_CHANNELS];
    for (int l = 0; l < scheme->num_channels; ++l) {
        moduli[l] = scheme->channels[l].modulus;
    }
    EshkolOzakiCRT256 crt;
    if (eshkol_ozaki_precompute_crt_moduli(moduli, scheme->num_channels, &crt) != 0)
        return -1;

    /* Scale exponent per row of A and per col of B (Section II-A, Eq. 1). */
    int* row_exp = (int*)calloc((size_t)M, sizeof(int));
    int* col_exp = (int*)calloc((size_t)N, sizeof(int));
    int64_t* Ai = (int64_t*)calloc(mk, sizeof(int64_t));
    int64_t* Bi = (int64_t*)calloc(kn, sizeof(int64_t));
    if (!row_exp || !col_exp || !Ai || !Bi) {
        free(row_exp); free(col_exp); free(Ai); free(Bi);
        return -1;
    }

    for (uint64_t i = 0; i < M; ++i) {
        double mx = 0.0;
        for (uint64_t k = 0; k < K; ++k) {
            double v = fabs(A[i * K + k]);
            if (v > mx) mx = v;
        }
        int e = 0;
        if (mx > 0.0) (void)frexp(mx, &e);
        row_exp[i] = 52 - e;
        for (uint64_t k = 0; k < K; ++k) {
            Ai[i * K + k] = (int64_t)llround(ldexp(A[i * K + k], row_exp[i]));
        }
    }

    for (uint64_t j = 0; j < N; ++j) {
        double mx = 0.0;
        for (uint64_t k = 0; k < K; ++k) {
            double v = fabs(B[k * N + j]);
            if (v > mx) mx = v;
        }
        int e = 0;
        if (mx > 0.0) (void)frexp(mx, &e);
        col_exp[j] = 52 - e;
        for (uint64_t k = 0; k < K; ++k) {
            Bi[k * N + j] = (int64_t)llround(ldexp(B[k * N + j], col_exp[j]));
        }
    }

    /* Accumulate fractional CRT in double-double per output element across channels. */
    double* acc_hi = (double*)calloc(mn, sizeof(double));
    double* acc_lo = (double*)calloc(mn, sizeof(double));
    double* acc_frac = (double*)calloc(mn, sizeof(double));
    if (!acc_hi || !acc_lo || !acc_frac) {
        free(row_exp); free(col_exp); free(Ai); free(Bi);
        free(acc_hi); free(acc_lo); free(acc_frac);
        return -1;
    }

    for (int l = 0; l < scheme->num_channels; ++l) {
        const EshkolOzakiChannel* ch = &scheme->channels[l];
        int64_t m = ch->modulus;
        int64_t b = ch->base;

        for (uint64_t i = 0; i < M; ++i) {
            for (uint64_t j = 0; j < N; ++j) {
                int64_t res = 0;
                if (ch->form == ESHKOL_OZAKI_FORM_ONE_LIMB) {
                    int64_t sum = 0;
                    for (uint64_t k = 0; k < K; ++k) {
                        int64_t a_r = centered_mod(Ai[i * K + k], m);
                        int64_t b_r = centered_mod(Bi[k * N + j], m);
                        sum += a_r * b_r;
                    }
                    res = pos_mod(sum, m);
                } else {
                    /* Toom-2 (rank 3) in R |> C reduction order:
                     * reduce W0, W1, W2 modulo m BEFORE combining! */
                    int64_t w0 = 0, w1 = 0, w2 = 0;
                    for (uint64_t k = 0; k < K; ++k) {
                        int64_t ar = centered_mod(Ai[i * K + k], m);
                        int64_t br = centered_mod(Bi[k * N + j], m);
                        int64_t a1 = (int64_t)llround((double)ar / (double)b);
                        int64_t a0 = ar - b * a1;
                        int64_t b1 = (int64_t)llround((double)br / (double)b);
                        int64_t b0 = br - b * b1;
                        w0 += a0 * b0;
                        w1 += a1 * b1;
                        w2 += (a0 + a1) * (b0 + b1);
                    }
                    /* R |> C: reduce each GEMM accumulator mod m FIRST. */
                    int64_t r0 = pos_mod(w0, m);
                    int64_t r1 = pos_mod(w1, m);
                    int64_t r2 = pos_mod(w2, m);
                    int64_t cross = pos_mod(r2 - r0 - r1, m);
                    int64_t b_mod = pos_mod(b, m);
                    int64_t b2_mod = pos_mod(b_mod * b_mod, m);
                    res = pos_mod(r0 + b_mod * cross + b2_mod * r1, m);
                }

                /* Fractional CRT: w_l = centered_mod(res * q_l, m_l) in [-m/2, m/2].
                 * Accumulate w_l / m_l for exact quotient k and w_l * (P / m_l)
                 * in double-double (TwoProd + TwoSum). */
                int64_t w = centered_mod(res * (int64_t)crt.q[l], m);
                double wd = (double)w;
                size_t idx = (size_t)(i * N + j);
                acc_frac[idx] += wd / (double)m;

                double p1 = wd * crt.pm1[l];
                double p1_err = fma(wd, crt.pm1[l], -p1);
                double p2 = wd * crt.pm2[l] + p1_err;
                double s = acc_hi[idx] + p1;
                double v = s - acc_hi[idx];
                double e = (acc_hi[idx] - (s - v)) + (p1 - v);
                acc_hi[idx] = s;
                acc_lo[idx] += e + p2;
            }
        }
    }

    /* Final CRT modular reduction by P = P1 + P2 and unscaling. */
    for (uint64_t i = 0; i < M; ++i) {
        for (uint64_t j = 0; j < N; ++j) {
            size_t idx = (size_t)(i * N + j);
            double hi = acc_hi[idx];
            double lo = acc_lo[idx];
            double k_est = rint(acc_frac[idx]);
            double kp1 = k_est * crt.P1;
            double kp1_err = fma(k_est, crt.P1, -kp1);
            double rem = (hi - kp1) + (lo - kp1_err - k_est * crt.P2);
            if (rem > 0.5 * crt.P1) rem -= crt.P1 + crt.P2;
            else if (rem < -0.5 * crt.P1) rem += crt.P1 + crt.P2;
            C[idx] = ldexp(rem, -(row_exp[i] + col_exp[j]));
        }
    }

    free(row_exp); free(col_exp); free(Ai); free(Bi);
    free(acc_hi); free(acc_lo); free(acc_frac);
    return 0;
}
