/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Generalized Ozaki Scheme II (arXiv:2609.37693 — Mazumder, Calotoiu, Hoefler)
 *
 * Provides:
 *   1. Exact 256-bit CRT constant precomputation (lifting the __int128 cap at
 *      N=16 / K<=4096 up to N=32 moduli and K=2^18=262,144+).
 *   2. Combinatorially optimal K-adaptive multi-format scheme tables for
 *      INT8, FP8 (E4M3), FP6 (E2M3), FP4 (E2M1), and INT4 with mixed
 *      1-limb and 2-limb Toom-Cook channels in R |> C reduction order.
 *   3. Output-slab tiling geometry and skewed-row dynamic-range guard
 *      (Section V-B and Section VIII-E of arXiv:2609.37693).
 *   4. Hardware-aware precision auto-dispatch across Apple Metal, Ampere,
 *      Ada/Hopper, and Blackwell (B200/B300/sm_120).
 */

#ifndef ESHKOL_BACKEND_GPU_OZAKI_SCHEME_H
#define ESHKOL_BACKEND_GPU_OZAKI_SCHEME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_OZAKI_MAX_CHANNELS 32
#define ESHKOL_OZAKI_MAX_MODULI_POOL 49

/* Canonical 49 pairwise-coprime moduli <= 256 (Ozaki et al. 2602.02549v1). */
extern const int ESHKOL_OZAKI_COPRIME_MODULI[ESHKOL_OZAKI_MAX_MODULI_POOL];

typedef enum {
    ESHKOL_OZAKI_FMT_INT8     = 0,  /* {-128..127}, INT32 accum, 1-limb */
    ESHKOL_OZAKI_FMT_FP8_E4M3 = 1,  /* E4M3, FP32 accum, 1-limb + 2-limb Toom */
    ESHKOL_OZAKI_FMT_FP6_E2M3 = 2,  /* E2M3, FP32 accum, 1-limb + 2-limb Toom */
    ESHKOL_OZAKI_FMT_FP4_E2M1 = 3,  /* E2M1, FP32 accum, 1-limb + 2-limb Toom */
    ESHKOL_OZAKI_FMT_INT4     = 4   /* {-8..7}, INT32 accum, 1-limb + 2-limb Toom */
} EshkolOzakiFormat;

typedef enum {
    ESHKOL_OZAKI_ARCH_METAL     = 0,
    ESHKOL_OZAKI_ARCH_AMPERE    = 1, /* sm_80 / sm_86 */
    ESHKOL_OZAKI_ARCH_ADA       = 2, /* sm_89 */
    ESHKOL_OZAKI_ARCH_HOPPER    = 3, /* sm_90 */
    ESHKOL_OZAKI_ARCH_BLACKWELL = 4, /* sm_100 / sm_120 */
    ESHKOL_OZAKI_ARCH_B300      = 5  /* sm_103 (throttled INT8, fast FP8/FP4) */
} EshkolOzakiArch;

typedef enum {
    ESHKOL_OZAKI_FORM_ONE_LIMB = 1, /* 1 GEMM: U0*V0 mod m */
    ESHKOL_OZAKI_FORM_TOOM2    = 3  /* 3 GEMMs (Toom-2 / Karatsuba, R |> C order):
                                     * a = a0 + b*a1, b_val = b0 + b*b1
                                     * W0 = a0*b0, W1 = a1*b1, W2 = (a0+a1)*(b0+b1)
                                     * ab = W0 + b*(W2 - W0 - W1) + b^2*W1 (mod m)
                                     * Reduce each W_k mod m BEFORE combining (R |> C). */
} EshkolOzakiFormKind;

typedef struct {
    int modulus;               /* Pairwise-coprime modulus m */
    EshkolOzakiFormKind form;  /* 1-limb (rank 1) or Toom-2 (rank 3) */
    int base;                  /* Limb base b (1 for 1-limb, >=2 for Toom-2) */
    int rank;                  /* Number of low-precision GEMMs for this channel (1 or 3) */
} EshkolOzakiChannel;

typedef struct {
    EshkolOzakiFormat format;
    uint64_t k_max;            /* Largest inner dimension K guaranteed exact */
    int num_channels;          /* Number of coprime moduli channels (<= 32) */
    int total_gemms;           /* Sum of channel.rank (Q in arXiv:2609.37693) */
    double log2_P;             /* Sum of log2(m_l) across all channels */
    int reduce_before_combine; /* 1 = R |> C epilogue order (required for FP8/FP6/FP4) */
    EshkolOzakiChannel channels[ESHKOL_OZAKI_MAX_CHANNELS];
} EshkolOzakiScheme;

typedef struct {
    int num_moduli;
    int moduli[ESHKOL_OZAKI_MAX_CHANNELS];
    double P1;                                     /* High part of P = prod(m_l) */
    double P2;                                     /* Exact residual P - P1 */
    double Pinv;                                   /* 1.0 / P */
    double log2P;                                  /* log2(P) */
    double sl1[ESHKOL_OZAKI_MAX_CHANNELS];         /* High Dekker split of (P/m_l)*q_l */
    double sl2[ESHKOL_OZAKI_MAX_CHANNELS];         /* Exact low residual of (P/m_l)*q_l */
    double pm1[ESHKOL_OZAKI_MAX_CHANNELS];         /* High split of P / m_l (for fractional CRT) */
    double pm2[ESHKOL_OZAKI_MAX_CHANNELS];         /* Exact low residual of P / m_l */
    int q[ESHKOL_OZAKI_MAX_CHANNELS];              /* (P / m_l)^{-1} mod m_l */
} EshkolOzakiCRT256;

typedef struct {
    int use_ozaki2;            /* 1 = use Ozaki-II, 0 = fall back to native FP64 */
    EshkolOzakiFormat format;  /* Selected low-precision format */
    int total_gemms;           /* Q from selected scheme */
    int num_channels;          /* Moduli count */
    uint64_t slab_m;           /* Output slab height B_M (Section V-B) */
    uint64_t slab_n;           /* Output slab width B_N (Section V-B) */
    const char* reason;        /* Human-readable dispatch rationale */
} EshkolOzakiDispatchPlan;

/**
 * @brief Exact 256-bit CRT constant precomputation for arbitrary coprime moduli.
 *        Handles up to ESHKOL_OZAKI_MAX_CHANNELS (32) moduli without overflow.
 * @return 0 on success, -1 on invalid arguments or non-coprime moduli.
 */
int eshkol_ozaki_precompute_crt_moduli(const int* moduli, int N,
                                       EshkolOzakiCRT256* out);

/**
 * @brief Convenience wrapper using the first N canonical moduli <= 256.
 */
int eshkol_ozaki_precompute_crt(int N, EshkolOzakiCRT256* out);

/**
 * @brief Select the minimum-Q exact Ozaki-II scheme for (format, K) from
 *        arXiv:2609.37693 Table I / Section IV.
 * @return 0 on success, -1 if K exceeds the format's supported exact range.
 */
int eshkol_ozaki_select_scheme(EshkolOzakiFormat format, uint64_t K,
                               EshkolOzakiScheme* out);

/**
 * @brief Compute bounded-memory output slab geometry (B_M, B_N) per Section V-B
 *        so peak scratch stays within scratch_budget_bytes.
 */
void eshkol_ozaki_choose_slab_dims(uint64_t M, uint64_t N, int num_channels,
                                   size_t elem_bytes, size_t scratch_budget_bytes,
                                   uint64_t* out_slab_m, uint64_t* out_slab_n);

/**
 * @brief Skewed-row / skewed-column dynamic-range guard (Section VIII-E).
 *        Returns 1 if operands are safe for Ozaki-II fixed-point row/col scaling,
 *        0 if intra-row or intra-col exponent skew exceeds max_skew_bits
 *        (caller should fall back to native FP64 or Ozaki-I).
 */
int eshkol_ozaki_check_operand_skew(const double* A, const double* B,
                                    uint64_t M, uint64_t K, uint64_t N,
                                    int max_skew_bits);

/**
 * @brief Hardware-aware precision & format auto-dispatch across Metal, Ampere,
 *        Ada, Hopper, Blackwell, and B300.
 */
void eshkol_ozaki_select_backend_plan(EshkolOzakiArch arch,
                                      uint64_t M, uint64_t K, uint64_t N,
                                      double accuracy_budget,
                                      size_t scratch_budget_bytes,
                                      EshkolOzakiDispatchPlan* out);

/**
 * @brief Portable CPU reference execution of any EshkolOzakiScheme (both 1-limb
 *        and Toom-2 R |> C channels + 256-bit CRT reconstruction). Used for
 *        bit-exact verification and testing of all 5 formats.
 * @return 0 on success, -1 on error.
 */
int eshkol_ozaki_reference_matmul_f64(const EshkolOzakiScheme* scheme,
                                      const double* A, const double* B, double* C,
                                      uint64_t M, uint64_t K, uint64_t N);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_BACKEND_GPU_OZAKI_SCHEME_H */
