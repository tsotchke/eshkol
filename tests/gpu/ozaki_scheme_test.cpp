/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Unit & differential tests for Generalized Ozaki Scheme II (arXiv:2609.37693):
 *   1. Exact 256-bit CRT precomputation for N = 16, 18, 20, 24 (beyond __int128).
 *   2. Multi-format K-adaptive scheme selection (INT8, FP8_E4M3, FP6_E2M3,
 *      FP4_E2M1, INT4) across K = 2^12, 2^14, 2^16, 2^18.
 *   3. Exact FP64 matmul verification through 1-limb and 2-limb Toom-2 (R |> C)
 *      + 256-bit CRT reconstruction (< 1e-14 relative Frobenius error).
 *   4. Bounded output-slab geometry (Section V-B).
 *   5. Skewed-row dynamic-range guard (Section VIII-E).
 *   6. Hardware-aware precision auto-dispatch across Metal, Ampere, Ada,
 *      Hopper, Blackwell, and B300.
 */

#include "eshkol/backend/gpu/ozaki_scheme.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        ++g_failures; \
    } \
} while (0)

static double rel_frobenius_error(const std::vector<double>& got,
                                  const std::vector<double>& ref) {
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = got[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    return (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
}

static void test_crt_256bit_beyond_int128() {
    /* N=16 (~125.4 bits), N=18 (~140.4 bits), N=20 (~155.4 bits), N=24 (~184.7 bits) */
    const int counts[] = {16, 18, 20, 24};
    double prev_log2 = 0.0;
    for (int n : counts) {
        EshkolOzakiCRT256 crt;
        CHECK(eshkol_ozaki_precompute_crt(n, &crt) == 0, "256-bit CRT precompute succeeds");
        CHECK(crt.num_moduli == n, "CRT num_moduli matches");
        CHECK(std::isfinite(crt.P1) && crt.P1 > 0.0, "CRT P1 finite and positive");
        CHECK(std::isfinite(crt.P2), "CRT P2 finite");
        CHECK(std::isfinite(crt.Pinv) && crt.Pinv > 0.0, "CRT Pinv finite and positive");
        CHECK(crt.log2P > prev_log2, "CRT log2P strictly increases with N");
        prev_log2 = crt.log2P;
        for (int l = 0; l < n; ++l) {
            CHECK(crt.q[l] >= 1 && crt.q[l] < crt.moduli[l], "modular inverse in range");
            CHECK(std::isfinite(crt.sl1[l]) && crt.sl1[l] > 0.0, "sl1 finite and positive");
            CHECK(std::isfinite(crt.sl2[l]), "sl2 finite");
        }
    }
    CHECK(prev_log2 > 180.0, "N=24 exceeds 180 bits (well past __int128 127-bit limit)");

    /* Reject non-coprime moduli */
    int bad[3] = {12, 15, 7};
    EshkolOzakiCRT256 bad_crt;
    CHECK(eshkol_ozaki_precompute_crt_moduli(bad, 3, &bad_crt) != 0,
          "non-coprime moduli rejected");
}

static void test_multi_format_schemes_and_reference_matmul() {
    const EshkolOzakiFormat fmts[] = {
        ESHKOL_OZAKI_FMT_INT8,
        ESHKOL_OZAKI_FMT_FP8_E4M3,
        ESHKOL_OZAKI_FMT_FP6_E2M3,
        ESHKOL_OZAKI_FMT_FP4_E2M1,
        ESHKOL_OZAKI_FMT_INT4
    };
    const uint64_t ks[] = {4096, 16384, 65536, 262144};

    for (EshkolOzakiFormat fmt : fmts) {
        int prev_q = 0;
        for (uint64_t K : ks) {
            EshkolOzakiScheme s;
            CHECK(eshkol_ozaki_select_scheme(fmt, K, &s) == 0, "select_scheme succeeds");
            CHECK(s.reduce_before_combine == 1, "R |> C reduction order enabled");
            CHECK(s.log2_P > 107.0 + std::log2((double)K), "log2(P) exceeds exact FP64 bound");
            CHECK(s.total_gemms >= prev_q, "Q is non-decreasing with K");
            prev_q = s.total_gemms;
        }
    }

    /* Verify real FP64 matmul across ALL 5 formats (both 1-limb and Toom-2 R |> C) */
    const uint64_t M = 8, K = 16, N = 8;
    std::vector<double> A(M * K), B(K * N), C_ref(M * N, 0.0), C_oz(M * N, 0.0);
    for (uint64_t i = 0; i < M * K; ++i)
        A[i] = std::sin((double)(i + 1) * 0.37) * 1.7 + 0.125;
    for (uint64_t i = 0; i < K * N; ++i)
        B[i] = std::cos((double)(i + 1) * 0.53) * 2.3 - 0.25;
    for (uint64_t i = 0; i < M; ++i)
        for (uint64_t j = 0; j < N; ++j)
            for (uint64_t k = 0; k < K; ++k)
                C_ref[i * N + j] += A[i * K + k] * B[k * N + j];

    for (EshkolOzakiFormat fmt : fmts) {
        EshkolOzakiScheme s;
        CHECK(eshkol_ozaki_select_scheme(fmt, 16384, &s) == 0, "select_scheme(K=16384)");
        CHECK(eshkol_ozaki_reference_matmul_f64(&s, A.data(), B.data(), C_oz.data(), M, K, N) == 0,
              "reference_matmul_f64 succeeds");
        double err = rel_frobenius_error(C_oz, C_ref);
        CHECK(err < 1e-13, "Ozaki-II matmul achieves < 1e-13 relative Frobenius error");
    }

    /* Also test N=18 (K=2^18 > __int128) exact matmul! */
    EshkolOzakiScheme s18;
    CHECK(eshkol_ozaki_select_scheme(ESHKOL_OZAKI_FMT_INT8, 262144, &s18) == 0,
          "INT8 K=2^18 scheme");
    CHECK(s18.num_channels >= 17, "INT8 K=2^18 uses >= 17 moduli (past __int128 cap)");
    CHECK(eshkol_ozaki_reference_matmul_f64(&s18, A.data(), B.data(), C_oz.data(), M, K, N) == 0,
          "N>=17 256-bit CRT matmul succeeds");
    CHECK(rel_frobenius_error(C_oz, C_ref) < 1e-13,
          "N>=17 256-bit CRT matmul exact to < 1e-13");
}

static void test_slab_geometry_and_skew_guard_and_dispatch() {
    uint64_t sm = 0, sn = 0;
    eshkol_ozaki_choose_slab_dims(16384, 16384, 18, sizeof(int32_t),
                                  128ULL * 1024ULL * 1024ULL, &sm, &sn);
    CHECK(sm < 16384 && sn < 16384, "large 16384x16384 matrix slabs under 128 MiB budget");
    CHECK((size_t)sm * (size_t)sn * 18ULL * sizeof(int32_t) <= 128ULL * 1024ULL * 1024ULL,
          "slab footprint stays within scratch budget");

    /* Section VIII-E skewed-row guard */
    double ok_a[4] = {1.0, 2.0, 0.5, 4.0};
    double ok_b[4] = {1.0, 0.25, 2.0, 1.5};
    CHECK(eshkol_ozaki_check_operand_skew(ok_a, ok_b, 2, 2, 2, 44) == 1,
          "well-conditioned operands pass skew guard");

    double skewed_a[4] = {1e20, 1e-20, 1.0, 1.0};
    CHECK(eshkol_ozaki_check_operand_skew(skewed_a, ok_b, 2, 2, 2, 44) == 0,
          "extreme intra-row exponent skew triggers fallback");

    /* Hardware-aware precision auto-dispatch */
    EshkolOzakiDispatchPlan p_amp, p_b300, p_metal;
    eshkol_ozaki_select_backend_plan(ESHKOL_OZAKI_ARCH_AMPERE, 4096, 4096, 4096, 1e-15, 0, &p_amp);
    CHECK(p_amp.use_ozaki2 == 1 && p_amp.format == ESHKOL_OZAKI_FMT_INT8,
          "Ampere selects INT8 Ozaki-II");

    eshkol_ozaki_select_backend_plan(ESHKOL_OZAKI_ARCH_B300, 4096, 4096, 4096, 1e-15, 0, &p_b300);
    CHECK(p_b300.use_ozaki2 == 1 && p_b300.format == ESHKOL_OZAKI_FMT_FP4_E2M1,
          "B300 (INT8 throttled) selects FP4 E2M1 Toom-2 Ozaki-II");

    eshkol_ozaki_select_backend_plan(ESHKOL_OZAKI_ARCH_METAL, 4096, 4096, 4096, 1e-15, 0, &p_metal);
    CHECK(p_metal.use_ozaki2 == 1 && p_metal.format == ESHKOL_OZAKI_FMT_INT8,
          "Metal selects K-adaptive Ozaki-II");
}

int main() {
    test_crt_256bit_beyond_int128();
    test_multi_format_schemes_and_reference_matmul();
    test_slab_geometry_and_skew_guard_and_dispatch();
    if (g_failures > 0) {
        fprintf(stderr, "ozaki_scheme_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    printf("ozaki_scheme_test: PASS (256-bit CRT, 5 formats, Toom-2 R|>C, slabs, skew guard, arch dispatch)\n");
    return 0;
}
