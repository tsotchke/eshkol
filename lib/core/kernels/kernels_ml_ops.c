/*
 * kernels_ml_ops.c — ADR-0064 Wave 2 Shared Pure-C11 ML & Linalg Kernels.
 *
 * Pure C11, zero mutable global state, zero malloc/free, deterministic
 * IEEE-754 evaluation order for bit-identical LLVM / VM / WASM parity.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/runtime_kernels.h>

#include <math.h>

void eshkol_kernel_relu_f64(const double* in, double* out, size_t n) {
    if (!in || !out) return;
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i] > 0.0 ? in[i] : 0.0;
    }
}

void eshkol_kernel_sigmoid_f64(const double* in, double* out, size_t n) {
    if (!in || !out) return;
    for (size_t i = 0; i < n; ++i) {
        double x = in[i];
        if (x >= 0.0) {
            double z = exp(-x);
            out[i] = 1.0 / (1.0 + z);
        } else {
            double z = exp(x);
            out[i] = z / (1.0 + z);
        }
    }
}

void eshkol_kernel_gelu_f64(const double* in, double* out, size_t n) {
    if (!in || !out) return;
    const double kInvSqrt2 = 0.70710678118654752440;
    for (size_t i = 0; i < n; ++i) {
        double x = in[i];
        out[i] = 0.5 * x * (1.0 + erf(x * kInvSqrt2));
    }
}

void eshkol_kernel_silu_f64(const double* in, double* out, size_t n) {
    if (!in || !out) return;
    for (size_t i = 0; i < n; ++i) {
        double x = in[i];
        double sig = (x >= 0.0) ? (1.0 / (1.0 + exp(-x)))
                                : (exp(x) / (1.0 + exp(x)));
        out[i] = x * sig;
    }
}

int eshkol_kernel_softmax_f64(const double* in, double* out, size_t n) {
    if (!in || !out || n == 0u) return 0;
    double max_v = in[0];
    for (size_t i = 1; i < n; ++i) {
        if (in[i] > max_v) max_v = in[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = exp(in[i] - max_v);
        out[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0;
    for (size_t i = 0; i < n; ++i) {
        out[i] /= sum;
    }
    return 1;
}

int eshkol_kernel_log_softmax_f64(const double* in, double* out, size_t n) {
    if (!in || !out || n == 0u) return 0;
    double max_v = in[0];
    for (size_t i = 1; i < n; ++i) {
        if (in[i] > max_v) max_v = in[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += exp(in[i] - max_v);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0;
    double lse = max_v + log(sum);
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i] - lse;
    }
    return 1;
}

int eshkol_kernel_layer_norm_f64(const double* in,
                                 const double* gamma,
                                 const double* beta,
                                 double* out,
                                 size_t n,
                                 double eps) {
    if (!in || !out || n == 0u || eps < 0.0) return 0;
    double mean = 0.0;
    for (size_t i = 0; i < n; ++i) mean += in[i];
    mean /= (double)n;

    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = in[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double inv_std = 1.0 / sqrt(var + eps);
    for (size_t i = 0; i < n; ++i) {
        double y = (in[i] - mean) * inv_std;
        if (gamma) y *= gamma[i];
        if (beta) y += beta[i];
        out[i] = y;
    }
    return 1;
}

int eshkol_kernel_rms_norm_f64(const double* in,
                               const double* weight,
                               double* out,
                               size_t n,
                               double eps) {
    if (!in || !out || n == 0u || eps < 0.0) return 0;
    double ms = 0.0;
    for (size_t i = 0; i < n; ++i) ms += in[i] * in[i];
    ms /= (double)n;
    double inv_rms = 1.0 / sqrt(ms + eps);
    for (size_t i = 0; i < n; ++i) {
        double y = in[i] * inv_rms;
        if (weight) y *= weight[i];
        out[i] = y;
    }
    return 1;
}

int eshkol_kernel_cross_entropy_f64(const double* logits,
                                    const double* targets,
                                    size_t n,
                                    double* loss_out) {
    if (!logits || !targets || !loss_out || n == 0u) return 0;
    double max_v = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += exp(logits[i] - max_v);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0;
    double lse = max_v + log(sum);
    double loss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        loss -= targets[i] * (logits[i] - lse);
    }
    *loss_out = loss;
    return 1;
}

double eshkol_kernel_dot_f64(const double* a, const double* b, size_t n) {
    if (!a || !b) return 0.0;
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

int eshkol_kernel_matmul_f64(const double* a,
                             const double* b,
                             double* c,
                             size_t m,
                             size_t k,
                             size_t n) {
    if (!a || !b || !c || m == 0u || k == 0u || n == 0u) return 0;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < k; ++p) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    return 1;
}
