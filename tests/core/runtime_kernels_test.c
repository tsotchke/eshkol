/*
 * runtime_kernels_test.c — Verifies ADR-0064 Wave 2 pure-C11 portable kernels.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/runtime_kernels.h>

#include <math.h>
#include <stdio.h>

static int g_pass = 0;
static int g_fail = 0;

static void check(int cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        fprintf(stderr, "FAIL: %s\n", msg);
    }
}

int main(void) {
    double x[4] = {-2.0, 0.0, 1.0, 3.0};
    double y[4] = {0};

    eshkol_kernel_relu_f64(x, y, 4);
    check(y[0] == 0.0 && y[1] == 0.0 && y[2] == 1.0 && y[3] == 3.0, "relu");

    eshkol_kernel_sigmoid_f64(x, y, 4);
    check(fabs(y[1] - 0.5) < 1e-12 && y[0] > 0.0 && y[3] < 1.0, "sigmoid");

    eshkol_kernel_gelu_f64(x, y, 4);
    check(fabs(y[1]) < 1e-12 && y[2] > 0.84 && y[2] < 0.85, "gelu");

    eshkol_kernel_silu_f64(x, y, 4);
    check(fabs(y[1]) < 1e-12 && fabs(y[2] - 1.0 / (1.0 + exp(-1.0))) < 1e-12, "silu");

    check(eshkol_kernel_softmax_f64(x, y, 4) == 1, "softmax ok");
    double s = y[0] + y[1] + y[2] + y[3];
    check(fabs(s - 1.0) < 1e-12 && y[3] > y[2] && y[2] > y[1] && y[1] > y[0], "softmax sum=1 & monotone");

    double lsm[4] = {0};
    check(eshkol_kernel_log_softmax_f64(x, lsm, 4) == 1, "log_softmax ok");
    check(fabs(exp(lsm[3]) - y[3]) < 1e-12, "exp(log_softmax) == softmax");

    double ln[4] = {0};
    check(eshkol_kernel_layer_norm_f64(x, NULL, NULL, ln, 4, 1e-5) == 1, "layer_norm ok");
    double ln_mean = (ln[0] + ln[1] + ln[2] + ln[3]) / 4.0;
    check(fabs(ln_mean) < 1e-12, "layer_norm zero mean");

    double rn[4] = {0};
    check(eshkol_kernel_rms_norm_f64(x, NULL, rn, 4, 1e-5) == 1, "rms_norm ok");
    check(fabs(rn[1]) < 1e-12 && rn[3] > 0.0, "rms_norm values");

    double targets[4] = {0.0, 0.0, 0.0, 1.0};
    double ce = 0.0;
    check(eshkol_kernel_cross_entropy_f64(x, targets, 4, &ce) == 1, "cross_entropy ok");
    check(fabs(ce - (-lsm[3])) < 1e-12, "cross_entropy matches -log_softmax");

    double a[4] = {1.0, 2.0, 3.0, 4.0};
    double b[4] = {5.0, 6.0, 7.0, 8.0};
    double c[4] = {0};
    check(fabs(eshkol_kernel_dot_f64(a, b, 4) - 70.0) < 1e-12, "dot_f64 == 70");
    check(eshkol_kernel_matmul_f64(a, b, c, 2, 2, 2) == 1, "matmul ok");
    check(c[0] == 19.0 && c[1] == 22.0 && c[2] == 43.0 && c[3] == 50.0, "2x2 matmul exact");

    printf("%s: runtime_kernels_test (passed=%d failed=%d)\n",
           g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
