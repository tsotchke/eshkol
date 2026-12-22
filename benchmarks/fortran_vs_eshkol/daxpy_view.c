#include <eshkol/core/tensor_view.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    const int64_t N = 1000000;
    const int ITERS = 50;
    double* x = (double*)aligned_alloc(64, (size_t)N * sizeof(double));
    double* y = (double*)aligned_alloc(64, (size_t)N * sizeof(double));
    for (int64_t i = 0; i < N; ++i) {
        x[i] = (double)((i + 1) % 97) * 0.01;
        y[i] = (double)((i + 1) % 89) * 0.02;
    }
    int64_t shape[1] = {N};
    eshkol_tensor_view_t vx, vy;
    eshkol_view_init_c_order(&vx, x, ESHKOL_VIEW_F64, 1, shape,
                             ESHKOL_VIEW_FLAG_READONLY | ESHKOL_VIEW_FLAG_NOALIAS);
    eshkol_view_init_c_order(&vy, y, ESHKOL_VIEW_F64, 1, shape,
                             ESHKOL_VIEW_FLAG_NOALIAS);
    double t0 = now_ms();
    for (int it = 0; it < ITERS; ++it) {
        eshkol_view_daxpy_1d(2.5, &vx, &vy);
    }
    double cs = eshkol_view_sum_f64(&vy);
    double t1 = now_ms();
    printf("eshkol_view_ms=%.4f checksum=%.4f\n", t1 - t0, cs);
    free(x);
    free(y);
    return 0;
}
