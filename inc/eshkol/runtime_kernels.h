/* Shared portable runtime kernels. SPDX-License-Identifier: MIT */
#ifndef ESHKOL_RUNTIME_KERNELS_H
#define ESHKOL_RUNTIME_KERNELS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Callback returns storage aligned for any scalar, or NULL. The caller owns
 * its lifetime. Zero bytes are never requested. No kernel retains context. */
typedef void *(*EshkolKernelAlloc)(void *context, size_t bytes);
typedef struct {
    EshkolKernelAlloc alloc;
    void *context;
} EshkolKernelArena;
/* Dense row-major f64 storage; dimensions may be zero. Rank zero is a scalar.
 * A successful output owns arena storage except documented shape views. */
typedef struct {
    size_t rank, count;
    int64_t *shape;
    double *data;
} EshkolKernelTensor;
enum {
    ESHKOL_KERNEL_OK = 0, ESHKOL_KERNEL_ARGUMENT = 1,
    ESHKOL_KERNEL_SIZE = 2, ESHKOL_KERNEL_MEMORY = 3,
    ESHKOL_KERNEL_SINGULAR = 4, ESHKOL_KERNEL_DOMAIN = 5
};
enum { ESHKOL_REDUCE_SUM, ESHKOL_REDUCE_MEAN, ESHKOL_REDUCE_MAX,
       ESHKOL_REDUCE_MIN, ESHKOL_REDUCE_PRODUCT,
       ESHKOL_REDUCE_ARGMAX, ESHKOL_REDUCE_ARGMIN };
/* slice/split/squeeze/unsqueeze share input data; all other tensor outputs
 * allocate storage. Shapes always belong to the supplied arena. On nonzero
 * status, outputs may be partially populated and arena storage stays owned
 * by the caller. Cholesky's domain status exposes its partial lower triangle.
 * QR uses full Q; SVD returns reduced U/S and full V. Axis arg-reductions
 * remove the axis even for rank one (yielding a rank-zero tensor).
 * Moments kinds: 0 variance, 1 standard deviation, 2 covariance, 3 correlation.
 * For MEAN axis reduction, the seed is the additive post-mean contribution. */
int eshkol_kernel_tensor(EshkolKernelArena, size_t, const int64_t *, EshkolKernelTensor *);
int eshkol_kernel_validate(const EshkolKernelTensor *);
int eshkol_kernel_lu(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *, int64_t **, int64_t *);
int eshkol_kernel_det(EshkolKernelArena, const EshkolKernelTensor *, double *);
int eshkol_kernel_solve(EshkolKernelArena, const EshkolKernelTensor *, const EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_cholesky(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_qr(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_svd(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *, EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_norm(const EshkolKernelTensor *, double *);
int eshkol_kernel_moments(const EshkolKernelTensor *, const EshkolKernelTensor *, int, double *);
int eshkol_kernel_outer(EshkolKernelArena, const EshkolKernelTensor *, const EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_einsum(EshkolKernelArena, const char *, const EshkolKernelTensor *, const EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_pad(EshkolKernelArena, const EshkolKernelTensor *, const int64_t *, double, EshkolKernelTensor *);
int eshkol_kernel_tile(EshkolKernelArena, const EshkolKernelTensor *, const int64_t *, EshkolKernelTensor *);
int eshkol_kernel_slice(EshkolKernelArena, const EshkolKernelTensor *, int64_t, int64_t, EshkolKernelTensor *);
int eshkol_kernel_split(EshkolKernelArena, const EshkolKernelTensor *, int64_t, int64_t, EshkolKernelTensor **);
int eshkol_kernel_squeeze(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *);
int eshkol_kernel_unsqueeze(EshkolKernelArena, const EshkolKernelTensor *, int64_t, EshkolKernelTensor *);
int eshkol_kernel_stack(EshkolKernelArena, const EshkolKernelTensor *, size_t, int64_t, EshkolKernelTensor *);
int eshkol_kernel_reduce(EshkolKernelArena, const EshkolKernelTensor *, int, int64_t, double, EshkolKernelTensor *);
int eshkol_kernel_reduce_all(const EshkolKernelTensor *, int, double, double *);
int eshkol_kernel_fill(EshkolKernelTensor *, int, const int64_t *, const double *, size_t);
int eshkol_kernel_string(EshkolKernelArena, const EshkolKernelTensor *, int, char **);
int eshkol_kernel_length(const EshkolKernelTensor *, int64_t *);
int eshkol_kernel_token_estimate(const EshkolKernelTensor *, int64_t *);
int eshkol_kernel_set(EshkolKernelTensor *, const int64_t *, size_t, double);
int eshkol_kernel_vector(EshkolKernelArena, const EshkolKernelTensor *, EshkolKernelTensor *);

/* Direct flat-buffer pure-C11 ML/linalg fast-path kernels (zero heap alloc) */
void eshkol_kernel_relu_f64(const double* in, double* out, size_t n);
void eshkol_kernel_sigmoid_f64(const double* in, double* out, size_t n);
void eshkol_kernel_gelu_f64(const double* in, double* out, size_t n);
void eshkol_kernel_silu_f64(const double* in, double* out, size_t n);
int eshkol_kernel_softmax_f64(const double* in, double* out, size_t n);
int eshkol_kernel_log_softmax_f64(const double* in, double* out, size_t n);
int eshkol_kernel_layer_norm_f64(const double* in, const double* gamma, const double* beta, double* out, size_t n, double eps);
int eshkol_kernel_rms_norm_f64(const double* in, const double* weight, double* out, size_t n, double eps);
int eshkol_kernel_cross_entropy_f64(const double* logits, const double* targets, size_t n, double* loss_out);
double eshkol_kernel_dot_f64(const double* a, const double* b, size_t n);
int eshkol_kernel_matmul_f64(const double* a, const double* b, double* c, size_t m, size_t k, size_t n);
#ifdef __cplusplus
}
#endif
#endif
