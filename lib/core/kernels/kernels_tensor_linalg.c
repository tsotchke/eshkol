/* Portable f64 tensor operations. SPDX-License-Identifier: MIT */
#include <eshkol/runtime_kernels.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Preserve the native arithmetic order even inside a unity translation unit. */
#if defined(__clang__)
#define EK_FP_ORDER _Pragma("clang fp contract(off)")
#else
#define EK_FP_ORDER
#endif

static void *ek_alloc(EshkolKernelArena a, size_t n, size_t width) {
    if (!a.alloc || !width || n > SIZE_MAX / width) return NULL;
    return a.alloc(a.context, (n ? n : 1) * width);
}
static int ek_count(size_t rank, const int64_t *shape, size_t *count) {
    size_t n = 1;
    if (rank && !shape) return ESHKOL_KERNEL_ARGUMENT;
    if (rank > SIZE_MAX / sizeof(int64_t)) return ESHKOL_KERNEL_SIZE;
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] < 0) return ESHKOL_KERNEL_ARGUMENT;
        if (shape[i] && n > (size_t)INT64_MAX / (uint64_t)shape[i]) return ESHKOL_KERNEL_SIZE;
        n *= (size_t)shape[i];
    }
    if (n > SIZE_MAX / sizeof(double)) return ESHKOL_KERNEL_SIZE;
    *count = n;
    return 0;
}
int eshkol_kernel_validate(const EshkolKernelTensor *t) {
    EK_FP_ORDER
    size_t n;
    if (!t || (t->count && !t->data)) return ESHKOL_KERNEL_ARGUMENT;
    int e = ek_count(t->rank, t->shape, &n);
    return e ? e : (n == t->count ? 0 : ESHKOL_KERNEL_ARGUMENT);
}
int eshkol_kernel_tensor(EshkolKernelArena a, size_t rank, const int64_t *shape, EshkolKernelTensor *out) {
    EK_FP_ORDER
    size_t n;
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    int e = ek_count(rank, shape, &n);
    if (e) return e;
    EshkolKernelTensor t = {rank, n, NULL, NULL};
    t.shape = ek_alloc(a, rank, sizeof(int64_t));
    t.data = ek_alloc(a, n, sizeof(double));
    if (!t.shape || !t.data) return ESHKOL_KERNEL_MEMORY;
    if (rank) memcpy(t.shape, shape, rank * sizeof(int64_t));
    if (n) memset(t.data, 0, n * sizeof(double));
    *out = t;
    return 0;
}
static int ek_matrix(const EshkolKernelTensor *t, int square) {
    int e = eshkol_kernel_validate(t);
    if (e) return e;
    if (t->rank != 2 || (square && t->shape[0] != t->shape[1])) return ESHKOL_KERNEL_ARGUMENT;
    return 0;
}
#define EK_TRY(expr) do { int ek_status = (expr); if (ek_status) return ek_status; } while (0)
int eshkol_kernel_lu(EshkolKernelArena a, const EshkolKernelTensor *t,
                     EshkolKernelTensor *out, int64_t **pivots, int64_t *sign) {
    EK_FP_ORDER
    EK_TRY(ek_matrix(t, 1));
    if (!pivots || !sign) return ESHKOL_KERNEL_ARGUMENT;
    EK_TRY(eshkol_kernel_tensor(a, 2, t->shape, out));
    if (t->count) memcpy(out->data, t->data, t->count * sizeof(double));
    int64_t n = t->shape[0];
    int64_t *piv = ek_alloc(a, (size_t)n, sizeof(int64_t));
    if (!piv) return ESHKOL_KERNEL_MEMORY;
    *pivots = piv; *sign = 1;
    double *v = out->data;
    for (int64_t i = 0; i < n; ++i) piv[i] = i;
    for (int64_t k = 0; k < n; ++k) {
        double best = 0; int64_t row = k;
        for (int64_t i = k; i < n; ++i) if (fabs(v[i*n+k]) > best) { best = fabs(v[i*n+k]); row = i; }
        if (best < 1e-15) { *sign = 0; return 0; }
        if (row != k) {
            *sign = -*sign;
            int64_t tmp = piv[k]; piv[k] = piv[row]; piv[row] = tmp;
            for (int64_t j = 0; j < n; ++j) { double x = v[k*n+j]; v[k*n+j] = v[row*n+j]; v[row*n+j] = x; }
        }
        for (int64_t i = k+1; i < n; ++i) {
            double f = v[i*n+k] / v[k*n+k]; v[i*n+k] = f;
            for (int64_t j = k+1; j < n; ++j) v[i*n+j] -= f*v[k*n+j];
        }
    }
    return 0;
}
int eshkol_kernel_det(EshkolKernelArena a, const EshkolKernelTensor *t, double *out) {
    EK_FP_ORDER
    EshkolKernelTensor lu; int64_t *p, sign;
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    EK_TRY(eshkol_kernel_lu(a, t, &lu, &p, &sign));
    double d = (double)sign;
    for (int64_t i = 0; i < t->shape[0]; ++i) d *= lu.data[i*t->shape[0]+i];
    *out = d; return 0;
}
int eshkol_kernel_solve(EshkolKernelArena a, const EshkolKernelTensor *t, const EshkolKernelTensor *b, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(ek_matrix(t, 1)); EK_TRY(eshkol_kernel_validate(b));
    int64_t n = t->shape[0];
    if (b->count < (size_t)n) return ESHKOL_KERNEL_ARGUMENT;
    EshkolKernelTensor lu; int64_t *p, sign;
    EK_TRY(eshkol_kernel_lu(a, t, &lu, &p, &sign));
    EK_TRY(eshkol_kernel_tensor(a, 1, &n, out));
    double *v = out->data;
    for (int64_t i = 0; i < n; ++i) v[i] = b->data[p[i]];
    for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < i; ++j) v[i] -= lu.data[i*n+j]*v[j];
    for (int64_t i = n; i-- > 0;) {
        for (int64_t j = i+1; j < n; ++j) v[i] -= lu.data[i*n+j]*v[j];
        v[i] /= lu.data[i*n+i];
    }
    return 0;
}
int eshkol_kernel_cholesky(EshkolKernelArena a, const EshkolKernelTensor *t, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(ek_matrix(t, 1)); EK_TRY(eshkol_kernel_tensor(a, 2, t->shape, out));
    int64_t n = t->shape[0]; double *v = out->data;
    for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j <= i; ++j) {
        double sum = 0;
        for (int64_t k = 0; k < j; ++k) sum += v[i*n+k]*v[j*n+k];
        if (i == j) {
            double x = t->data[i*n+i]-sum;
            if (x <= 0) return ESHKOL_KERNEL_DOMAIN;
            v[i*n+i] = sqrt(x);
        } else v[i*n+j] = (t->data[i*n+j]-sum)/v[j*n+j];
    }
    return 0;
}

int eshkol_kernel_qr(EshkolKernelArena arena, const EshkolKernelTensor *t, EshkolKernelTensor *q, EshkolKernelTensor *r) {
    EK_FP_ORDER
    EK_TRY(ek_matrix(t, 0));
    int64_t m = t->shape[0], n = t->shape[1], dims[2] = {m,m};
    EK_TRY(eshkol_kernel_tensor(arena, 2, dims, q));
    EK_TRY(eshkol_kernel_tensor(arena, 2, t->shape, r));
    const double *A = t->data; double *Q = q->data, *R = r->data;

    if (t->count) memcpy(R, A, t->count * sizeof(double));

    memset(Q, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) Q[i * m + i] = 1.0;

    int64_t min_mn = (m < n) ? m : n;

    for (int64_t k = 0; k < min_mn; k++) {
        double* v = ek_alloc(arena, (size_t)m, sizeof(double));
        if (!v) return ESHKOL_KERNEL_MEMORY;
        memset(v, 0, (size_t)m * sizeof(double));

        double norm_sq = 0.0;
        for (int64_t i = k; i < m; i++) {
            v[i] = R[i * n + k];
            norm_sq += v[i] * v[i];
        }
        double norm = sqrt(norm_sq);
        if (norm < 1e-15) {

            continue;
        }

        double sign = (v[k] >= 0.0) ? 1.0 : -1.0;
        v[k] += sign * norm;

        double v_norm_sq = 0.0;
        for (int64_t i = k; i < m; i++) v_norm_sq += v[i] * v[i];
        if (v_norm_sq < 1e-30) {

            continue;
        }

        double scale = 2.0 / v_norm_sq;

        for (int64_t j = k; j < n; j++) {
            double dot = 0.0;
            for (int64_t i = k; i < m; i++) dot += v[i] * R[i * n + j];
            for (int64_t i = k; i < m; i++) R[i * n + j] -= scale * v[i] * dot;
        }

        for (int64_t i = 0; i < m; i++) {
            double dot = 0.0;
            for (int64_t j2 = k; j2 < m; j2++) dot += Q[i * m + j2] * v[j2];
            for (int64_t j2 = k; j2 < m; j2++) Q[i * m + j2] -= scale * dot * v[j2];
        }


    }

    return 0;
}

int eshkol_kernel_svd(EshkolKernelArena arena, const EshkolKernelTensor *t, EshkolKernelTensor *u, EshkolKernelTensor *s, EshkolKernelTensor *v) {
    EK_FP_ORDER
    EK_TRY(ek_matrix(t, 0));
    int64_t m = t->shape[0], n = t->shape[1], small = m<n?m:n;
    int64_t ud[2] = {m,small}, vd[2] = {n,n};
    EK_TRY(eshkol_kernel_tensor(arena, 2, ud, u));
    EK_TRY(eshkol_kernel_tensor(arena, 1, &small, s));
    EK_TRY(eshkol_kernel_tensor(arena, 2, vd, v));
    const double *A = t->data; double *U = u->data, *S = s->data, *V = v->data;

    int64_t k = (m < n) ? m : n;

    /* Store B and V transposed (column-major: col p is contiguous at p*m / p*n)
     * so Jacobi dot products, Givens rotations, and column norms stream with
     * unit stride while preserving the exact IEEE-754 evaluation order. */
    double* BT = ek_alloc(arena, t->count, sizeof(double));
    double* VT = ek_alloc(arena, (size_t)n * (size_t)n, sizeof(double));
    if (!BT || !VT) return ESHKOL_KERNEL_MEMORY;
    for (int64_t i = 0; i < m; i++) {
        const double* a_row = A + i * n;
        for (int64_t j = 0; j < n; j++) BT[j * m + i] = a_row[j];
    }

    memset(VT, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) VT[i * n + i] = 1.0;

    const double eps = 1e-15;
    const int max_sweeps = 100;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off_norm = 0.0;

        for (int64_t p = 0; p < n - 1; p++) {
            double* bp_col = BT + p * m;
            double* vp_col = VT + p * n;
            for (int64_t q = p + 1; q < n; q++) {
                double* bq_col = BT + q * m;
                double* vq_col = VT + q * n;
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (int64_t i = 0; i < m; i++) {
                    double bp = bp_col[i];
                    double bq = bq_col[i];
                    alpha += bp * bp;
                    beta  += bq * bq;
                    gamma += bp * bq;
                }

                off_norm += gamma * gamma;

                double threshold = eps * sqrt(alpha * beta);
                if (threshold < 1e-300) threshold = 1e-300;
                if (fabs(gamma) < threshold) continue;

                double zeta = (beta - alpha) / (2.0 * gamma);
                double t_rot;
                if (zeta >= 0.0) {
                    t_rot = 1.0 / (zeta + sqrt(zeta * zeta + 1.0));
                } else {
                    t_rot = -1.0 / (-zeta + sqrt(zeta * zeta + 1.0));
                }
                double c = 1.0 / sqrt(1.0 + t_rot * t_rot);
                double s_rot = t_rot * c;

                for (int64_t i = 0; i < m; i++) {
                    double bp = bp_col[i];
                    double bq = bq_col[i];
                    bp_col[i] = c * bp - s_rot * bq;
                    bq_col[i] = s_rot * bp + c * bq;
                }

                for (int64_t i = 0; i < n; i++) {
                    double vp = vp_col[i];
                    double vq = vq_col[i];
                    vp_col[i] = c * vp - s_rot * vq;
                    vq_col[i] = s_rot * vp + c * vq;
                }
            }
        }

        if (off_norm < eps * eps) break;
    }

    /* Sort all n columns by descending norm before truncating to k = min(m, n)
     * so wide matrices (m < n) preserve all nonzero singular values/vectors. */
    double* col_norms = ek_alloc(arena, (size_t)n, sizeof(double));
    int64_t* col_order = ek_alloc(arena, (size_t)n, sizeof(int64_t));
    if (!col_norms || !col_order) return ESHKOL_KERNEL_MEMORY;
    for (int64_t j = 0; j < n; j++) {
        const double* bj_col = BT + j * m;
        double norm = 0.0;
        for (int64_t i = 0; i < m; i++) {
            double v_el = bj_col[i];
            norm += v_el * v_el;
        }
        col_norms[j] = sqrt(norm);
        col_order[j] = j;
    }
    for (int64_t i = 0; i < n - 1; i++) {
        for (int64_t j = 0; j < n - 1 - i; j++) {
            if (col_norms[col_order[j]] < col_norms[col_order[j + 1]]) {
                int64_t tmp = col_order[j];
                col_order[j] = col_order[j + 1];
                col_order[j + 1] = tmp;
            }
        }
    }

    for (int64_t j = 0; j < n; j++) {
        const double* vj_col = VT + col_order[j] * n;
        for (int64_t i = 0; i < n; i++) V[i * n + j] = vj_col[i];
    }

    for (int64_t j = 0; j < k; j++) {
        int64_t src = col_order[j];
        const double* bj_col = BT + src * m;
        double norm = col_norms[src];
        S[j] = norm;

        if (norm > eps) {
            for (int64_t i = 0; i < m; i++) {
                U[i * k + j] = bj_col[i] / norm;
            }
        } else {
            for (int64_t i = 0; i < m; i++) {
                U[i * k + j] = 0.0;
            }
        }
    }

    return 0;
}

int eshkol_kernel_norm(const EshkolKernelTensor *t, double *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    double sum = 0;
    for (size_t i = 0; i < t->count; ++i) sum += t->data[i]*t->data[i];
    *out = sqrt(sum); return 0;
}
/* Population variance, standard deviation, covariance, correlation. */
int eshkol_kernel_moments(const EshkolKernelTensor *x, const EshkolKernelTensor *y, int kind, double *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(x));
    if (!out || kind < 0 || kind > 3) return ESHKOL_KERNEL_ARGUMENT;
    if (kind < 2) y = x;
    EK_TRY(eshkol_kernel_validate(y));
    if (x->count != y->count) return ESHKOL_KERNEL_ARGUMENT;
    double mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (size_t i = 0; i < x->count; ++i) { mx += x->data[i]; my += y->data[i]; }
    mx /= (double)x->count; my /= (double)x->count;
    for (size_t i = 0; i < x->count; ++i) {
        double dx = x->data[i]-mx, dy = y->data[i]-my;
        xx += dx*dx; yy += dy*dy; xy += dx*dy;
    }
    *out = kind == 3 ? xy/sqrt(xx*yy) : xy/(double)x->count;
    if (kind == 1) *out = sqrt(*out);
    return 0;
}
int eshkol_kernel_outer(EshkolKernelArena a, const EshkolKernelTensor *x, const EshkolKernelTensor *y, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(x)); EK_TRY(eshkol_kernel_validate(y));
    int64_t dims[2] = {(int64_t)x->count, (int64_t)y->count};
    EK_TRY(eshkol_kernel_tensor(a, 2, dims, out));
    for (size_t i = 0; i < x->count; ++i)
        for (size_t j = 0; j < y->count; ++j) out->data[i*y->count+j] = x->data[i]*y->data[j];
    return 0;
}
int eshkol_kernel_einsum(EshkolKernelArena a, const char *notation, const EshkolKernelTensor *x, const EshkolKernelTensor *y, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(x));
    if (!notation || !out) return ESHKOL_KERNEL_ARGUMENT;
    if (!strcmp(notation, "ij->ji")) {
        EK_TRY(ek_matrix(x, 0));
        int64_t dims[2] = {x->shape[1], x->shape[0]};
        EK_TRY(eshkol_kernel_tensor(a, 2, dims, out));
        for (int64_t i = 0; i < dims[1]; ++i)
            for (int64_t j = 0; j < dims[0]; ++j) out->data[j*dims[1]+i] = x->data[i*dims[0]+j];
        return 0;
    }
    if (!strcmp(notation, "ii->")) {
        EK_TRY(ek_matrix(x, 1)); EK_TRY(eshkol_kernel_tensor(a, 0, NULL, out));
        for (int64_t i = 0; i < x->shape[0]; ++i) out->data[0] += x->data[i*x->shape[0]+i];
        return 0;
    }
    EK_TRY(eshkol_kernel_validate(y));
    if (!strcmp(notation, "i,i->") || !strcmp(notation, "ij,ij->")) {
        size_t rank = !strcmp(notation, "i,i->") ? 1 : 2;
        if (x->rank != rank || y->rank != rank || x->count != y->count) return ESHKOL_KERNEL_ARGUMENT;
        EK_TRY(eshkol_kernel_tensor(a, 0, NULL, out));
        for (size_t i = 0; i < x->count; ++i) out->data[0] += x->data[i]*y->data[i];
        return 0;
    }
    if (strcmp(notation, "ij,jk->ik")) return ESHKOL_KERNEL_ARGUMENT;
    EK_TRY(ek_matrix(x, 0)); EK_TRY(ek_matrix(y, 0));
    if (x->shape[1] != y->shape[0]) return ESHKOL_KERNEL_ARGUMENT;
    int64_t dims[2] = {x->shape[0], y->shape[1]}, k = x->shape[1];
    EK_TRY(eshkol_kernel_tensor(a, 2, dims, out));
    for (int64_t i = 0; i < dims[0]; ++i)
        for (int64_t j = 0; j < dims[1]; ++j)
            for (int64_t h = 0; h < k; ++h) out->data[i*dims[1]+j] += x->data[i*k+h]*y->data[h*dims[1]+j];
    return 0;
}
/* Native pad uses a symmetric extent on each dimension and a flat offset. */
int eshkol_kernel_pad(EshkolKernelArena a, const EshkolKernelTensor *t, const int64_t *widths, double fill, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!widths || !t->rank) return ESHKOL_KERNEL_ARGUMENT;
    int64_t *dims = ek_alloc(a, t->rank, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    for (size_t i = 0; i < t->rank; ++i) {
        if (widths[i] < 0 || widths[i] > (INT64_MAX-t->shape[i])/2) return ESHKOL_KERNEL_ARGUMENT;
        dims[i] = t->shape[i]+2*widths[i];
    }
    EK_TRY(eshkol_kernel_tensor(a, t->rank, dims, out));
    for (size_t i = 0; i < out->count; ++i) out->data[i] = fill;
    if ((size_t)widths[0] > out->count || t->count > out->count-(size_t)widths[0]) return ESHKOL_KERNEL_ARGUMENT;
    if (t->count) memcpy(out->data+widths[0], t->data, t->count*sizeof(double));
    return 0;
}
/* Native tile repeats the entire contiguous input, including rank > 1. */
int eshkol_kernel_tile(EshkolKernelArena a, const EshkolKernelTensor *t, const int64_t *reps, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!reps) return ESHKOL_KERNEL_ARGUMENT;
    int64_t *dims = ek_alloc(a, t->rank, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    for (size_t i = 0; i < t->rank; ++i) {
        int64_t rep = reps[i] < 1 ? 1 : reps[i];
        if (t->shape[i] && rep > INT64_MAX/t->shape[i]) return ESHKOL_KERNEL_SIZE;
        dims[i] = t->shape[i]*rep;
    }
    EK_TRY(eshkol_kernel_tensor(a, t->rank, dims, out));
    for (size_t i = 0; i < out->count; ++i) out->data[i] = t->data[i % t->count];
    return 0;
}
static int ek_view(EshkolKernelArena a, const EshkolKernelTensor *t, size_t rank, const int64_t *dims, size_t offset, EshkolKernelTensor *out) {
    size_t count;
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    EK_TRY(ek_count(rank, dims, &count));
    if (offset > t->count || count > t->count-offset) return ESHKOL_KERNEL_ARGUMENT;
    int64_t *shape = ek_alloc(a, rank, sizeof(int64_t));
    if (!shape) return ESHKOL_KERNEL_MEMORY;
    if (rank) memcpy(shape, dims, rank*sizeof(int64_t));
    *out = (EshkolKernelTensor){rank, count, shape, t->data ? t->data+offset : NULL};
    return 0;
}
int eshkol_kernel_slice(EshkolKernelArena a, const EshkolKernelTensor *t, int64_t start, int64_t end, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (start < 0 || end < start || (uint64_t)end > t->count) return ESHKOL_KERNEL_ARGUMENT;
    int64_t n = end-start;
    return ek_view(a, t, 1, &n, (size_t)start, out);
}
int eshkol_kernel_split(EshkolKernelArena a, const EshkolKernelTensor *t, int64_t chunks, int64_t axis, EshkolKernelTensor **out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out || chunks <= 0 || axis < 0 || (uint64_t)axis >= t->rank) return ESHKOL_KERNEL_ARGUMENT;
    int64_t *dims = ek_alloc(a, t->rank, sizeof(int64_t));
    EshkolKernelTensor *parts = ek_alloc(a, (size_t)chunks, sizeof(*parts));
    if (!dims || !parts) return ESHKOL_KERNEL_MEMORY;
    memcpy(dims, t->shape, t->rank*sizeof(int64_t)); dims[axis] /= chunks;
    size_t count; EK_TRY(ek_count(t->rank, dims, &count));
    for (int64_t i = 0; i < chunks; ++i) EK_TRY(ek_view(a, t, t->rank, dims, (size_t)i*count, &parts[i]));
    *out = parts; return 0;
}
int eshkol_kernel_squeeze(EshkolKernelArena a, const EshkolKernelTensor *t, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    int64_t *dims = ek_alloc(a, t->rank, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    size_t rank = 0;
    for (size_t i = 0; i < t->rank; ++i) if (t->shape[i] != 1) dims[rank++] = t->shape[i];
    if (!rank) dims[rank++] = (int64_t)t->count;
    return ek_view(a, t, rank, dims, 0, out);
}
int eshkol_kernel_unsqueeze(EshkolKernelArena a, const EshkolKernelTensor *t, int64_t axis, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (axis < 0 || (uint64_t)axis > t->rank) return ESHKOL_KERNEL_ARGUMENT;
    int64_t *dims = ek_alloc(a, t->rank+1, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    for (size_t i = 0, j = 0; i <= t->rank; ++i) dims[i] = i == (size_t)axis ? 1 : t->shape[j++];
    return ek_view(a, t, t->rank+1, dims, 0, out);
}
int eshkol_kernel_stack(EshkolKernelArena a, const EshkolKernelTensor *ts, size_t n, int64_t axis, EshkolKernelTensor *out) {
    EK_FP_ORDER
    if (!ts || !n || n > INT64_MAX) return ESHKOL_KERNEL_ARGUMENT;
    EK_TRY(eshkol_kernel_validate(ts));
    if (axis < 0 || (uint64_t)axis > ts->rank) return ESHKOL_KERNEL_ARGUMENT;
    for (size_t i = 1; i < n; ++i) {
        EK_TRY(eshkol_kernel_validate(ts+i));
        if (ts[i].rank != ts->rank || (ts->rank && memcmp(ts[i].shape, ts->shape, ts->rank*sizeof(int64_t)))) return ESHKOL_KERNEL_ARGUMENT;
    }
    int64_t *dims = ek_alloc(a, ts->rank+1, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    for (size_t i = 0, j = 0; i <= ts->rank; ++i) dims[i] = i == (size_t)axis ? (int64_t)n : ts->shape[j++];
    EK_TRY(eshkol_kernel_tensor(a, ts->rank+1, dims, out));
    if (ts->count) for (size_t i = 0; i < n; ++i) memcpy(out->data+i*ts->count, ts[i].data, ts->count*sizeof(double));
    return 0;
}
int eshkol_kernel_reduce(EshkolKernelArena a, const EshkolKernelTensor *t, int op, int64_t axis, double seed, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (op < 0 || op > ESHKOL_REDUCE_ARGMIN || axis < -1 || (axis >= 0 && (uint64_t)axis >= t->rank)) return ESHKOL_KERNEL_ARGUMENT;
    size_t rank = axis < 0 ? 0 : (t->rank > 1 ? t->rank-1 : (op >= ESHKOL_REDUCE_ARGMAX ? 0 : 1));
    int64_t *dims = ek_alloc(a, rank, sizeof(int64_t));
    if (!dims) return ESHKOL_KERNEL_MEMORY;
    if (rank == 1 && t->rank == 1) dims[0] = 1;
    else if (axis >= 0) for (size_t i = 0, j = 0; i < t->rank; ++i) if (i != (size_t)axis) dims[j++] = t->shape[i];
    size_t len = axis < 0 ? t->count : (size_t)t->shape[axis], stride = 1;
    if (!len && (op == ESHKOL_REDUCE_MEAN || op >= ESHKOL_REDUCE_ARGMAX)) return ESHKOL_KERNEL_ARGUMENT;
    if (axis >= 0) for (size_t i = (size_t)axis+1; i < t->rank; ++i) stride *= (size_t)t->shape[i];
    EK_TRY(eshkol_kernel_tensor(a, rank, dims, out));
    for (size_t i = 0; i < out->count; ++i) {
        size_t base = axis < 0 ? 0 : (i/stride)*len*stride+i%stride, best_index = 0;
        double acc = op == ESHKOL_REDUCE_PRODUCT ? 1 : op == ESHKOL_REDUCE_MAX ? -INFINITY : op == ESHKOL_REDUCE_MIN ? INFINITY : 0;
        if (op >= ESHKOL_REDUCE_ARGMAX) acc = t->data[base];
        for (size_t j = 0; j < len; ++j) {
            double x = t->data[base+j*stride];
            if (op == ESHKOL_REDUCE_MAX || op == ESHKOL_REDUCE_ARGMAX) { if (x > acc) { acc = x; best_index = j; } }
            else if (op == ESHKOL_REDUCE_MIN || op == ESHKOL_REDUCE_ARGMIN) { if (x < acc) { acc = x; best_index = j; } }
            else if (op == ESHKOL_REDUCE_PRODUCT) acc *= x;
            else acc += x;
        }
        if (op >= ESHKOL_REDUCE_ARGMAX) acc = (double)best_index;
        else if (!len) acc = seed;
        else if (op == ESHKOL_REDUCE_PRODUCT) acc *= seed;
        else if (op == ESHKOL_REDUCE_MAX) acc = seed > acc ? seed : acc;
        else if (op == ESHKOL_REDUCE_MIN) acc = seed < acc ? seed : acc;
        else { if (op == ESHKOL_REDUCE_MEAN) acc /= (double)len; acc += seed; }
        out->data[i] = acc;
    }
    return 0;
}
int eshkol_kernel_reduce_all(const EshkolKernelTensor *t, int op, double seed, double *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out || op < ESHKOL_REDUCE_SUM || op > ESHKOL_REDUCE_PRODUCT) return ESHKOL_KERNEL_ARGUMENT;
    for (size_t i = 0; i < t->count; ++i) {
        double value = t->data[i];
        if (op == ESHKOL_REDUCE_PRODUCT) seed *= value;
        else if (op == ESHKOL_REDUCE_MAX) seed = seed > value ? seed : value;
        else if (op == ESHKOL_REDUCE_MIN) seed = seed < value ? seed : value;
        else seed += value;
    }
    *out = seed; return 0;
}
int eshkol_kernel_fill(EshkolKernelTensor *t, int disk, const int64_t *p, const double *values, size_t n) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!p || !values || !n) return ESHKOL_KERNEL_ARGUMENT;
    if (t->rank != 2 && t->rank != 3) return 0;
    if (disk && p[2] < 0) return 0;
    int64_t y0 = 0, x0 = 0, y1 = t->shape[0], x1 = t->shape[1];
    if (!disk) {
        y0 = p[0]<p[2]?p[0]:p[2]; y1 = p[0]>p[2]?p[0]:p[2];
        x0 = p[1]<p[3]?p[1]:p[3]; x1 = p[1]>p[3]?p[1]:p[3];
        if (y0 < 0) y0 = 0;
        if (x0 < 0) x0 = 0;
        if (y1 > t->shape[0]) y1 = t->shape[0];
        if (x1 > t->shape[1]) x1 = t->shape[1];
    }
    size_t channels = t->rank == 3 ? (size_t)t->shape[2] : 1;
    for (int64_t y = y0; y < y1; ++y) for (int64_t x = x0; x < x1; ++x) {
        if (disk) {
            long double dy = (long double)y-p[0], dx = (long double)x-p[1], radius = p[2];
            if (dx*dx+dy*dy > radius*radius) continue;
        }
        size_t base = ((size_t)y*(size_t)t->shape[1]+(size_t)x)*channels;
        size_t writes = n == 1 ? channels : (n<channels?n:channels);
        for (size_t c = 0; c < writes; ++c) t->data[base+c] = values[n == 1 ? 0 : c];
    }
    return 0;
}
int eshkol_kernel_string(EshkolKernelArena a, const EshkolKernelTensor *t, int matrix, char **out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out || (matrix && t->rank != 2)) return ESHKOL_KERNEL_ARGUMENT;
    size_t count = t->count;
    /* Native vector formatting limits its buffer to 65536 bytes. */
    size_t capacity = count > 2519 ? 65536 : count*26+16;
    if (capacity < 256) capacity = 256;
    size_t limit = matrix ? count : (capacity-16)/26;
    if (matrix) {
        if (count > (SIZE_MAX-16)/32 || (size_t)t->shape[0] > (SIZE_MAX-count*32-16)/4) return ESHKOL_KERNEL_SIZE;
        capacity = count*32+(size_t)t->shape[0]*4+16;
    }
    char *s = ek_alloc(a, capacity, 1);
    if (!s) return ESHKOL_KERNEL_MEMORY;
    size_t pos = 0; s[pos++] = '[';
    if (matrix) {
        for (int64_t i = 0; i < t->shape[0]; ++i) {
            if (i) { s[pos++] = ','; s[pos++] = ' '; }
            s[pos++] = '[';
            for (int64_t j = 0; j < t->shape[1]; ++j) {
                if (j) { s[pos++] = ','; s[pos++] = ' '; }
                int n = snprintf(s+pos, capacity-pos, "%g", t->data[i*t->shape[1]+j]);
                if (n < 0 || (size_t)n >= capacity-pos) return ESHKOL_KERNEL_SIZE;
                pos += (size_t)n;
            }
            s[pos++] = ']';
        }
    } else {
        for (size_t i = 0; i < count && i < limit; ++i) {
            if (i) { s[pos++] = ','; s[pos++] = ' '; }
            int n = snprintf(s+pos, capacity-pos, "%g", t->data[i]);
            if (n < 0 || (size_t)n >= capacity-pos) return ESHKOL_KERNEL_SIZE;
            pos += (size_t)n;
        }
        if (count > limit) { memcpy(s+pos, ", ...", 5); pos += 5; }
    }
    s[pos++] = ']'; s[pos] = 0; *out = s; return 0;
}
int eshkol_kernel_length(const EshkolKernelTensor *t, int64_t *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    *out = (int64_t)t->count; return 0;
}
int eshkol_kernel_token_estimate(const EshkolKernelTensor *t, int64_t *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!out) return ESHKOL_KERNEL_ARGUMENT;
    if (t->rank > (INT64_MAX-10)/5 || t->count > ((size_t)INT64_MAX-t->rank*5-10)/8) return ESHKOL_KERNEL_SIZE;
    *out = (int64_t)(t->count*8+t->rank*5+10); return 0;
}
int eshkol_kernel_set(EshkolKernelTensor *t, const int64_t *indices, size_t n, double value) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    if (!indices || !n || (n != 1 && n != t->rank)) return ESHKOL_KERNEL_ARGUMENT;
    size_t offset = 0;
    if (n == 1) {
        if (indices[0] < 0 || (uint64_t)indices[0] >= t->count) return ESHKOL_KERNEL_ARGUMENT;
        offset = (size_t)indices[0];
    } else for (size_t i = 0; i < n; ++i) {
        if (indices[i] < 0 || indices[i] >= t->shape[i]) return ESHKOL_KERNEL_ARGUMENT;
        offset = offset*(size_t)t->shape[i]+(size_t)indices[i];
    }
    t->data[offset] = value; return 0;
}
int eshkol_kernel_vector(EshkolKernelArena a, const EshkolKernelTensor *t, EshkolKernelTensor *out) {
    EK_FP_ORDER
    EK_TRY(eshkol_kernel_validate(t));
    int64_t n = (int64_t)t->count;
    EK_TRY(eshkol_kernel_tensor(a, 1, &n, out));
    if (t->count) memcpy(out->data, t->data, t->count*sizeof(double));
    return 0;
}

#undef EK_FP_ORDER
#undef EK_TRY
