/*
 * tensor_view.c — Zero-copy strided N-dimensional tensor views & Fortran/APL
 * numeric kernels (ADR-0066 Phase 3/6).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include <eshkol/core/tensor_view.h>

#include <string.h>

static size_t dtype_elem_bytes(uint32_t dtype) {
    switch (dtype) {
        case ESHKOL_VIEW_F64:  return sizeof(double);
        case ESHKOL_VIEW_F32:  return sizeof(float);
        case ESHKOL_VIEW_I64:  return sizeof(int64_t);
        case ESHKOL_VIEW_I32:  return sizeof(int32_t);
        case ESHKOL_VIEW_C128: return 2 * sizeof(double);
        default:               return 0;
    }
}

int eshkol_view_init_c_order(eshkol_tensor_view_t* v, void* data,
                             eshkol_view_dtype_t dtype, uint32_t rank,
                             const int64_t* shape, uint32_t flags) {
    if (!v || rank > ESHKOL_TENSOR_VIEW_MAX_RANK) return 0;
    if (rank > 0 && !shape) return 0;
    memset(v, 0, sizeof(*v));
    v->data = data;
    v->rank = rank;
    v->dtype = (uint32_t)dtype;
    v->flags = flags;
    int64_t stride = 1;
    for (int i = (int)rank - 1; i >= 0; --i) {
        if (shape[i] < 0) return 0;
        v->shape[i] = shape[i];
        v->strides[i] = stride;
        stride *= shape[i];
    }
    return 1;
}

int eshkol_view_init_fortran_order(eshkol_tensor_view_t* v, void* data,
                                   eshkol_view_dtype_t dtype, uint32_t rank,
                                   const int64_t* shape, uint32_t flags) {
    if (!v || rank > ESHKOL_TENSOR_VIEW_MAX_RANK) return 0;
    if (rank > 0 && !shape) return 0;
    memset(v, 0, sizeof(*v));
    v->data = data;
    v->rank = rank;
    v->dtype = (uint32_t)dtype;
    v->flags = flags;
    int64_t stride = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        if (shape[i] < 0) return 0;
        v->shape[i] = shape[i];
        v->strides[i] = stride;
        stride *= shape[i];
    }
    return 1;
}

int eshkol_view_transpose(const eshkol_tensor_view_t* src,
                          const uint32_t* perm,
                          eshkol_tensor_view_t* dst) {
    if (!src || !dst || src->rank > ESHKOL_TENSOR_VIEW_MAX_RANK) return 0;
    eshkol_tensor_view_t out = *src;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < src->rank; ++i) {
        uint32_t ax = perm ? perm[i] : (src->rank - 1u - i);
        if (ax >= src->rank || (seen & (1u << ax))) return 0;
        seen |= (1u << ax);
        out.shape[i] = src->shape[ax];
        out.strides[i] = src->strides[ax];
    }
    *dst = out;
    return 1;
}

int eshkol_view_reverse_axis(const eshkol_tensor_view_t* src,
                             uint32_t axis,
                             eshkol_tensor_view_t* dst) {
    if (!src || !dst || axis >= src->rank) return 0;
    const size_t eb = dtype_elem_bytes(src->dtype);
    if (eb == 0) return 0;
    eshkol_tensor_view_t out = *src;
    if (src->shape[axis] > 0) {
        int64_t shift_elems = (src->shape[axis] - 1) * src->strides[axis];
        out.data = (uint8_t*)src->data + shift_elems * (int64_t)eb;
    }
    out.strides[axis] = -src->strides[axis];
    *dst = out;
    return 1;
}

int eshkol_view_slice_axis(const eshkol_tensor_view_t* src,
                           uint32_t axis,
                           int64_t start, int64_t stop, int64_t step,
                           eshkol_tensor_view_t* dst) {
    if (!src || !dst || axis >= src->rank || step <= 0) return 0;
    const size_t eb = dtype_elem_bytes(src->dtype);
    if (eb == 0) return 0;
    const int64_t dim = src->shape[axis];
    if (start < 0) start = 0;
    if (stop > dim) stop = dim;
    if (start > stop) start = stop;
    const int64_t len = (stop > start) ? ((stop - start + step - 1) / step) : 0;
    eshkol_tensor_view_t out = *src;
    if (len > 0) {
        int64_t shift_elems = start * src->strides[axis];
        out.data = (uint8_t*)src->data + shift_elems * (int64_t)eb;
    }
    out.shape[axis] = len;
    out.strides[axis] = src->strides[axis] * step;
    *dst = out;
    return 1;
}

int eshkol_view_broadcast(const eshkol_tensor_view_t* src,
                          uint32_t target_rank,
                          const int64_t* target_shape,
                          eshkol_tensor_view_t* dst) {
    if (!src || !dst || target_rank < src->rank || target_rank > ESHKOL_TENSOR_VIEW_MAX_RANK) {
        return 0;
    }
    if (target_rank > 0 && !target_shape) return 0;
    eshkol_tensor_view_t out;
    memset(&out, 0, sizeof(out));
    out.data = src->data;
    out.rank = target_rank;
    out.dtype = src->dtype;
    out.flags = src->flags | ESHKOL_VIEW_FLAG_READONLY; /* broadcast views are aliased -> readonly */
    const uint32_t pad = target_rank - src->rank;
    for (uint32_t i = 0; i < target_rank; ++i) {
        if (target_shape[i] < 0) return 0;
        out.shape[i] = target_shape[i];
        if (i < pad) {
            out.strides[i] = 0;
        } else {
            const int64_t sd = src->shape[i - pad];
            if (sd == target_shape[i]) {
                out.strides[i] = src->strides[i - pad];
            } else if (sd == 1) {
                out.strides[i] = 0;
            } else {
                return 0; /* incompatible broadcast shape */
            }
        }
    }
    *dst = out;
    return 1;
}

int eshkol_view_diagonal_2d(const eshkol_tensor_view_t* src,
                            eshkol_tensor_view_t* dst) {
    if (!src || !dst || src->rank != 2) return 0;
    eshkol_tensor_view_t out;
    memset(&out, 0, sizeof(out));
    out.data = src->data;
    out.rank = 1;
    out.dtype = src->dtype;
    out.flags = src->flags;
    out.shape[0] = (src->shape[0] < src->shape[1]) ? src->shape[0] : src->shape[1];
    out.strides[0] = src->strides[0] + src->strides[1];
    *dst = out;
    return 1;
}

int64_t eshkol_view_numel(const eshkol_tensor_view_t* v) {
    if (!v) return 0;
    int64_t n = 1;
    for (uint32_t i = 0; i < v->rank; ++i) n *= v->shape[i];
    return n;
}

int eshkol_view_is_c_contiguous(const eshkol_tensor_view_t* v) {
    if (!v) return 0;
    int64_t expected = 1;
    for (int i = (int)v->rank - 1; i >= 0; --i) {
        if (v->shape[i] > 1 && v->strides[i] != expected) return 0;
        expected *= v->shape[i];
    }
    return 1;
}

int eshkol_view_is_fortran_contiguous(const eshkol_tensor_view_t* v) {
    if (!v) return 0;
    int64_t expected = 1;
    for (uint32_t i = 0; i < v->rank; ++i) {
        if (v->shape[i] > 1 && v->strides[i] != expected) return 0;
        expected *= v->shape[i];
    }
    return 1;
}

int64_t eshkol_view_offset(const eshkol_tensor_view_t* v, const int64_t* indices) {
    int64_t off = 0;
    for (uint32_t i = 0; i < v->rank; ++i) {
        off += indices[i] * v->strides[i];
    }
    return off;
}

double eshkol_view_get_f64(const eshkol_tensor_view_t* v, const int64_t* indices) {
    if (!v || !v->data || v->dtype != ESHKOL_VIEW_F64) return 0.0;
    const double* p = (const double*)v->data;
    return p[eshkol_view_offset(v, indices)];
}

int eshkol_view_set_f64(eshkol_tensor_view_t* v, const int64_t* indices, double val) {
    if (!v || !v->data || v->dtype != ESHKOL_VIEW_F64) return 0;
    if (v->flags & ESHKOL_VIEW_FLAG_READONLY) return 0; /* fail closed on readonly/broadcast views */
    double* p = (double*)v->data;
    p[eshkol_view_offset(v, indices)] = val;
    return 1;
}

int eshkol_view_daxpy_1d(double alpha,
                         const eshkol_tensor_view_t* x,
                         eshkol_tensor_view_t* y) {
    if (!x || !y || x->rank != 1 || y->rank != 1 ||
        x->shape[0] != y->shape[0] ||
        x->dtype != ESHKOL_VIEW_F64 || y->dtype != ESHKOL_VIEW_F64 ||
        (y->flags & ESHKOL_VIEW_FLAG_READONLY)) {
        return 0;
    }
    const int64_t n = x->shape[0];
    const int64_t sx = x->strides[0];
    const int64_t sy = y->strides[0];
    const double* xp = (const double*)x->data;
    double* yp = (double*)y->data;
    if (sx == 1 && sy == 1) {
        for (int64_t i = 0; i < n; ++i) yp[i] += alpha * xp[i];
    } else {
        for (int64_t i = 0; i < n; ++i) yp[i * sy] += alpha * xp[i * sx];
    }
    return 1;
}

double eshkol_view_dot_1d(const eshkol_tensor_view_t* x,
                          const eshkol_tensor_view_t* y) {
    if (!x || !y || x->rank != 1 || y->rank != 1 ||
        x->shape[0] != y->shape[0] ||
        x->dtype != ESHKOL_VIEW_F64 || y->dtype != ESHKOL_VIEW_F64) {
        return 0.0;
    }
    const int64_t n = x->shape[0];
    const int64_t sx = x->strides[0];
    const int64_t sy = y->strides[0];
    const double* xp = (const double*)x->data;
    const double* yp = (const double*)y->data;
    double acc = 0.0;
    if (sx == 1 && sy == 1) {
        for (int64_t i = 0; i < n; ++i) acc += xp[i] * yp[i];
    } else {
        for (int64_t i = 0; i < n; ++i) acc += xp[i * sx] * yp[i * sy];
    }
    return acc;
}

static double sum_rec(const eshkol_tensor_view_t* v, uint32_t axis, int64_t base_off) {
    const double* p = (const double*)v->data;
    if (axis == v->rank) return p[base_off];
    double acc = 0.0;
    const int64_t dim = v->shape[axis];
    const int64_t st = v->strides[axis];
    if (axis + 1 == v->rank) {
        for (int64_t i = 0; i < dim; ++i) acc += p[base_off + i * st];
    } else {
        for (int64_t i = 0; i < dim; ++i) acc += sum_rec(v, axis + 1, base_off + i * st);
    }
    return acc;
}

double eshkol_view_sum_f64(const eshkol_tensor_view_t* v) {
    if (!v || !v->data || v->dtype != ESHKOL_VIEW_F64) return 0.0;
    return sum_rec(v, 0, 0);
}

int eshkol_view_matmul_f64(const eshkol_tensor_view_t* a,
                           const eshkol_tensor_view_t* b,
                           eshkol_tensor_view_t* c) {
    if (!a || !b || !c || a->rank != 2 || b->rank != 2 || c->rank != 2) return 0;
    if (a->dtype != ESHKOL_VIEW_F64 || b->dtype != ESHKOL_VIEW_F64 || c->dtype != ESHKOL_VIEW_F64) return 0;
    if (c->flags & ESHKOL_VIEW_FLAG_READONLY) return 0;
    const int64_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    if (b->shape[0] != k || c->shape[0] != m || c->shape[1] != n) return 0;

    const double* ap = (const double*)a->data;
    const double* bp = (const double*)b->data;
    double* cp = (double*)c->data;
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; ++p) {
                acc += ap[i * a->strides[0] + p * a->strides[1]] *
                       bp[p * b->strides[0] + j * b->strides[1]];
            }
            cp[i * c->strides[0] + j * c->strides[1]] = acc;
        }
    }
    return 1;
}
