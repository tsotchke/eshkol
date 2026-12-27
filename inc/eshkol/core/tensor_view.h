/*
 * tensor_view.h — Zero-copy strided N-dimensional tensor view (ADR-0066 Phase 3/6).
 *
 * Layout-compatible with Fortran 2018 ISO_Fortran_binding (CFI_cdesc_t) and
 * DLPack strided views: supports O(1) zero-copy slice, transpose, reverse
 * (negative stride), broadcast (zero stride), and diagonal views over any
 * caller-owned contiguous or strided double/int64 buffer.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_CORE_TENSOR_VIEW_H
#define ESHKOL_CORE_TENSOR_VIEW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_TENSOR_VIEW_MAX_RANK 16

typedef enum eshkol_view_dtype {
    ESHKOL_VIEW_F64 = 0,
    ESHKOL_VIEW_F32 = 1,
    ESHKOL_VIEW_I64 = 2,
    ESHKOL_VIEW_I32 = 3,
    ESHKOL_VIEW_C128 = 4
} eshkol_view_dtype_t;

typedef struct eshkol_tensor_view {
    void* data;                                     /* Element-offset base pointer */
    int64_t shape[ESHKOL_TENSOR_VIEW_MAX_RANK];     /* Extent along each axis */
    int64_t strides[ESHKOL_TENSOR_VIEW_MAX_RANK];   /* Signed element strides (not bytes) */
    uint32_t rank;                                  /* Number of active axes (0..16) */
    uint32_t dtype;                                 /* eshkol_view_dtype_t */
    uint32_t flags;                                 /* Bit 0: readonly, Bit 1: noalias */
    uint32_t reserved;
} eshkol_tensor_view_t;

#define ESHKOL_VIEW_FLAG_READONLY (1u << 0)
#define ESHKOL_VIEW_FLAG_NOALIAS  (1u << 1)

/* Construction (C row-major or Fortran column-major, zero copy). */
int eshkol_view_init_c_order(eshkol_tensor_view_t* v, void* data,
                             eshkol_view_dtype_t dtype, uint32_t rank,
                             const int64_t* shape, uint32_t flags);
int eshkol_view_init_fortran_order(eshkol_tensor_view_t* v, void* data,
                                   eshkol_view_dtype_t dtype, uint32_t rank,
                                   const int64_t* shape, uint32_t flags);

/* O(1) zero-copy view transformations (no allocation). */
int eshkol_view_transpose(const eshkol_tensor_view_t* src,
                          const uint32_t* perm, /* NULL => reverse all axes */
                          eshkol_tensor_view_t* dst);
int eshkol_view_reverse_axis(const eshkol_tensor_view_t* src,
                             uint32_t axis,
                             eshkol_tensor_view_t* dst);
int eshkol_view_slice_axis(const eshkol_tensor_view_t* src,
                           uint32_t axis,
                           int64_t start, int64_t stop, int64_t step,
                           eshkol_tensor_view_t* dst);
int eshkol_view_broadcast(const eshkol_tensor_view_t* src,
                          uint32_t target_rank,
                          const int64_t* target_shape,
                          eshkol_tensor_view_t* dst);
int eshkol_view_diagonal_2d(const eshkol_tensor_view_t* src,
                            eshkol_tensor_view_t* dst);

/* Queries & element access. */
int64_t eshkol_view_numel(const eshkol_tensor_view_t* v);
int eshkol_view_is_c_contiguous(const eshkol_tensor_view_t* v);
int eshkol_view_is_fortran_contiguous(const eshkol_tensor_view_t* v);
int64_t eshkol_view_offset(const eshkol_tensor_view_t* v, const int64_t* indices);
double eshkol_view_get_f64(const eshkol_tensor_view_t* v, const int64_t* indices);
int eshkol_view_set_f64(eshkol_tensor_view_t* v, const int64_t* indices, double val);

/* Fortran/APL-parity strided numeric kernels (zero intermediate allocation). */
int eshkol_view_daxpy_1d(double alpha,
                         const eshkol_tensor_view_t* x,
                         eshkol_tensor_view_t* y);
double eshkol_view_dot_1d(const eshkol_tensor_view_t* x,
                          const eshkol_tensor_view_t* y);
double eshkol_view_sum_f64(const eshkol_tensor_view_t* v);
int eshkol_view_matmul_f64(const eshkol_tensor_view_t* a,
                           const eshkol_tensor_view_t* b,
                           eshkol_tensor_view_t* c);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_CORE_TENSOR_VIEW_H */
