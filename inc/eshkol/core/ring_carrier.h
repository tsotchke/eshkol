/*
 * ring_carrier.h — Native C/C++ ring-carrier registry (ADR-0034 v1.4.2).
 *
 * Provides a single ABI-pinned native dispatch surface (`eshkol_ring_binary`,
 * `eshkol_ring_neg`, `eshkol_ring_inv`, `eshkol_ring_equal`) over Z, Q, F_p,
 * IEEE binary64, and dual numbers F64[eps]/eps^2.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_CORE_RING_CARRIER_H
#define ESHKOL_CORE_RING_CARRIER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_RING_CARRIER_ABI_VERSION 1u

typedef enum eshkol_ring_carrier_id {
    ESHKOL_RING_INVALID = 0,
#define X(ENUM_NAME, ID, NAME_STR, IS_FIELD, IS_EXACT) ENUM_NAME = ID,
#include <eshkol/core/ring_carriers.def>
#undef X
    ESHKOL_RING_MAX_ID
} eshkol_ring_carrier_id_t;

typedef enum eshkol_ring_op {
    ESHKOL_RING_OP_ADD = 0,
    ESHKOL_RING_OP_SUB = 1,
    ESHKOL_RING_OP_MUL = 2,
    ESHKOL_RING_OP_DIV = 3
} eshkol_ring_op_t;

typedef enum eshkol_ring_status {
    ESHKOL_RING_OK = 0,
    ESHKOL_RING_ERR_INVALID = -1,
    ESHKOL_RING_ERR_MISMATCH = -2,
    ESHKOL_RING_ERR_ZERO_DIV = -3,
    ESHKOL_RING_ERR_NOT_UNIT = -4,
    ESHKOL_RING_ERR_OVERFLOW = -5
} eshkol_ring_status_t;

typedef struct eshkol_ring_elem {
    uint32_t carrier_id;
    uint32_t modulus; /* used by ESHKOL_RING_FP (prime p > 1) */
    union {
        int64_t z;
        struct { int64_t num; int64_t den; } q;
        int64_t fp;
        double f64;
        struct { double val; double deriv; } dual;
    } v;
} eshkol_ring_elem_t;

typedef struct eshkol_ring_carrier {
    uint32_t    abi_version;
    uint32_t    id;
    const char *name;
    int         is_field;
    int         is_exact;
} eshkol_ring_carrier_t;

const eshkol_ring_carrier_t *eshkol_ring_lookup(uint32_t carrier_id);
size_t eshkol_ring_carrier_count(void);

eshkol_ring_elem_t eshkol_ring_make_z(int64_t x);
eshkol_ring_elem_t eshkol_ring_make_q(int64_t num, int64_t den);
eshkol_ring_elem_t eshkol_ring_make_fp(int64_t x, uint32_t p);
eshkol_ring_elem_t eshkol_ring_make_f64(double x);
eshkol_ring_elem_t eshkol_ring_make_dual(double val, double deriv);

int eshkol_ring_binary(eshkol_ring_op_t op,
                       const eshkol_ring_elem_t *a,
                       const eshkol_ring_elem_t *b,
                       eshkol_ring_elem_t *out);
int eshkol_ring_neg(const eshkol_ring_elem_t *a, eshkol_ring_elem_t *out);
int eshkol_ring_inv(const eshkol_ring_elem_t *a, eshkol_ring_elem_t *out);
int eshkol_ring_equal(const eshkol_ring_elem_t *a, const eshkol_ring_elem_t *b);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_CORE_RING_CARRIER_H */
