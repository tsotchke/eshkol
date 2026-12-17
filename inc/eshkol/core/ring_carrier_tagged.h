/*
 * ring_carrier_tagged.h — Tagged-value polymorphic dispatch bridge over the
 * native ADR-0034 ring-carrier registry (Z, Q, F64, DUAL_F64).
 *
 * Bridges Eshkol's runtime `eshkol_tagged_value_t` (ABI v1 & v2 aware) to
 * `eshkol_ring_binary` / `eshkol_ring_neg` / `eshkol_ring_inv` with exact
 * numeric-tower promotion (Z -> Q -> F64 -> DUAL_F64) and canonical
 * denominator-1 demotion back to INT64.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_CORE_RING_CARRIER_TAGGED_H
#define ESHKOL_CORE_RING_CARRIER_TAGGED_H

#include <eshkol/eshkol.h>
#include <eshkol/core/ring_carrier.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Attempt to convert a tagged runtime value into a native ring element.
 * Returns ESHKOL_RING_OK on success, or ESHKOL_RING_ERR_INVALID if the value
 * requires the bignum/complex/arbitrary-precision fallback path.
 */
int eshkol_ring_from_tagged(eshkol_tagged_value_t val, eshkol_ring_elem_t *out);

/**
 * Materialize a native ring element back into a tagged runtime value.
 * Allocates rational / dual payloads in `arena` when needed (may be NULL for
 * scalar Z / F64 results). Exact Q values with den == 1 demote to INT64.
 */
int eshkol_ring_to_tagged(const eshkol_ring_elem_t *elem,
                          void *arena,
                          eshkol_tagged_value_t *out);

/**
 * Polymorphic binary ring operation on tagged runtime values with automatic
 * tower promotion (Z -> Q -> F64 -> DUAL_F64). Division on Z promotes to Q
 * so exactness is preserved.
 */
int eshkol_ring_tagged_binary(eshkol_ring_op_t op,
                              eshkol_tagged_value_t a,
                              eshkol_tagged_value_t b,
                              void *arena,
                              eshkol_tagged_value_t *out);

int eshkol_ring_tagged_neg(eshkol_tagged_value_t a,
                           void *arena,
                           eshkol_tagged_value_t *out);

int eshkol_ring_tagged_inv(eshkol_tagged_value_t a,
                           void *arena,
                           eshkol_tagged_value_t *out);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_CORE_RING_CARRIER_TAGGED_H */
