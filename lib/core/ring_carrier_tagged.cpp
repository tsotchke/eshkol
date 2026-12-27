/*
 * ring_carrier_tagged.cpp — Tagged-value polymorphic dispatch bridge over the
 * native ADR-0034 ring-carrier registry (ABI v1 & v2 safe).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/ring_carrier_tagged.h>
#include <eshkol/core/rational.h>

extern "C" void* arena_allocate(arena_t* arena, size_t size);

#include <cstdint>

namespace {

int ring_rank(uint32_t id) {
    switch (id) {
        case ESHKOL_RING_Z:        return 1;
        case ESHKOL_RING_Q:        return 2;
        case ESHKOL_RING_F64:      return 3;
        case ESHKOL_RING_DUAL_F64: return 4;
        default:                   return 0;
    }
}

bool promote_to(const eshkol_ring_elem_t& src, uint32_t target_id, eshkol_ring_elem_t* dst) {
    if (src.carrier_id == target_id) {
        *dst = src;
        return true;
    }
    switch (target_id) {
        case ESHKOL_RING_Q:
            if (src.carrier_id == ESHKOL_RING_Z) {
                *dst = eshkol_ring_make_q(src.v.z, 1);
                return true;
            }
            return false;
        case ESHKOL_RING_F64:
            if (src.carrier_id == ESHKOL_RING_Z) {
                *dst = eshkol_ring_make_f64(static_cast<double>(src.v.z));
                return true;
            }
            if (src.carrier_id == ESHKOL_RING_Q) {
                *dst = eshkol_ring_make_f64(
                    static_cast<double>(src.v.q.num) / static_cast<double>(src.v.q.den));
                return true;
            }
            return false;
        case ESHKOL_RING_DUAL_F64:
            if (src.carrier_id == ESHKOL_RING_Z) {
                *dst = eshkol_ring_make_dual(static_cast<double>(src.v.z), 0.0);
                return true;
            }
            if (src.carrier_id == ESHKOL_RING_Q) {
                *dst = eshkol_ring_make_dual(
                    static_cast<double>(src.v.q.num) / static_cast<double>(src.v.q.den), 0.0);
                return true;
            }
            if (src.carrier_id == ESHKOL_RING_F64) {
                *dst = eshkol_ring_make_dual(src.v.f64, 0.0);
                return true;
            }
            return false;
        default:
            return false;
    }
}

}  // namespace

extern "C" int eshkol_ring_from_tagged(eshkol_tagged_value_t val, eshkol_ring_elem_t *out) {
    if (!out) return ESHKOL_RING_ERR_INVALID;
    const uint8_t base = ESHKOL_GET_BASE_TYPE(val.type);
    if (base == ESHKOL_VALUE_INT64) {
        *out = eshkol_ring_make_z(val.data.int_val);
        return ESHKOL_RING_OK;
    }
    if (base == ESHKOL_VALUE_DOUBLE) {
        *out = eshkol_ring_make_f64(val.data.double_val);
        return ESHKOL_RING_OK;
    }
    if (base == ESHKOL_VALUE_HEAP_PTR && val.data.ptr_val != 0) {
        void* ptr = reinterpret_cast<void*>(val.data.ptr_val);
        const uint8_t sub = ESHKOL_GET_SUBTYPE(ptr);
        if (sub == HEAP_SUBTYPE_RATIONAL) {
            const auto* r = static_cast<const eshkol_rational_t*>(ptr);
            if (r->is_big != 0) {
                /* Arbitrary-precision bignum rationals fall back to rational.cpp */
                return ESHKOL_RING_ERR_OVERFLOW;
            }
            *out = eshkol_ring_make_q(r->numerator, r->denominator);
            return ESHKOL_RING_OK;
        }
    }
    if (base == ESHKOL_VALUE_DUAL_NUMBER && val.data.ptr_val != 0) {
        const auto* d = reinterpret_cast<const eshkol_dual_number_t*>(val.data.ptr_val);
        *out = eshkol_ring_make_dual(d->value, d->derivative);
        return ESHKOL_RING_OK;
    }
    return ESHKOL_RING_ERR_INVALID;
}

extern "C" int eshkol_ring_to_tagged(const eshkol_ring_elem_t *elem,
                                     void *arena,
                                     eshkol_tagged_value_t *out) {
    if (!elem || !out) return ESHKOL_RING_ERR_INVALID;
    out->flags = 0;
    out->reserved = 0;
    switch (elem->carrier_id) {
        case ESHKOL_RING_Z:
            out->type = ESHKOL_VALUE_INT64;
            out->data.int_val = elem->v.z;
            return ESHKOL_RING_OK;
        case ESHKOL_RING_Q:
            if (elem->v.q.den == 1) {
                out->type = ESHKOL_VALUE_INT64;
                out->data.int_val = elem->v.q.num;
                return ESHKOL_RING_OK;
            }
            if (!arena) return ESHKOL_RING_ERR_INVALID;
            {
                void* rptr = eshkol_rational_create(arena, elem->v.q.num, elem->v.q.den);
                if (!rptr) return ESHKOL_RING_ERR_INVALID;
                out->type = ESHKOL_VALUE_HEAP_PTR;
                out->data.ptr_val = reinterpret_cast<uint64_t>(rptr);
                return ESHKOL_RING_OK;
            }
        case ESHKOL_RING_F64:
            out->type = ESHKOL_VALUE_DOUBLE;
            out->data.double_val = elem->v.f64;
            return ESHKOL_RING_OK;
        case ESHKOL_RING_DUAL_F64:
            if (!arena) return ESHKOL_RING_ERR_INVALID;
            {
                auto* d = static_cast<eshkol_dual_number_t*>(
                    arena_allocate(static_cast<arena_t*>(arena), sizeof(eshkol_dual_number_t)));
                if (!d) return ESHKOL_RING_ERR_INVALID;
                d->value = elem->v.dual.val;
                d->derivative = elem->v.dual.deriv;
                out->type = ESHKOL_VALUE_DUAL_NUMBER;
                out->data.ptr_val = reinterpret_cast<uint64_t>(d);
                return ESHKOL_RING_OK;
            }
        default:
            return ESHKOL_RING_ERR_INVALID;
    }
}

extern "C" int eshkol_ring_tagged_binary(eshkol_ring_op_t op,
                                         eshkol_tagged_value_t a,
                                         eshkol_tagged_value_t b,
                                         void *arena,
                                         eshkol_tagged_value_t *out) {
    if (!out) return ESHKOL_RING_ERR_INVALID;
    eshkol_ring_elem_t ea{}, eb{};
    int rc = eshkol_ring_from_tagged(a, &ea);
    if (rc != ESHKOL_RING_OK) return rc;
    rc = eshkol_ring_from_tagged(b, &eb);
    if (rc != ESHKOL_RING_OK) return rc;

    uint32_t target = (ring_rank(ea.carrier_id) >= ring_rank(eb.carrier_id))
                          ? ea.carrier_id
                          : eb.carrier_id;
    /* Exact integer division promotes to Q rather than truncating */
    if (op == ESHKOL_RING_OP_DIV && target == ESHKOL_RING_Z) {
        target = ESHKOL_RING_Q;
    }

    eshkol_ring_elem_t pa{}, pb{}, res{};
    if (!promote_to(ea, target, &pa) || !promote_to(eb, target, &pb)) {
        return ESHKOL_RING_ERR_MISMATCH;
    }
    rc = eshkol_ring_binary(op, &pa, &pb, &res);
    if (rc != ESHKOL_RING_OK) return rc;
    return eshkol_ring_to_tagged(&res, arena, out);
}

extern "C" int eshkol_ring_tagged_neg(eshkol_tagged_value_t a,
                                      void *arena,
                                      eshkol_tagged_value_t *out) {
    if (!out) return ESHKOL_RING_ERR_INVALID;
    eshkol_ring_elem_t ea{}, res{};
    int rc = eshkol_ring_from_tagged(a, &ea);
    if (rc != ESHKOL_RING_OK) return rc;
    rc = eshkol_ring_neg(&ea, &res);
    if (rc != ESHKOL_RING_OK) return rc;
    return eshkol_ring_to_tagged(&res, arena, out);
}

extern "C" int eshkol_ring_tagged_inv(eshkol_tagged_value_t a,
                                      void *arena,
                                      eshkol_tagged_value_t *out) {
    if (!out) return ESHKOL_RING_ERR_INVALID;
    eshkol_ring_elem_t ea{}, pa{}, res{};
    int rc = eshkol_ring_from_tagged(a, &ea);
    if (rc != ESHKOL_RING_OK) return rc;
    if (ea.carrier_id == ESHKOL_RING_Z) {
        promote_to(ea, ESHKOL_RING_Q, &pa);
    } else {
        pa = ea;
    }
    rc = eshkol_ring_inv(&pa, &res);
    if (rc != ESHKOL_RING_OK) return rc;
    return eshkol_ring_to_tagged(&res, arena, out);
}
