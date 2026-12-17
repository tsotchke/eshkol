/*
 * ring_carrier.c — Native C/C++ ring-carrier registry implementation
 * (ADR-0034 v1.4.2).
 *
 * Pure C11, zero heap allocation, exact Z/Q/F_p + IEEE binary64 + F64[e]/e^2.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/ring_carrier.h>
#include <limits.h>
#include <string.h>

static const eshkol_ring_carrier_t kCarriers[] = {
#define X(ENUM_NAME, ID, NAME_STR, IS_FIELD, IS_EXACT) \
    { ESHKOL_RING_CARRIER_ABI_VERSION, (uint32_t)(ID), NAME_STR, (IS_FIELD), (IS_EXACT) },
#include <eshkol/core/ring_carriers.def>
#undef X
};

static int64_t i64_abs_u(int64_t x) {
    return x < 0 ? -x : x;
}

static int64_t i64_gcd(int64_t a, int64_t b) {
    a = i64_abs_u(a);
    b = i64_abs_u(b);
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

static int64_t fp_norm(int64_t x, uint32_t p) {
    int64_t m = (int64_t)p;
    int64_t r = x % m;
    return r < 0 ? r + m : r;
}

static int fp_inv(int64_t a, uint32_t p, int64_t *out) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)p, newr = fp_norm(a, p);
    if (newr == 0) return ESHKOL_RING_ERR_ZERO_DIV;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return ESHKOL_RING_ERR_NOT_UNIT;
    *out = fp_norm(t, p);
    return ESHKOL_RING_OK;
}

const eshkol_ring_carrier_t *eshkol_ring_lookup(uint32_t carrier_id) {
    size_t n = sizeof(kCarriers) / sizeof(kCarriers[0]);
    for (size_t i = 0; i < n; ++i) {
        if (kCarriers[i].id == carrier_id) return &kCarriers[i];
    }
    return NULL;
}

size_t eshkol_ring_carrier_count(void) {
    return sizeof(kCarriers) / sizeof(kCarriers[0]);
}

eshkol_ring_elem_t eshkol_ring_make_z(int64_t x) {
    eshkol_ring_elem_t e;
    memset(&e, 0, sizeof(e));
    e.carrier_id = ESHKOL_RING_Z;
    e.v.z = x;
    return e;
}

eshkol_ring_elem_t eshkol_ring_make_q(int64_t num, int64_t den) {
    eshkol_ring_elem_t e;
    memset(&e, 0, sizeof(e));
    e.carrier_id = ESHKOL_RING_Q;
    if (den == 0) {
        e.carrier_id = ESHKOL_RING_INVALID;
        return e;
    }
    if (den < 0) {
        num = -num;
        den = -den;
    }
    if (num == 0) {
        e.v.q.num = 0;
        e.v.q.den = 1;
        return e;
    }
    int64_t g = i64_gcd(num, den);
    e.v.q.num = num / g;
    e.v.q.den = den / g;
    return e;
}

eshkol_ring_elem_t eshkol_ring_make_fp(int64_t x, uint32_t p) {
    eshkol_ring_elem_t e;
    memset(&e, 0, sizeof(e));
    if (p <= 1u) {
        e.carrier_id = ESHKOL_RING_INVALID;
        return e;
    }
    e.carrier_id = ESHKOL_RING_FP;
    e.modulus = p;
    e.v.fp = fp_norm(x, p);
    return e;
}

eshkol_ring_elem_t eshkol_ring_make_f64(double x) {
    eshkol_ring_elem_t e;
    memset(&e, 0, sizeof(e));
    e.carrier_id = ESHKOL_RING_F64;
    e.v.f64 = x;
    return e;
}

eshkol_ring_elem_t eshkol_ring_make_dual(double val, double deriv) {
    eshkol_ring_elem_t e;
    memset(&e, 0, sizeof(e));
    e.carrier_id = ESHKOL_RING_DUAL_F64;
    e.v.dual.val = val;
    e.v.dual.deriv = deriv;
    return e;
}

int eshkol_ring_neg(const eshkol_ring_elem_t *a, eshkol_ring_elem_t *out) {
    if (!a || !out) return ESHKOL_RING_ERR_INVALID;
    switch (a->carrier_id) {
        case ESHKOL_RING_Z:
            if (a->v.z == INT64_MIN) return ESHKOL_RING_ERR_OVERFLOW;
            *out = eshkol_ring_make_z(-a->v.z);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_Q:
            *out = eshkol_ring_make_q(-a->v.q.num, a->v.q.den);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_FP:
            *out = eshkol_ring_make_fp(-a->v.fp, a->modulus);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_F64:
            *out = eshkol_ring_make_f64(-a->v.f64);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_DUAL_F64:
            *out = eshkol_ring_make_dual(-a->v.dual.val, -a->v.dual.deriv);
            return ESHKOL_RING_OK;
        default:
            return ESHKOL_RING_ERR_INVALID;
    }
}

int eshkol_ring_inv(const eshkol_ring_elem_t *a, eshkol_ring_elem_t *out) {
    if (!a || !out) return ESHKOL_RING_ERR_INVALID;
    switch (a->carrier_id) {
        case ESHKOL_RING_Z:
            if (a->v.z == 1 || a->v.z == -1) {
                *out = *a;
                return ESHKOL_RING_OK;
            }
            return a->v.z == 0 ? ESHKOL_RING_ERR_ZERO_DIV : ESHKOL_RING_ERR_NOT_UNIT;
        case ESHKOL_RING_Q:
            if (a->v.q.num == 0) return ESHKOL_RING_ERR_ZERO_DIV;
            *out = eshkol_ring_make_q(a->v.q.den, a->v.q.num);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_FP: {
            int64_t inv = 0;
            int rc = fp_inv(a->v.fp, a->modulus, &inv);
            if (rc != ESHKOL_RING_OK) return rc;
            *out = eshkol_ring_make_fp(inv, a->modulus);
            return ESHKOL_RING_OK;
        }
        case ESHKOL_RING_F64:
            if (a->v.f64 == 0.0) return ESHKOL_RING_ERR_ZERO_DIV;
            *out = eshkol_ring_make_f64(1.0 / a->v.f64);
            return ESHKOL_RING_OK;
        case ESHKOL_RING_DUAL_F64:
            if (a->v.dual.val == 0.0) return ESHKOL_RING_ERR_ZERO_DIV;
            *out = eshkol_ring_make_dual(
                1.0 / a->v.dual.val,
                -a->v.dual.deriv / (a->v.dual.val * a->v.dual.val));
            return ESHKOL_RING_OK;
        default:
            return ESHKOL_RING_ERR_INVALID;
    }
}

int eshkol_ring_binary(eshkol_ring_op_t op,
                       const eshkol_ring_elem_t *a,
                       const eshkol_ring_elem_t *b,
                       eshkol_ring_elem_t *out) {
    if (!a || !b || !out) return ESHKOL_RING_ERR_INVALID;
    if (a->carrier_id != b->carrier_id) return ESHKOL_RING_ERR_MISMATCH;
    if (a->carrier_id == ESHKOL_RING_FP && a->modulus != b->modulus) {
        return ESHKOL_RING_ERR_MISMATCH;
    }

    if (op == ESHKOL_RING_OP_SUB) {
        eshkol_ring_elem_t nb;
        int rc = eshkol_ring_neg(b, &nb);
        if (rc != ESHKOL_RING_OK) return rc;
        return eshkol_ring_binary(ESHKOL_RING_OP_ADD, a, &nb, out);
    }
    if (op == ESHKOL_RING_OP_DIV) {
        eshkol_ring_elem_t ib;
        int rc = eshkol_ring_inv(b, &ib);
        if (rc != ESHKOL_RING_OK) return rc;
        return eshkol_ring_binary(ESHKOL_RING_OP_MUL, a, &ib, out);
    }

    switch (a->carrier_id) {
        case ESHKOL_RING_Z: {
            int64_t r = 0;
            if (op == ESHKOL_RING_OP_ADD) {
                if (__builtin_add_overflow(a->v.z, b->v.z, &r)) return ESHKOL_RING_ERR_OVERFLOW;
            } else {
                if (__builtin_mul_overflow(a->v.z, b->v.z, &r)) return ESHKOL_RING_ERR_OVERFLOW;
            }
            *out = eshkol_ring_make_z(r);
            return ESHKOL_RING_OK;
        }
        case ESHKOL_RING_Q: {
            __int128 num = 0, den = 1;
            if (op == ESHKOL_RING_OP_ADD) {
                num = (__int128)a->v.q.num * b->v.q.den + (__int128)b->v.q.num * a->v.q.den;
                den = (__int128)a->v.q.den * b->v.q.den;
            } else {
                num = (__int128)a->v.q.num * b->v.q.num;
                den = (__int128)a->v.q.den * b->v.q.den;
            }
            if (num > INT64_MAX || num < INT64_MIN || den > INT64_MAX || den <= 0) {
                return ESHKOL_RING_ERR_OVERFLOW;
            }
            *out = eshkol_ring_make_q((int64_t)num, (int64_t)den);
            return ESHKOL_RING_OK;
        }
        case ESHKOL_RING_FP: {
            int64_t r = (op == ESHKOL_RING_OP_ADD)
                ? (a->v.fp + b->v.fp)
                : ((__int128)a->v.fp * b->v.fp) % (int64_t)a->modulus;
            *out = eshkol_ring_make_fp(r, a->modulus);
            return ESHKOL_RING_OK;
        }
        case ESHKOL_RING_F64:
            *out = eshkol_ring_make_f64(op == ESHKOL_RING_OP_ADD
                ? (a->v.f64 + b->v.f64)
                : (a->v.f64 * b->v.f64));
            return ESHKOL_RING_OK;
        case ESHKOL_RING_DUAL_F64:
            if (op == ESHKOL_RING_OP_ADD) {
                *out = eshkol_ring_make_dual(
                    a->v.dual.val + b->v.dual.val,
                    a->v.dual.deriv + b->v.dual.deriv);
            } else {
                *out = eshkol_ring_make_dual(
                    a->v.dual.val * b->v.dual.val,
                    a->v.dual.val * b->v.dual.deriv + a->v.dual.deriv * b->v.dual.val);
            }
            return ESHKOL_RING_OK;
        default:
            return ESHKOL_RING_ERR_INVALID;
    }
}

int eshkol_ring_equal(const eshkol_ring_elem_t *a, const eshkol_ring_elem_t *b) {
    if (!a || !b || a->carrier_id != b->carrier_id) return 0;
    switch (a->carrier_id) {
        case ESHKOL_RING_Z:
            return a->v.z == b->v.z;
        case ESHKOL_RING_Q:
            return a->v.q.num == b->v.q.num && a->v.q.den == b->v.q.den;
        case ESHKOL_RING_FP:
            return a->modulus == b->modulus && a->v.fp == b->v.fp;
        case ESHKOL_RING_F64:
            return a->v.f64 == b->v.f64;
        case ESHKOL_RING_DUAL_F64:
            return a->v.dual.val == b->v.dual.val && a->v.dual.deriv == b->v.dual.deriv;
        default:
            return 0;
    }
}
