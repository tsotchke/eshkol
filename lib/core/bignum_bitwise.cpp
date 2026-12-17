/*
 * Bignum Bitwise Operations Implementation for Eshkol
 * Split from lib/core/bignum.cpp (v1.4.1 decomposition; zero ABI change).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include "bignum_internal.h"
#include <cstdio>
#include <cstdlib>

extern "C" {

/* ===== Bitwise Operations ===== */

/* Helper: convert sign-magnitude bignum to two's complement limbs.
 * For non-negative: limbs unchanged.
 * For negative: negate = flip all bits + 1 (to get two's complement). */
static void to_twos_complement(const eshkol_bignum_t* a, uint64_t* out, uint32_t n) {
    uint64_t* limbs = BIGNUM_LIMBS((eshkol_bignum_t*)a);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = (i < a->num_limbs) ? limbs[i] : 0;
    }
    if (a->sign) {
        /* Negate: flip all bits, add 1 */
        uint64_t carry = 1;
        for (uint32_t i = 0; i < n; i++) {
            out[i] = ~out[i];
            __uint128_t sum = ((__uint128_t)out[i]) + carry;
            out[i] = (uint64_t)sum;
            carry = (uint64_t)(sum >> 64);
        }
    }
}

/* Helper: convert two's complement limbs back to sign-magnitude bignum */
static eshkol_bignum_t* from_twos_complement(arena_t* arena, const uint64_t* tc, uint32_t n) {
    bool negative = (tc[n - 1] >> 63) != 0;
    uint64_t work[128];
    for (uint32_t i = 0; i < n; i++) work[i] = tc[i];

    if (negative) {
        /* Negate back: flip + 1 */
        uint64_t carry = 1;
        for (uint32_t i = 0; i < n; i++) {
            work[i] = ~work[i];
            __uint128_t sum = ((__uint128_t)work[i]) + carry;
            work[i] = (uint64_t)sum;
            carry = (uint64_t)(sum >> 64);
        }
    }

    /* Trim leading zeros */
    uint32_t actual = n;
    while (actual > 1 && work[actual - 1] == 0) actual--;

    eshkol_bignum_t* result = bignum_alloc(arena, actual);
    if (!result) return nullptr;
    result->sign = negative ? 1 : 0;
    memcpy(BIGNUM_LIMBS(result), work, actual * sizeof(uint64_t));
    return result;
}

/**
 * @brief Bitwise AND of two bignums, using two's-complement semantics.
 *
 * Negative operands are treated as an infinite-precision two's-complement
 * bit string (R7RS bitwise-and semantics), not as sign+magnitude.
 *
 * @param arena Arena to allocate the result from.
 * @param a Left operand.
 * @param b Right operand.
 * @return Newly allocated bignum, or NULL if any argument is NULL.
 */
eshkol_bignum_t* eshkol_bignum_bitwise_and(arena_t* arena, const eshkol_bignum_t* a, const eshkol_bignum_t* b) {
    if (!arena || !a || !b) return nullptr;
    /* Use enough limbs + 1 sign extension limb */
    uint32_t n = (a->num_limbs > b->num_limbs ? a->num_limbs : b->num_limbs) + 1;
    if (n > 127) n = 127;
    uint64_t tc_a[128], tc_b[128], tc_r[128];
    to_twos_complement(a, tc_a, n);
    to_twos_complement(b, tc_b, n);
    /* Sign extend */
    uint64_t ext_a = a->sign ? UINT64_MAX : 0;
    uint64_t ext_b = b->sign ? UINT64_MAX : 0;
    for (uint32_t i = a->num_limbs; i < n; i++) tc_a[i] = ext_a;
    for (uint32_t i = b->num_limbs; i < n; i++) tc_b[i] = ext_b;
    for (uint32_t i = 0; i < n; i++) tc_r[i] = tc_a[i] & tc_b[i];
    return from_twos_complement(arena, tc_r, n);
}

/**
 * @brief Bitwise OR of two bignums, using two's-complement semantics.
 *
 * @param arena Arena to allocate the result from.
 * @param a Left operand.
 * @param b Right operand.
 * @return Newly allocated bignum, or NULL if any argument is NULL.
 */
eshkol_bignum_t* eshkol_bignum_bitwise_or(arena_t* arena, const eshkol_bignum_t* a, const eshkol_bignum_t* b) {
    if (!arena || !a || !b) return nullptr;
    uint32_t n = (a->num_limbs > b->num_limbs ? a->num_limbs : b->num_limbs) + 1;
    if (n > 127) n = 127;
    uint64_t tc_a[128], tc_b[128], tc_r[128];
    to_twos_complement(a, tc_a, n);
    to_twos_complement(b, tc_b, n);
    uint64_t ext_a = a->sign ? UINT64_MAX : 0;
    uint64_t ext_b = b->sign ? UINT64_MAX : 0;
    for (uint32_t i = a->num_limbs; i < n; i++) tc_a[i] = ext_a;
    for (uint32_t i = b->num_limbs; i < n; i++) tc_b[i] = ext_b;
    for (uint32_t i = 0; i < n; i++) tc_r[i] = tc_a[i] | tc_b[i];
    return from_twos_complement(arena, tc_r, n);
}

/**
 * @brief Bitwise XOR of two bignums, using two's-complement semantics.
 *
 * @param arena Arena to allocate the result from.
 * @param a Left operand.
 * @param b Right operand.
 * @return Newly allocated bignum, or NULL if any argument is NULL.
 */
eshkol_bignum_t* eshkol_bignum_bitwise_xor(arena_t* arena, const eshkol_bignum_t* a, const eshkol_bignum_t* b) {
    if (!arena || !a || !b) return nullptr;
    uint32_t n = (a->num_limbs > b->num_limbs ? a->num_limbs : b->num_limbs) + 1;
    if (n > 127) n = 127;
    uint64_t tc_a[128], tc_b[128], tc_r[128];
    to_twos_complement(a, tc_a, n);
    to_twos_complement(b, tc_b, n);
    uint64_t ext_a = a->sign ? UINT64_MAX : 0;
    uint64_t ext_b = b->sign ? UINT64_MAX : 0;
    for (uint32_t i = a->num_limbs; i < n; i++) tc_a[i] = ext_a;
    for (uint32_t i = b->num_limbs; i < n; i++) tc_b[i] = ext_b;
    for (uint32_t i = 0; i < n; i++) tc_r[i] = tc_a[i] ^ tc_b[i];
    return from_twos_complement(arena, tc_r, n);
}

/**
 * @brief Bitwise NOT (one's-complement negation) of a bignum.
 *
 * Computed as -(a + 1), matching two's-complement bitwise-not semantics.
 *
 * @param arena Arena to allocate the result from.
 * @param a Operand.
 * @return Newly allocated bignum equal to ~a, or NULL if @p a is NULL.
 */
eshkol_bignum_t* eshkol_bignum_bitwise_not(arena_t* arena, const eshkol_bignum_t* a) {
    if (!arena || !a) return nullptr;
    /* NOT(x) = -(x+1) in two's complement = negate then subtract 1 */
    /* Equivalent: flip sign, subtract 1 if was positive, add 1 if was negative */
    eshkol_bignum_t* one = eshkol_bignum_from_int64(arena, 1);
    if (a->sign) {
        /* NOT of negative: result = |a| - 1 */
        eshkol_bignum_t* abs_a = eshkol_bignum_neg(arena, a);
        return eshkol_bignum_sub(arena, abs_a, one);
    } else {
        /* NOT of non-negative: result = -(a + 1) */
        eshkol_bignum_t* a_plus_1 = eshkol_bignum_add(arena, a, one);
        return eshkol_bignum_neg(arena, a_plus_1);
    }
}

/**
 * @brief Arithmetic bit shift of a bignum by a signed bit count.
 *
 * A positive @p count shifts left (multiplies by 2^count); a negative
 * @p count performs an arithmetic right shift, rounding toward -infinity
 * for negative values (matching R7RS arithmetic-shift).
 *
 * @param arena Arena to allocate the result from.
 * @param a Value to shift.
 * @param count Signed shift amount in bits.
 * @return Newly allocated shifted bignum, or NULL if @p a is NULL.
 */
eshkol_bignum_t* eshkol_bignum_shift(arena_t* arena, const eshkol_bignum_t* a, int64_t count) {
    if (!arena || !a) return nullptr;
    if (eshkol_bignum_is_zero(a) || count == 0) {
        return eshkol_bignum_from_int64(arena, 0);
    }

    if (count > 0) {
        /* Left shift by count bits */
        uint64_t ucount = (uint64_t)count;
        uint64_t word_shift = ucount / 64u;
        uint32_t bit_shift = (uint32_t)(ucount % 64u);
        if (word_shift > kMaxBignumLimbs) return nullptr;
        uint64_t new_limbs64 = (uint64_t)a->num_limbs + word_shift + 1u;
        if (new_limbs64 > kMaxBignumLimbs) return nullptr;
        uint32_t new_limbs = (uint32_t)new_limbs64;
        uint32_t wshift32 = (uint32_t)word_shift;

        eshkol_bignum_t* result = bignum_alloc(arena, new_limbs);
        if (!result) return nullptr;
        result->sign = a->sign;
        uint64_t* rl = BIGNUM_LIMBS(result);
        uint64_t* al = BIGNUM_LIMBS((eshkol_bignum_t*)a);
        for (uint32_t i = 0; i < a->num_limbs; i++) {
            rl[i + wshift32] |= (bit_shift == 0) ? al[i] : (al[i] << bit_shift);
            if (bit_shift > 0 && i + wshift32 + 1 < new_limbs) {
                rl[i + wshift32 + 1] |= al[i] >> (64 - bit_shift);
            }
        }
        /* Trim */
        while (result->num_limbs > 1 && rl[result->num_limbs - 1] == 0) result->num_limbs--;
        return result;
    } else {
        /* Right shift (arithmetic): shift towards zero */
        uint64_t rcount = (uint64_t)0 - (uint64_t)count;
        uint64_t word_shift = rcount / 64u;
        uint32_t bit_shift = (uint32_t)(rcount % 64u);

        if (word_shift >= (uint64_t)a->num_limbs) {
            /* Shifted all bits away */
            return a->sign ? eshkol_bignum_from_int64(arena, -1) : eshkol_bignum_from_int64(arena, 0);
        }

        uint32_t wshift32 = (uint32_t)word_shift;
        uint32_t new_limbs = a->num_limbs - wshift32;
        eshkol_bignum_t* result = bignum_alloc(arena, new_limbs);
        if (!result) return nullptr;
        result->sign = a->sign;
        uint64_t* rl = BIGNUM_LIMBS(result);
        uint64_t* al = BIGNUM_LIMBS((eshkol_bignum_t*)a);
        for (uint32_t i = 0; i < new_limbs; i++) {
            uint32_t src = i + wshift32;
            rl[i] = (bit_shift == 0) ? al[src] : (al[src] >> bit_shift);
            if (bit_shift > 0 && src + 1 < a->num_limbs) {
                rl[i] |= al[src + 1] << (64 - bit_shift);
            }
        }
        /* Trim */
        while (result->num_limbs > 1 && rl[result->num_limbs - 1] == 0) result->num_limbs--;
        /* For negative numbers, arithmetic right shift rounds toward -infinity */
        if (a->sign && eshkol_bignum_is_zero(result)) {
            return eshkol_bignum_from_int64(arena, -1);
        }
        return result;
    }
}

/** @brief Portable 64-bit set-bit count (SWAR; no compiler builtins). */
static int64_t bignum_popcount64(uint64_t v) {
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int64_t)((v * 0x0101010101010101ULL) >> 56);
}

/**
 * @brief Population count of a bignum (see bignum.h for the full contract).
 *
 * Non-negative values: count the 1 bits across the magnitude limbs.
 *
 * Negative values: a negative integer's two's-complement bit string is
 * infinite, so the R6RS `bitwise-bit-count` convention applies —
 * `bit-count(a) = -1 - bit-count(~a)`. For a < 0, `~a == |a| - 1`, so the
 * magnitude limbs are decremented by one (with borrow propagation) as they
 * are counted. `a->sign` implies `|a| >= 1`, so the borrow cannot underflow.
 */
int64_t eshkol_bignum_popcount(const eshkol_bignum_t* a) {
    if (!a) return 0;

    const uint64_t* limbs = BIGNUM_LIMBS(a);
    int64_t count = 0;

    if (!a->sign) {
        for (uint32_t i = 0; i < a->num_limbs; i++) {
            count += bignum_popcount64(limbs[i]);
        }
        return count;
    }

    int borrow = 1;
    for (uint32_t i = 0; i < a->num_limbs; i++) {
        uint64_t limb = limbs[i];
        if (borrow) {
            if (limb == 0) {
                limb = ~(uint64_t)0;   /* borrow propagates to the next limb */
            } else {
                limb -= 1;
                borrow = 0;
            }
        }
        count += bignum_popcount64(limb);
    }
    return -1 - count;
}

/**
 * @brief Dispatch a bitwise operation on tagged numeric values, using bignum bitwise ops.
 *
 * Promotes INT64 operands to bignum as needed, then demotes an int64-sized
 * result back to a tagged INT64 to avoid unnecessary bignum overhead.
 *
 * @param arena Arena to allocate any intermediate/result bignum from.
 * @param left Left operand (tagged INT64 or bignum HEAP_PTR).
 * @param right Right operand; ignored for the unary NOT operation.
 * @param op Operation selector: 0=and, 1=or, 2=xor, 3=not, 4=arithmetic-shift,
 *           5=popcount/bit-count (unary).
 * @param[out] result Tagged value written with the operation's result (0 if operands are invalid).
 */
void eshkol_bignum_bitwise_tagged(arena_t* arena,
    const eshkol_tagged_value_t* left, const eshkol_tagged_value_t* right,
    int op, eshkol_tagged_value_t* result) {
    if (!result) return;

    /* Extract or promote operands to bignum */
    auto to_bignum = [&](const eshkol_tagged_value_t* val) -> const eshkol_bignum_t* {
        if (!val) return nullptr;
        if (val->type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            if (hdr->subtype == HEAP_SUBTYPE_BIGNUM) {
                return (const eshkol_bignum_t*)val->data.ptr_val;
            }
        }
        if (val->type == ESHKOL_VALUE_INT64) {
            return eshkol_bignum_from_int64(arena, val->data.int_val);
        }
        return nullptr;
    };

    const eshkol_bignum_t* a = to_bignum(left);
    eshkol_bignum_t* res = nullptr;

    switch (op) {
        case 0: { /* and */
            const eshkol_bignum_t* b = to_bignum(right);
            if (a && b) res = eshkol_bignum_bitwise_and(arena, a, b);
            break;
        }
        case 1: { /* or */
            const eshkol_bignum_t* b = to_bignum(right);
            if (a && b) res = eshkol_bignum_bitwise_or(arena, a, b);
            break;
        }
        case 2: { /* xor */
            const eshkol_bignum_t* b = to_bignum(right);
            if (a && b) res = eshkol_bignum_bitwise_xor(arena, a, b);
            break;
        }
        case 3: { /* not */
            if (a) res = eshkol_bignum_bitwise_not(arena, a);
            break;
        }
        case 4: { /* arithmetic-shift */
            int64_t shift_count = 0;
            if (right && right->type == ESHKOL_VALUE_INT64) {
                shift_count = right->data.int_val;
            }
            if (a) res = eshkol_bignum_shift(arena, a, shift_count);
            break;
        }
        case 5: { /* popcount / bit-count (unary; `right` is ignored) */
            if (a) {
                res = eshkol_bignum_from_int64(arena, eshkol_bignum_popcount(a));
            }
            break;
        }
    }

    if (res) {
        /* Check if result fits in int64 for demotion */
        int64_t int_val;
        if (eshkol_bignum_fits_int64(res, &int_val)) {
            result->type = ESHKOL_VALUE_INT64;
            result->flags = 0;
            result->data.int_val = int_val;
        } else {
            result->type = ESHKOL_VALUE_HEAP_PTR;
            result->flags = 0;
            result->data.ptr_val = (uintptr_t)res;
        }
    } else {
        result->type = ESHKOL_VALUE_INT64;
        result->flags = 0;
        result->data.int_val = 0;
    }
}

} /* extern "C" */
