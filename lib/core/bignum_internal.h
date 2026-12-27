/*
 * Private internal helpers shared across the bignum implementation TUs
 * (lib/core/bignum.cpp, lib/core/bignum_io.cpp, lib/core/bignum_bitwise.cpp).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_CORE_BIGNUM_INTERNAL_H
#define ESHKOL_CORE_BIGNUM_INTERNAL_H

#include "eshkol/core/bignum.h"
#include "eshkol/eshkol.h"
#include "arena_memory.h"
#include <cstring>

extern "C" {
    void* arena_allocate(arena_t* arena, size_t size);
    void* arena_allocate_with_header(arena_t* arena, size_t data_size,
                                      uint8_t subtype, uint8_t flags);
    char* arena_allocate_string_with_header(arena_t* arena, size_t length);
}

/* Hard upper bound on bignum limb count (64M bits, 8 MiB of limbs).
 * Well under ESHKOL_OBJECT_MAX_PAYLOAD_BYTES and prevents uint32_t overflow. */
static constexpr uint32_t kMaxBignumLimbs = 1048576u;

/* Allocate a bignum with n limbs on the arena */
static inline eshkol_bignum_t* bignum_alloc(arena_t* arena, uint32_t num_limbs) {
    if (num_limbs > kMaxBignumLimbs) return nullptr;
    size_t data_size = sizeof(eshkol_bignum_t) + (size_t)num_limbs * sizeof(uint64_t);
    void* ptr = arena_allocate_with_header(arena, data_size, HEAP_SUBTYPE_BIGNUM, 0);
    if (!ptr) return nullptr;
    eshkol_bignum_t* bn = (eshkol_bignum_t*)ptr;
    bn->sign = 0;
    bn->num_limbs = num_limbs;
    memset(BIGNUM_LIMBS(bn), 0, num_limbs * sizeof(uint64_t));
    return bn;
}

/* Normalize: remove trailing zero limbs (but keep at least 1) */
static inline void bignum_normalize(eshkol_bignum_t* bn) {
    uint64_t* limbs = BIGNUM_LIMBS(bn);
    while (bn->num_limbs > 1 && limbs[bn->num_limbs - 1] == 0) {
        bn->num_limbs--;
    }
    /* Zero is always non-negative */
    if (bn->num_limbs == 1 && limbs[0] == 0) {
        bn->sign = 0;
    }
}

#endif /* ESHKOL_CORE_BIGNUM_INTERNAL_H */
