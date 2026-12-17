/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Deep structural equality runtime helpers.
 */

#include <eshkol/core/i128.h>
#include <eshkol/core/logic.h>
#include "arena_memory.h"
#include "../../inc/eshkol/core/bignum.h"
#include "../../inc/eshkol/core/rational.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// eqv? on two inexact reals: equal bit patterns. Distinguishes 0.0 from -0.0
// and lets a NaN equal itself, as the inline eqv? codegen does.
static inline bool same_double_bits(double a, double b) {
    uint64_t ba, bb;
    memcpy(&ba, &a, sizeof ba);
    memcpy(&bb, &b, sizeof bb);
    return ba == bb;
}

// ───────────────────────────────────────────────────────────────────────────
// equal? carries its own stack
//
// A value nests as deeply as the reader could read it, and a list is as long
// as memory allows, so the comparison walks with an explicit pending set
// rather than native recursion: a million-level quoted datum, and a
// million-element list, compare on a constant number of native frames.
//
// The pending set starts in a small inline buffer — the overwhelming majority
// of comparisons never leave it — and grows on the heap from there.  If it
// cannot grow, the comparison raises the ordinary catchable allocation
// condition rather than answering from an incomplete walk.
// ───────────────────────────────────────────────────────────────────────────

namespace {

struct EqualPair {
    eshkol_tagged_value_t a;
    eshkol_tagged_value_t b;
};

struct EqualWorklist {
    EqualPair  inline_slots[32];
    EqualPair* slots = inline_slots;
    size_t     n = 0;
    size_t     cap = 32;
    bool       heap = false;

    ~EqualWorklist() { if (heap) free(slots); }

    bool push(const eshkol_tagged_value_t& a, const eshkol_tagged_value_t& b) {
        if (n == cap) {
            const size_t next = cap * 2;
            EqualPair* grown = nullptr;
            if (heap) {
                grown = (EqualPair*)realloc(slots, next * sizeof(EqualPair));
            } else {
                grown = (EqualPair*)malloc(next * sizeof(EqualPair));
                if (grown) memcpy(grown, slots, n * sizeof(EqualPair));
            }
            if (!grown) {
                eshkol_raise_allocation_failure("structural comparison",
                                                next * sizeof(EqualPair));
                return false;
            }
            slots = grown;
            cap = next;
            heap = true;
        }
        slots[n].a = a;
        slots[n].b = b;
        n++;
        return true;
    }
};

// One step of the comparison: answers for this pair outright, or queues the
// sub-pairs that decide it and answers "nothing seen so far says unequal".
// A false return always means "not equal?".
bool deep_equal_step(const eshkol_tagged_value_t* val1,
                     const eshkol_tagged_value_t* val2,
                     EqualWorklist& pending) {
    if (!val1 || !val2) {
        return val1 == val2;  // Both null -> equal, one null -> not equal.
    }

    auto get_base_type = [](uint8_t t) -> uint8_t {
        if (t >= 8) return t;  // Legacy, consolidated, or multimedia types.
        return t & 0x0F;       // Immediate types: strip exactness flags.
    };
    uint8_t type1 = get_base_type(val1->type);
    uint8_t type2 = get_base_type(val2->type);

    auto is_cons = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_CONS_PTR) return true;
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_CONS;
        }
        return false;
    };

    auto is_empty_list = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_NULL) return true;
        if (type == ESHKOL_VALUE_CONS_PTR && val->data.ptr_val == 0) return true;
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val == 0) return true;
        return false;
    };

    auto is_string = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_STRING_PTR) return true;
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_STRING;
        }
        return false;
    };

    auto is_symbol = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_SYMBOL;
        }
        return false;
    };

    bool empty1 = is_empty_list(type1, val1);
    bool empty2 = is_empty_list(type2, val2);
    if (empty1 && empty2) return true;
    if (empty1 || empty2) return false;

    bool is_cons1 = is_cons(type1, val1);
    bool is_cons2 = is_cons(type2, val2);
    if (is_cons1 && is_cons2) {
        arena_tagged_cons_cell_t* cell1 = (arena_tagged_cons_cell_t*)val1->data.ptr_val;
        arena_tagged_cons_cell_t* cell2 = (arena_tagged_cons_cell_t*)val2->data.ptr_val;

        if (!cell1 || !cell2) return cell1 == cell2;

        const eshkol_tagged_value_t car1 = arena_tagged_cons_get_tagged_value(cell1, false);
        const eshkol_tagged_value_t car2 = arena_tagged_cons_get_tagged_value(cell2, false);
        const eshkol_tagged_value_t cdr1 = arena_tagged_cons_get_tagged_value(cell1, true);
        const eshkol_tagged_value_t cdr2 = arena_tagged_cons_get_tagged_value(cell2, true);
        // The cdr is queued first so the car is taken next: the walk reaches
        // a difference in the same order the recursive shape did, which is
        // what makes a long list's comparison stop as early as it used to.
        if (!pending.push(cdr1, cdr2)) return false;
        if (!pending.push(car1, car2)) return false;
        return true;
    }

    bool is_str1 = is_string(type1, val1);
    bool is_str2 = is_string(type2, val2);
    if (is_str1 && is_str2) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        if (!val1->data.ptr_val || !val2->data.ptr_val) return false;
        return strcmp((const char*)val1->data.ptr_val, (const char*)val2->data.ptr_val) == 0;
    }

    bool is_sym1 = is_symbol(type1, val1);
    bool is_sym2 = is_symbol(type2, val2);
    if (is_sym1 && is_sym2) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        if (!val1->data.ptr_val || !val2->data.ptr_val) return false;
        return strcmp((const char*)val1->data.ptr_val, (const char*)val2->data.ptr_val) == 0;
    }

    // R7RS 6.1: equal? compares numbers with eqv?, and eqv? is #f between an
    // exact and an inexact number. An int64 and a double are therefore never
    // equal? here, whatever their numeric values; `=` is numeric equality.
    // Mixed int64/double pairs fall through to the type check below.

    auto is_bignum = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_BIGNUM;
        }
        return false;
    };
    bool is_bn1 = is_bignum(type1, val1);
    bool is_bn2 = is_bignum(type2, val2);
    if (is_bn1 && is_bn2) {
        return eshkol_bignum_compare((const eshkol_bignum_t*)val1->data.ptr_val,
                                     (const eshkol_bignum_t*)val2->data.ptr_val) == 0;
    }
    if (is_bn1 && type2 == ESHKOL_VALUE_INT64) {
        return eshkol_bignum_compare_int64((const eshkol_bignum_t*)val1->data.ptr_val,
                                           val2->data.int_val) == 0;
    }
    if (type1 == ESHKOL_VALUE_INT64 && is_bn2) {
        return eshkol_bignum_compare_int64((const eshkol_bignum_t*)val2->data.ptr_val,
                                           val1->data.int_val) == 0;
    }

    auto is_vector = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_VECTOR;
        }
        return false;
    };
    auto is_tensor = [](uint8_t type, const eshkol_tagged_value_t* val) -> bool {
        if (type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val) {
            eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER((void*)val->data.ptr_val);
            return hdr->subtype == HEAP_SUBTYPE_TENSOR;
        }
        return false;
    };
    bool is_v1 = is_vector(type1, val1);
    bool is_v2 = is_vector(type2, val2);
    bool is_t1 = is_tensor(type1, val1);
    bool is_t2 = is_tensor(type2, val2);
    if (is_t1 && is_t2) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        eshkol_tensor_t* t1 = (eshkol_tensor_t*)val1->data.ptr_val;
        eshkol_tensor_t* t2 = (eshkol_tensor_t*)val2->data.ptr_val;
        if (!t1 || !t2) return t1 == t2;
        if (t1->num_dimensions != t2->num_dimensions) return false;
        if (t1->total_elements != t2->total_elements) return false;
        for (uint64_t i = 0; i < t1->num_dimensions; i++) {
            if (t1->dimensions[i] != t2->dimensions[i]) return false;
        }
        for (uint64_t i = 0; i < t1->total_elements; i++) {
            union { int64_t i; double d; } u1, u2;
            u1.i = t1->elements[i];
            u2.i = t2->elements[i];
            if (u1.d != u2.d) return false;
        }
        return true;
    }

    // R7RS sees both representations as vectors. A reader literal #(...)
    // lowers to a numeric tensor for Eshkol's tensor/AD surface, whereas
    // (vector ...) allocates tagged slots. equal? must compare their contents,
    // not leak that internal representation choice.
    if ((is_t1 && is_v2) || (is_v1 && is_t2)) {
        const eshkol_tensor_t* tensor = reinterpret_cast<const eshkol_tensor_t*>(
            is_t1 ? val1->data.ptr_val : val2->data.ptr_val);
        const eshkol_tagged_value_t* vector_value = is_v1 ? val1 : val2;
        if (!tensor || tensor->num_dimensions != 1) return false;
        const auto* vector_base = reinterpret_cast<const uint8_t*>(
            vector_value->data.ptr_val);
        const int64_t vector_len = *reinterpret_cast<const int64_t*>(vector_base);
        if (vector_len < 0 || static_cast<uint64_t>(vector_len) != tensor->total_elements)
            return false;
        const eshkol_tagged_value_t* vector_data =
            reinterpret_cast<const eshkol_tagged_value_t*>(
                vector_base + sizeof(int64_t));
        if (eshkol_tensor_dtype_is_tagged(tensor->dtype)) {
            const eshkol_tagged_value_t* tensor_data =
                reinterpret_cast<const eshkol_tagged_value_t*>(tensor->elements);
            for (int64_t i = 0; i < vector_len; ++i) {
                if (!pending.push(tensor_data[i], vector_data[i])) return false;
            }
            return true;
        }
        // A double-dtype tensor stores bare doubles: the literal's exactness
        // is not part of that representation, so its elements are compared
        // with the vector's numeric elements by value (the same rule the VM
        // applies across this boundary).
        const double* tensor_data = reinterpret_cast<const double*>(tensor->elements);
        for (int64_t i = 0; i < vector_len; ++i) {
            const eshkol_tagged_value_t& item = vector_data[i];
            const uint8_t item_type = get_base_type(item.type);
            double numeric;
            if (item_type == ESHKOL_VALUE_INT64) numeric = (double)item.data.int_val;
            else if (item_type == ESHKOL_VALUE_DOUBLE) numeric = item.data.double_val;
            else return false;
            if (numeric != tensor_data[i]) return false;
        }
        return true;
    }

    if (is_v1 && is_v2) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        int64_t len1 = *(int64_t*)(uintptr_t)val1->data.ptr_val;
        int64_t len2 = *(int64_t*)(uintptr_t)val2->data.ptr_val;
        if (len1 != len2) return false;
        eshkol_tagged_value_t* elems1 =
            (eshkol_tagged_value_t*)((uint8_t*)(uintptr_t)val1->data.ptr_val + 8);
        eshkol_tagged_value_t* elems2 =
            (eshkol_tagged_value_t*)((uint8_t*)(uintptr_t)val2->data.ptr_val + 8);
        for (int64_t i = 0; i < len1; i++) {
            if (!pending.push(elems1[i], elems2[i])) return false;
        }
        return true;
    }

    auto has_subtype = [](const eshkol_tagged_value_t* val, uint8_t subtype) {
        return val->type == ESHKOL_VALUE_HEAP_PTR && val->data.ptr_val &&
               ESHKOL_GET_SUBTYPE((void*)val->data.ptr_val) == subtype;
    };
    // A fact is a compound value, and both engines print it as its
    // `(predicate arg ...)` datum, so equal? answers on that structure --
    // predicate and arguments, the arguments recursively -- rather than on the
    // object's identity. eqv? and eq? keep comparing facts by identity.
    if (has_subtype(val1, HEAP_SUBTYPE_FACT) && has_subtype(val2, HEAP_SUBTYPE_FACT)) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        const eshkol_fact_t* f1 = (const eshkol_fact_t*)(uintptr_t)val1->data.ptr_val;
        const eshkol_fact_t* f2 = (const eshkol_fact_t*)(uintptr_t)val2->data.ptr_val;
        if (f1->arity != f2->arity) return false;
        // Predicates are interned symbols, so their pointers are their names;
        // compare the names anyway, for a fact built in another arena.
        if (f1->predicate != f2->predicate) {
            const char* n1 = (const char*)(uintptr_t)f1->predicate;
            const char* n2 = (const char*)(uintptr_t)f2->predicate;
            if (!n1 || !n2 || strcmp(n1, n2) != 0) return false;
        }
        const eshkol_tagged_value_t* a1 = FACT_ARGS((const uint8_t*)f1);
        const eshkol_tagged_value_t* a2 = FACT_ARGS((const uint8_t*)f2);
        for (uint32_t i = 0; i < f1->arity; i++) {
            if (!pending.push(a1[i], a2[i])) return false;
        }
        return true;
    }
    if (has_subtype(val1, HEAP_SUBTYPE_I128) && has_subtype(val2, HEAP_SUBTYPE_I128)) {
        return memcmp((const void*)val1->data.ptr_val, (const void*)val2->data.ptr_val,
                      sizeof(eshkol_i128_abi)) == 0;
    }
    bool is_rat1 = has_subtype(val1, HEAP_SUBTYPE_RATIONAL);
    bool is_rat2 = has_subtype(val2, HEAP_SUBTYPE_RATIONAL);
    if (is_rat1 && is_rat2) {
        // Canonical value equality across both the int64 and bignum
        // representations (ESH-0105/ESH-0114).
        return eshkol_rational_equal((void*)val1->data.ptr_val,
                                     (void*)val2->data.ptr_val) != 0;
    }

    // Complex numbers (ESH-0114): compare real and imaginary components by
    // value. Complex tagged values are inexact (double components).
    if (type1 == ESHKOL_VALUE_COMPLEX && type2 == ESHKOL_VALUE_COMPLEX) {
        if (val1->data.ptr_val == val2->data.ptr_val) return true;
        const eshkol_complex_number_t* c1 =
            (const eshkol_complex_number_t*)val1->data.ptr_val;
        const eshkol_complex_number_t* c2 =
            (const eshkol_complex_number_t*)val2->data.ptr_val;
        if (!c1 || !c2) return c1 == c2;
        // eqv? on each inexact component: same representation, so -0.0 and
        // 0.0 stay distinct and a NaN component equals itself.
        return same_double_bits(c1->real, c2->real) &&
               same_double_bits(c1->imag, c2->imag);
    }

    if (type1 != type2) return false;

    switch (type1) {
        case ESHKOL_VALUE_INT64:
        case ESHKOL_VALUE_BOOL:
            return val1->data.int_val == val2->data.int_val;

        case ESHKOL_VALUE_DOUBLE:
            // eqv? on inexact reals compares representations (R7RS 6.1), the
            // same bit comparison the inline eqv? emits.
            return same_double_bits(val1->data.double_val, val2->data.double_val);

        case ESHKOL_VALUE_STRING_PTR:
            if (val1->data.ptr_val == val2->data.ptr_val) return true;
            if (!val1->data.ptr_val || !val2->data.ptr_val) return false;
            return strcmp((const char*)val1->data.ptr_val, (const char*)val2->data.ptr_val) == 0;

        case ESHKOL_VALUE_CLOSURE_PTR:
        case ESHKOL_VALUE_LAMBDA_SEXPR:
            return val1->data.ptr_val == val2->data.ptr_val;

        default:
            return val1->data.int_val == val2->data.int_val;
    }
}

} // namespace

// Runtime helper for deep structural equality of tagged values.
// Takes pointers to avoid struct-by-value ABI issues.
bool eshkol_deep_equal(const eshkol_tagged_value_t* val1,
                       const eshkol_tagged_value_t* val2) {
    EqualWorklist pending;
    if (!deep_equal_step(val1, val2, pending)) return false;
    while (pending.n > 0) {
        const EqualPair pair = pending.slots[--pending.n];
        if (!deep_equal_step(&pair.a, &pair.b, pending)) return false;
    }
    return true;
}
