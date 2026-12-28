/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#ifndef ESHKOL_ESHKOL_H
#define ESHKOL_ESHKOL_H

#include "eshkol/version.h"

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "eshkol/frontend/node_identity.h"

#include "eshkol/exhaustive_dispatch.h"

// ═══════════════════════════════════════════════════════════════════════════
// CROSS-PLATFORM STATIC ASSERTION MACRO
// _Static_assert is C11, static_assert is C++11. GCC in C++ mode doesn't
// recognize _Static_assert. This macro provides a unified interface.
// ═══════════════════════════════════════════════════════════════════════════
/**
 * @brief Compile-time assertion, portable across C11 and C++11 compilation.
 *
 * Expands to `static_assert` in C++ and `_Static_assert` in C, since GCC in
 * C++ mode does not recognize `_Static_assert`. @p cond must be a constant
 * expression; @p msg is the diagnostic emitted if it evaluates to false.
 */
#ifdef __cplusplus
#define ESHKOL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
/** @brief C spelling of ESHKOL_STATIC_ASSERT: expands to C11 `_Static_assert(cond, msg)`. */
#define ESHKOL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#ifdef __cplusplus

#include <fstream>
#include <new>

extern "C" {
#endif

/**
 * @brief Opaque handle to an arena allocator.
 *
 * The struct is defined in lib/core/arena_memory.h; this header only passes
 * pointers to it. Runtime objects allocated from an arena live until the
 * arena (or the region scope that owns it) is reset or destroyed.
 */
typedef struct arena arena_t;

/**
 * @brief AST/parser-level value type tag used by eshkol_ast_t.
 *
 * Distinguishes the primitive and compound value kinds the frontend AST can
 * hold (as opposed to eshkol_value_type_t, which tags runtime tagged
 * values). ESHKOL_BIGNUM_LITERAL and ESHKOL_SYMBOL literals are stored as
 * strings until lowered by codegen.
 */
typedef enum {
    ESHKOL_INVALID,
    ESHKOL_UNTYPED,
    ESHKOL_UINT8,
    ESHKOL_UINT16,
    ESHKOL_UINT32,
    ESHKOL_UINT64,
    ESHKOL_INT8,
    ESHKOL_INT16,
    ESHKOL_INT32,
    ESHKOL_INT64,
    ESHKOL_DOUBLE,
    ESHKOL_STRING,
    ESHKOL_FUNC,
    ESHKOL_VAR,
    ESHKOL_OP,
    ESHKOL_CONS,
    ESHKOL_NULL,
    ESHKOL_TENSOR,
    ESHKOL_CHAR,
    ESHKOL_BOOL,
    ESHKOL_BIGNUM_LITERAL,  // Integer literal too large for int64 (stored as string)
    ESHKOL_SYMBOL           // Symbol literal (stored as string)
} eshkol_type_t;

// ═══════════════════════════════════════════════════════════════════════════
// VALUE TYPE TAGS - 8-bit type field with subtype headers for pointers
// ═══════════════════════════════════════════════════════════════════════════
/**
 * @brief Runtime tag stored in eshkol_tagged_value_t::type.
 *
 * Identifies the kind of value carried by a tagged value. Values 0-10 are
 * immediates or consolidated pointer kinds that resolve to a concrete
 * representation via the object header's subtype (see heap_subtype_t /
 * callable_subtype_t); values 16-19 are multimedia resource kinds; values
 * 32+ are deprecated single-purpose pointer tags kept only so the display
 * system can render data produced before the M1 pointer-consolidation
 * migration. New code must not use the deprecated values.
 */
typedef enum {
    // ═══════════════════════════════════════════════════════════════════════
    // IMMEDIATE VALUES (0-7) - data stored directly in tagged value
    // No heap allocation, no header needed
    // ═══════════════════════════════════════════════════════════════════════
    ESHKOL_VALUE_NULL        = 0,   // Empty/null value
    ESHKOL_VALUE_INT64       = 1,   // 64-bit signed integer
    ESHKOL_VALUE_DOUBLE      = 2,   // Double-precision float
    ESHKOL_VALUE_BOOL        = 3,   // Boolean (#t/#f)
    ESHKOL_VALUE_CHAR        = 4,   // Unicode character
    ESHKOL_VALUE_SYMBOL      = 5,   // Interned symbol
    ESHKOL_VALUE_DUAL_NUMBER = 6,   // Forward-mode AD dual number
    ESHKOL_VALUE_COMPLEX     = 7,   // Complex number (real + imaginary)

    // ═══════════════════════════════════════════════════════════════════════
    // CONSOLIDATED POINTER TYPES (8-9) - subtype in object header
    // All heap-allocated objects have eshkol_object_header_t prefix
    // ═══════════════════════════════════════════════════════════════════════
    ESHKOL_VALUE_HEAP_PTR    = 8,   // Heap data: cons, string, vector, tensor, hash, exception
    ESHKOL_VALUE_CALLABLE    = 9,   // Callables: closure, lambda-sexpr, ad-node

    // Neuro-symbolic consciousness engine types
    ESHKOL_VALUE_LOGIC_VAR   = 10,  // Logic variable ?x (data = var_id : int64)
    // The unspecified value (ADR-0024): what every form R7RS leaves
    // unspecified evaluates to -- display, newline, set!, vector-set!, when and
    // unless with a false test, for-each, ... It is an immediate with no
    // payload, distinct from the empty list (ESHKOL_VALUE_NULL) so `null?` is
    // #f and `eq?` against '() is #f, prints as nothing, and is the native
    // counterpart of the bytecode VM's VAL_VOID.
    ESHKOL_VALUE_UNSPECIFIED = 11,

    // ═══════════════════════════════════════════════════════════════════════
    // MULTIMEDIA TYPES (16-19) - linear resources with lifecycle management
    // ═══════════════════════════════════════════════════════════════════════
    ESHKOL_VALUE_HANDLE      = 16,  // Managed resource handles
    ESHKOL_VALUE_BUFFER      = 17,  // Typed data buffers
    ESHKOL_VALUE_STREAM      = 18,  // Lazy data streams
    ESHKOL_VALUE_EVENT       = 19,  // Input/system events

    // ═══════════════════════════════════════════════════════════════════════
    // LEGACY TYPES (DEPRECATED) - For display system backward compatibility only
    // M1 Migration is COMPLETE. New code MUST use consolidated types:
    //   - HEAP_PTR (8) + subtype for: cons, string, vector, tensor, hash, exception
    //   - CALLABLE (9) + subtype for: closure, lambda-sexpr, ad-node
    // These constants are retained only for the display system to render old data.
    // DO NOT use these in new code - they will be removed in a future version.
    // ═══════════════════════════════════════════════════════════════════════
    ESHKOL_VALUE_CONS_PTR    = 32,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_CONS
    ESHKOL_VALUE_STRING_PTR  = 33,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_STRING
    ESHKOL_VALUE_VECTOR_PTR  = 34,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_VECTOR
    ESHKOL_VALUE_TENSOR_PTR  = 35,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_TENSOR
    ESHKOL_VALUE_HASH_PTR    = 36,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_HASH
    ESHKOL_VALUE_EXCEPTION   = 37,  // DEPRECATED: use HEAP_PTR + HEAP_SUBTYPE_EXCEPTION
    ESHKOL_VALUE_CLOSURE_PTR = 38,  // DEPRECATED: use CALLABLE + CALLABLE_SUBTYPE_CLOSURE
    ESHKOL_VALUE_LAMBDA_SEXPR = 39, // DEPRECATED: use CALLABLE + CALLABLE_SUBTYPE_LAMBDA_SEXPR
    ESHKOL_VALUE_AD_NODE_PTR = 40,  // DEPRECATED: use CALLABLE + CALLABLE_SUBTYPE_AD_NODE
} eshkol_value_type_t;

// Type flags for Scheme exactness tracking
/**
 * @brief Exactness bit 0x10: the number is R7RS-exact.
 *
 * eshkol_make_int64() stores it in eshkol_tagged_value_t::flags. Some code
 * paths fold it into the `type` byte instead (see ESHKOL_VALUE_EXACT_INT64),
 * so comparisons of a `type` byte mask it off first (ESHKOL_GET_BASE_TYPE).
 */
#define ESHKOL_VALUE_EXACT_FLAG   0x10
/**
 * @brief Exactness bit 0x20: the number is R7RS-inexact.
 *
 * Set in eshkol_tagged_value_t::flags by eshkol_make_double() and
 * eshkol_make_complex(); like ESHKOL_VALUE_EXACT_FLAG it may also appear
 * folded into a `type` byte (ESHKOL_VALUE_INEXACT_DOUBLE).
 */
#define ESHKOL_VALUE_INEXACT_FLAG 0x20

// Port type flags (OR'd into type byte with ESHKOL_VALUE_HEAP_PTR)
/**
 * @brief Port bit 0x10: the value is an input port.
 *
 * Port bits are OR'd into the `type` byte together with
 * ESHKOL_VALUE_HEAP_PTR, so an input port's type byte is `8 | 0x10`. The bit
 * shares its numeric value with ESHKOL_VALUE_EXACT_FLAG; the two never meet
 * because exactness applies to numbers and port bits to HEAP_PTR values.
 */
#define ESHKOL_PORT_INPUT_FLAG    0x10   // Input port
/** @brief Port bit 0x40: the value is an output port (type byte `ESHKOL_VALUE_HEAP_PTR | 0x40`). */
#define ESHKOL_PORT_OUTPUT_FLAG   0x40   // Output port
/**
 * @brief Port bit 0x04: the port is binary; a port without it is textual.
 *
 * Combined with a direction bit, e.g. a binary input port carries
 * `ESHKOL_VALUE_HEAP_PTR | ESHKOL_PORT_INPUT_FLAG | ESHKOL_PORT_BINARY_FLAG`.
 * `binary-port?` and `textual-port?` test this bit after the direction mask.
 */
#define ESHKOL_PORT_BINARY_FLAG   0x04   // Binary port (vs textual)
/**
 * @brief Direction mask 0x50 (input | output): non-zero `type & mask` on a
 *        HEAP_PTR-based type byte means the value is a port.
 */
#define ESHKOL_PORT_ANY_FLAG      0x50   // Mask: input (0x10) | output (0x40)

// Combined type constants for common cases
/** @brief Combined type byte for an exact integer: ESHKOL_VALUE_INT64 with the exact bit folded in (0x11). */
#define ESHKOL_VALUE_EXACT_INT64     (ESHKOL_VALUE_INT64 | ESHKOL_VALUE_EXACT_FLAG)
/** @brief Combined type byte for an inexact real: ESHKOL_VALUE_DOUBLE with the inexact bit folded in (0x22). */
#define ESHKOL_VALUE_INEXACT_DOUBLE  (ESHKOL_VALUE_DOUBLE | ESHKOL_VALUE_INEXACT_FLAG)

/**
 * @brief Raw payload union backing eshkol_tagged_value_t and cons cell slots.
 *
 * Exactly one member is active at a time, selected by the owning tagged
 * value's `type` field. All members occupy the same 8 bytes; `raw_val`
 * exists purely to allow bit-level manipulation/zero-initialization without
 * caring which typed member is logically active.
 */
typedef union eshkol_tagged_data {
    int64_t int_val;     // Integer value
    double double_val;   // Double-precision floating point value
    uint64_t ptr_val;    // Pointer value (for cons cell pointers)
    uint64_t raw_val;    // Raw 64-bit value for manipulation
} eshkol_tagged_data_t;

/**
 * @brief Universal runtime representation of an Eshkol value.
 *
 * Every Scheme value flowing through the compiled runtime and the embedding
 * API is carried in this 16-byte struct: `type` selects the active member of
 * `data` (see eshkol_value_type_t), `flags` records exactness and other
 * per-value bits (ESHKOL_VALUE_EXACT_FLAG / ESHKOL_VALUE_INEXACT_FLAG /
 * port flags), and `reserved` is unused padding kept available for future
 * tag bits. For heap-allocated kinds (HEAP_PTR, CALLABLE, ...) `data.ptr_val`
 * points past an eshkol_object_header_t that carries the concrete subtype.
 */
typedef struct eshkol_tagged_value {
    uint8_t type;        // Value type (eshkol_value_type_t)
    uint8_t flags;       // Exactness and other flags
    uint16_t reserved;   // Reserved for future use
    union {
        int64_t int_val;
        double double_val;
        uint64_t ptr_val;
        uint64_t raw_val;   // For raw manipulation and zero-initialization
    } data;
} eshkol_tagged_value_t;

/** @brief Compile-time check: a tagged value occupies at most 16 bytes. */
ESHKOL_STATIC_ASSERT(sizeof(eshkol_tagged_value_t) <= 16,
                     "Tagged value must fit in 16 bytes for efficiency");

/**
 * @brief Dual number for forward-mode automatic differentiation.
 *
 * Carries the value 4-jet and the reverse-seed derivative 4-jet used by
 * nested and mixed-mode forward AD. The first two fields preserve the simple
 * dual-number accessors; the remaining fields are the hyper-dual and
 * reverse-seed slots used by the native code generator. Every allocation
 * carrying ESHKOL_VALUE_DUAL_NUMBER uses this complete layout, because that
 * tag has no separate width discriminator.
 */
typedef struct eshkol_dual_number {
    double value;       // f(x) - the function value
    double derivative;  // f'(x) - the derivative value
    double e2;           // second independent forward perturbation
    double e12;          // mixed e1*e2 coefficient
    double ep;           // derivative of the primal with respect to the reverse seed
    double ep1;          // derivative of e1 with respect to the reverse seed
    double ep2;          // derivative of e2 with respect to the reverse seed
    double ep12;         // derivative of e12 with respect to the reverse seed
} eshkol_dual_number_t;

/** @brief Compile-time check: eshkol_dual_number_t is exactly eight doubles (64 bytes). */
ESHKOL_STATIC_ASSERT(sizeof(eshkol_dual_number_t) == 8 * sizeof(double),
                     "Mixed-mode dual jet must contain eight doubles");

/**
 * @brief Byte size of the heap payload behind an ESHKOL_VALUE_DUAL_NUMBER
 *        pointer: eight doubles, equal to sizeof(eshkol_dual_number_t).
 *
 * The native LLVM forward carrier is the eight-double jet payload, and its
 * tagged pointer keeps the DUAL_NUMBER tag.
 * Region evacuation copies this many bytes when a dual number escapes a
 * region, because the tagged pointer carries no width of its own.
 */
#define ESHKOL_DUAL_HEAP_PAYLOAD_SIZE (8u * sizeof(double))

// ───────────────────────────────────────────────────────────────────────────
// TAYLOR TOWER  (arbitrary-order forward-mode AD — ESH-0186, docs/design/AD_TAYLOR_TOWER.md)
// ───────────────────────────────────────────────────────────────────────────
// A univariate truncated-Taylor series carried as its coefficient array:
//     f(x0 + t) = sum_{k=0..K} c[k] * t^k        =>   f^(n)(x0) = n! * c[n].
// Stored behind a tagged HEAP_PTR with subtype HEAP_SUBTYPE_TAYLOR. Mirrors
// HEAP_SUBTYPE_TENSOR's homogeneous-double storage: the header is followed by
// (order_k + 1) doubles. `flags` holds the coefficient-type field and
// `epoch` the 64-bit perturbation tag of the pass that owns the series, so
// nested differentiation levels never mix (§5a, ADR-0057). Differentiating
// the variable seeds {x0, 1, 0, ...}.
/**
 * @brief Arbitrary-order forward-mode AD Taylor series (Taylor tower).
 *
 * A flexible-array struct storing the truncated Taylor coefficients
 * c[0..order_k] of f(x0 + t) around a base point. Allocated behind a
 * tagged HEAP_PTR with subtype HEAP_SUBTYPE_TAYLOR; f^(n)(x0) = n! * c[n].
 * See docs/design/AD_TAYLOR_TOWER.md and the ESH_TAYLOR_* flag accessors
 * below for the packed `flags` bitfield layout.
 */
typedef struct esh_taylor {
    uint32_t order_k;   // highest coefficient index K (series has K+1 entries)
    uint32_t flags;     // packed: COEFF_MASK[0..7] | RESERVED0[8..15] | zero[16..31]
    uint64_t epoch;     // perturbation tag of the owning pass (never 0, never reused; ADR-0057)
    uint32_t reserved[2];   // zero; keeps `exact_c`/`c` 8-byte aligned and the layout at 32 bytes
    eshkol_tagged_value_t* exact_c; // optional exact value-coefficient sidecar
    double   c[];       // coefficient storage c[0..order_k] (COEFF_F64)
} esh_taylor_t;

// esh_taylor_t.flags bitfield accessors (§4 of the design).
/** @brief Mask of the coefficient-representation field, bits 0..7 of esh_taylor_t::flags. */
#define ESH_TAYLOR_COEFF_MASK    0x000000FFu  // coefficient type: 0=F64, 1=RATIONAL, 2=CARRIER (level, ADR-0027)
/** @brief Coefficient representation 0: the series is stored as raw doubles in esh_taylor_t::c. */
#define ESH_TAYLOR_COEFF_F64     0u
// P6 (ESH-0191): exact-coefficient towers. When COEFF_RATIONAL is set, the
// `c[]` storage declared as `double c[]` above is REINTERPRETED as
// `eshkol_tagged_value_t c[order_k+1]` (each entry an exact int64/bignum/
// rational tagged value, produced by Eshkol's existing exact numeric tower)
// instead of raw doubles. This is safe because `c`'s offset (right after
// order_k/flags/epoch/reserved/exact_c,
// 32 bytes in) is 8-byte aligned, matching
// alignof(eshkol_tagged_value_t); accessors in lib/core/runtime_taylor.c
// never raw-index across coefficient types (design section 4/12).
/**
 * @brief Coefficient representation 1: exact coefficients.
 *
 * Each coefficient is an eshkol_tagged_value_t holding an exact int64, bignum
 * or rational. A tower allocated by eshkol_taylor_alloc_exact() overlays the
 * tagged values on the `c[]` storage and points esh_taylor_t::exact_c at it.
 */
#define ESH_TAYLOR_COEFF_RATIONAL 1u
/**
 * @brief Coefficient representation 2: a LEVEL carrier (ADR-0027).
 *
 * `c[]` holds order_k+1 eshkol_tagged_value_t, each ANY number: an exact or
 * inexact scalar, an 8-jet, or a Taylor carrier of a strictly enclosing level
 * (a smaller epoch). esh_taylor_t::exact_c points at the same storage. A level
 * carrier has no companion lanes. See
 * docs/design/adr/0027-recursive-taylor-level-carrier.md.
 */
#define ESH_TAYLOR_COEFF_CARRIER 2u
// P5 (ESH-0190) reverse-over-Taylor: a tower may carry a parallel first-order
// "seed tangent" series alongside its value series. When ESH_TAYLOR_TANGENT_FLAG
// is set the coefficient storage holds 2*(K+1) doubles: c[0..K] values followed
// by c[K+1..2K+1] = d(value_k)/d(reverse-seed). This is the tower analogue of
// the 8-jet's ep-derivative half (docs/design/AD_TAYLOR_TOWER.md §8). Lives in
// the RESERVED0 byte (bit 8); orthogonal to COEFF_MASK and EPOCH_TAG.
/**
 * @brief Bit 8: the tower carries a first-order tangent series.
 *
 * Storage then holds 2*(K+1) doubles: values c[0..K] followed by the tangent
 * coefficients c[K+1..2K+1].
 */
#define ESH_TAYLOR_TANGENT_FLAG  0x00000100u
/**
 * @brief Bit 9: sign hint, the exactly computed primal c[0] is negative.
 *
 * Recorded by exact +, -, * and / on tangent-carrying towers; read by `abs`
 * to choose the branch when the double primal is 0.0.
 */
#define ESH_TAYLOR_PRIMAL_NEGATIVE_FLAG 0x00000200u
/** @brief Bit 10: sign hint, the exactly computed primal c[0] is positive (see ESH_TAYLOR_PRIMAL_NEGATIVE_FLAG). */
#define ESH_TAYLOR_PRIMAL_POSITIVE_FLAG 0x00000400u
/**
 * @brief Bit 11: the value and tangent series also have exact copies.
 *
 * esh_taylor_t::exact_c then points at a sidecar placed after the double
 * lanes: K+1 exact value coefficients followed by K+1 exact tangent
 * coefficients.
 */
#define ESH_TAYLOR_TANGENT_EXACT_FLAG 0x00000800u
/** @brief True when flags word @p fl has ESH_TAYLOR_TANGENT_FLAG set. */
#define ESH_TAYLOR_HAS_TANGENT(fl) (((fl) & ESH_TAYLOR_TANGENT_FLAG) != 0u)
/** @brief True when flags word @p fl has ESH_TAYLOR_TANGENT_EXACT_FLAG set. */
#define ESH_TAYLOR_TANGENT_IS_EXACT(fl) (((fl) & ESH_TAYLOR_TANGENT_EXACT_FLAG) != 0u)
// The first-order companion series (ESH_TAYLOR_TANGENT_FLAG) carries exactly
// one thing: the reverse-seed tangent of reverse-over-Taylor (design section 8).
// Nesting between forward passes is carried by level carriers
// (ESH_TAYLOR_COEFF_CARRIER, ADR-0027), never by a companion lane.
/**
 * @brief Build a flags word from a coefficient representation.
 *
 * @p coeff is masked to 8 bits; every other bit (tangent, sign-hint and
 * exactness bits) is clear and is OR'd in separately. The perturbation tag is
 * not part of the flags word: it is esh_taylor_t::epoch, a 64-bit counter
 * value that is never reused within a process (ADR-0057), so the order of two
 * tags is always the order in which their passes opened.
 */
#define ESH_TAYLOR_MK_FLAGS(coeff) ((uint32_t)(coeff) & ESH_TAYLOR_COEFF_MASK)

/**
 * @brief Order two values by their primal (c[0]) coefficient.
 *
 * A Taylor operand contributes its c[0]; any other operand is compared as it
 * is. When either primal is exact and the other is exact or a finite double,
 * the comparison is carried out in the exact numeric tower (the double is
 * converted to the rational it represents); otherwise both are compared as
 * doubles with IEEE semantics.
 *
 * @param arena Arena for exact temporaries.
 * @param left  Left operand.
 * @param right Right operand.
 * @param op    0 = lt, 1 = gt, 2 = eq, 3 = le, 4 = ge; any other code yields 0
 *              on the double path.
 * @return 1 when the relation holds, 0 otherwise.
 */
int32_t eshkol_taylor_order_tagged(
    void* arena, const eshkol_tagged_value_t* left,
    const eshkol_tagged_value_t* right, int op);

// ADR-0027 / ADR-0057: nested-pass routes. eshkol_ad_nested_seed() returns
// ESH_AD_NEST_NONE (0) for an un-nested pass; for a pass that runs as a level
// it returns the level's route, `(epoch << 1) | inexact`, where `epoch` is the
// level's 64-bit perturbation tag (never 0) and bit 0 records whether the seed
// unit is inexact. Codegen threads that i64 to the matching
// eshkol_ad_nested_extract(). See docs/design/adr/0027-recursive-taylor-level-carrier.md
// and docs/design/adr/0057-nested-differentiation-in-every-mode.md.
/** @brief Route 0: the pass is not nested; the caller seeds it as usual. */
#define ESH_AD_NEST_NONE         0
/** @brief The perturbation tag carried by a nonzero level route. */
#define ESH_AD_NEST_ROUTE_EPOCH(route)   ((uint64_t)(route) >> 1)
/** @brief Whether a nonzero level route was seeded with an inexact unit. */
#define ESH_AD_NEST_ROUTE_INEXACT(route) (((uint64_t)(route) & 1u) != 0u)
/** @brief Build the route of a level with tag @p epoch. */
#define ESH_AD_NEST_ROUTE(epoch, inexact) \
    ((int64_t)(((uint64_t)(epoch) << 1) | ((inexact) ? 1u : 0u)))

/**
 * @brief Complex number for signal processing, FFT, and complex analysis.
 *
 * Stores the real and imaginary components as IEEE 754 double-precision
 * floats. Complex-valued tagged values (ESHKOL_VALUE_COMPLEX) store a
 * pointer to a heap-allocated instance of this struct.
 */
typedef struct eshkol_complex_number {
    double real;        // Real component (ℜ)
    double imag;        // Imaginary component (𝕴)
} eshkol_complex_number_t;

/** @brief Compile-time check: eshkol_complex_number_t is exactly 16 bytes. */
ESHKOL_STATIC_ASSERT(sizeof(eshkol_complex_number_t) == 16,
                     "Complex number must be 16 bytes for cache efficiency");

/**
 * @brief Set in the FLAGS byte of an ESHKOL_VALUE_COMPLEX tagged value whose
 *        payload is an eshkol_complex_carrier_t rather than the plain pair.
 *
 * It lives in the flags byte, not the type byte, so it cannot be mistaken for
 * an exactness or port flag, and it is meaningful only with the COMPLEX type.
 */
#define ESHKOL_COMPLEX_CARRIER_FLAG 0x80

/**
 * @brief A complex number whose components carry a derivative (ADR-0025).
 *
 * A complex value under real-parameter differentiation is a pair of REAL
 * numbers, and each of those is an ordinary numeric-tower value: a double, a
 * forward-mode jet, a reverse-tape node, a Taylor tower. `real` and `imag` hold
 * them as tagged values, and every complex operation on such a value is its
 * component formula evaluated by the generic real arithmetic, so no operation
 * needs a rule per carrier.
 *
 * `primal` comes FIRST and is always the plain complex value. Any reader that
 * does not know about carriers (display, equality, the FFT, number->string)
 * therefore reads a correct complex number from the same pointer; it sees the
 * value and not the derivative, which is what a non-differentiable consumer
 * should see.
 */
typedef struct eshkol_complex_carrier {
    eshkol_complex_number_t primal;  // the value; layout-compatible prefix
    eshkol_tagged_value_t   real;    // real component as a numeric-tower value
    eshkol_tagged_value_t   imag;    // imaginary component as a numeric-tower value
} eshkol_complex_carrier_t;

/** @brief Compile-time check: the carrier payload is the plain pair plus two tagged values. */
ESHKOL_STATIC_ASSERT(sizeof(eshkol_complex_carrier_t) == 48,
                     "Complex carrier must be the 16-byte primal plus two 16-byte tagged values");

/**
 * @brief X-macro table of the headerless, fixed-size AD payloads.
 *
 * Shared by every producer and every region escape copier of
 * pointer-carrying AD and user-number values. Header-prefixed AD nodes and
 * Taylor towers keep their own object-header size and are not in the table.
 * The runtime tag cannot tell a two-field dual from the complete mixed-mode
 * jet, so every DUAL_NUMBER producer uses the DUAL_JET layout.
 * Each row is `X(name, C type)`: DUAL_JET is the eshkol_dual_number_t behind
 * every ESHKOL_VALUE_DUAL_NUMBER pointer, USER_NUMBER the
 * eshkol_complex_number_t behind ESHKOL_VALUE_COMPLEX. It generates
 * eshkol_ad_payload_subtype_t and eshkol_ad_payload_size() and is undefined
 * again right after them.
 */
#define ESHKOL_AD_PAYLOAD_LAYOUTS(X) \
    X(DUAL_JET,    eshkol_dual_number_t) \
    X(USER_NUMBER, eshkol_complex_number_t) \
    X(COMPLEX_CARRIER, eshkol_complex_carrier_t)

/**
 * @brief Identifies one row of the headerless AD payload table.
 *
 * Enumerators are ESHKOL_AD_PAYLOAD_DUAL_JET and
 * ESHKOL_AD_PAYLOAD_USER_NUMBER, followed by ESHKOL_AD_PAYLOAD_LAYOUT_COUNT
 * (the number of rows, not a payload kind).
 */
typedef enum {
/** @brief Row expander used once, here: turns a table row into the enumerator ESHKOL_AD_PAYLOAD_<name>. */
#define ESHKOL_AD_PAYLOAD_LAYOUT_ENUM(name, type) ESHKOL_AD_PAYLOAD_##name,
    ESHKOL_AD_PAYLOAD_LAYOUTS(ESHKOL_AD_PAYLOAD_LAYOUT_ENUM)
#undef ESHKOL_AD_PAYLOAD_LAYOUT_ENUM
    ESHKOL_AD_PAYLOAD_LAYOUT_COUNT
} eshkol_ad_payload_subtype_t;

/**
 * @brief Byte size of a headerless AD payload.
 * @param subtype Payload kind.
 * @return sizeof the C type registered for @p subtype (64 for DUAL_JET, 16
 *         for USER_NUMBER); 0 for ESHKOL_AD_PAYLOAD_LAYOUT_COUNT or any value
 *         outside the table.
 */
static inline size_t eshkol_ad_payload_size(eshkol_ad_payload_subtype_t subtype) {
    switch (subtype) {
/** @brief Row expander used once, here: turns a table row into `case ESHKOL_AD_PAYLOAD_<name>: return sizeof(type);`. */
#define ESHKOL_AD_PAYLOAD_LAYOUT_SIZE(name, type) \
        case ESHKOL_AD_PAYLOAD_##name: return sizeof(type);
        ESHKOL_AD_PAYLOAD_LAYOUTS(ESHKOL_AD_PAYLOAD_LAYOUT_SIZE)
#undef ESHKOL_AD_PAYLOAD_LAYOUT_SIZE
        case ESHKOL_AD_PAYLOAD_LAYOUT_COUNT:
            break;
    }
    return 0;
}

#undef ESHKOL_AD_PAYLOAD_LAYOUTS

// Helper functions for tagged value manipulation
/**
 * @brief Construct a tagged value wrapping a 64-bit signed integer.
 * @param val Integer payload.
 * @param exact Whether the value is R7RS-exact; sets ESHKOL_VALUE_EXACT_FLAG.
 * @return A tagged value of type ESHKOL_VALUE_INT64.
 */
static inline eshkol_tagged_value_t eshkol_make_int64(int64_t val, bool exact) {
    eshkol_tagged_value_t result;
    result.type = ESHKOL_VALUE_INT64;
    result.flags = exact ? ESHKOL_VALUE_EXACT_FLAG : 0;
    result.reserved = 0;
    result.data.int_val = val;
    return result;
}

/**
 * @brief Construct a tagged value wrapping an inexact double.
 * @param val Double-precision payload.
 * @return A tagged value of type ESHKOL_VALUE_DOUBLE with the inexact flag set.
 */
static inline eshkol_tagged_value_t eshkol_make_double(double val) {
    eshkol_tagged_value_t result;
    result.type = ESHKOL_VALUE_DOUBLE;
    result.flags = ESHKOL_VALUE_INEXACT_FLAG;
    result.reserved = 0;
    result.data.double_val = val;
    return result;
}

/**
 * @brief Construct a tagged value wrapping a raw pointer with an explicit type tag.
 * @param ptr Pointer value, stored in the tagged value's ptr_val union member.
 * @param type Type tag to assign (e.g. ESHKOL_VALUE_HEAP_PTR, ESHKOL_VALUE_CALLABLE).
 * @return A tagged value with `flags`/`reserved` cleared and `data.ptr_val = ptr`.
 */
static inline eshkol_tagged_value_t eshkol_make_ptr(uint64_t ptr, uint8_t type) {
    eshkol_tagged_value_t result;
    result.type = type;
    result.flags = 0;
    result.reserved = 0;
    result.data.ptr_val = ptr;
    return result;
}

/**
 * @brief Construct a tagged value wrapping a heap-allocated complex number.
 * @param ptr Pointer to an eshkol_complex_number_t.
 * @return A tagged value of type ESHKOL_VALUE_COMPLEX (always inexact).
 */
static inline eshkol_tagged_value_t eshkol_make_complex(uint64_t ptr) {
    eshkol_tagged_value_t result;
    result.type = ESHKOL_VALUE_COMPLEX;
    result.flags = ESHKOL_VALUE_INEXACT_FLAG;  // Complex numbers are always inexact
    result.reserved = 0;
    result.data.ptr_val = ptr;
    return result;
}

/**
 * @brief Read the integer payload from a tagged value.
 * @param val Tagged value; caller must ensure its type stores int64 data.
 * @return The raw `data.int_val` field, without any type checking.
 */
static inline int64_t eshkol_unpack_int64(const eshkol_tagged_value_t* val) {
    return val->data.int_val;
}

/**
 * @brief Read the double payload from a tagged value.
 * @param val Tagged value; caller must ensure its type stores double data.
 * @return The raw `data.double_val` field, without any type checking.
 */
static inline double eshkol_unpack_double(const eshkol_tagged_value_t* val) {
    return val->data.double_val;
}

/**
 * @brief Read the pointer payload from a tagged value.
 * @param val Tagged value; caller must ensure its type stores pointer data.
 * @return The raw `data.ptr_val` field, without any type checking.
 */
static inline uint64_t eshkol_unpack_ptr(const eshkol_tagged_value_t* val) {
    return val->data.ptr_val;
}

// ═══════════════════════════════════════════════════════════════════════════
// TYPE CHECKING MACROS - Handle both new consolidated and legacy types
// ═══════════════════════════════════════════════════════════════════════════

// Immediate type checks (no masking needed for new types)
#define ESHKOL_IS_NULL_TYPE(type)        ((type) == ESHKOL_VALUE_NULL)
#define ESHKOL_IS_UNSPECIFIED_TYPE(type) ((type) == ESHKOL_VALUE_UNSPECIFIED)
#define ESHKOL_IS_INT64_TYPE(type)       ((type) == ESHKOL_VALUE_INT64)
#define ESHKOL_IS_DOUBLE_TYPE(type)      ((type) == ESHKOL_VALUE_DOUBLE)
#define ESHKOL_IS_BOOL_TYPE(type)        ((type) == ESHKOL_VALUE_BOOL)
#define ESHKOL_IS_CHAR_TYPE(type)        ((type) == ESHKOL_VALUE_CHAR)
#define ESHKOL_IS_SYMBOL_TYPE(type)      ((type) == ESHKOL_VALUE_SYMBOL)
#define ESHKOL_IS_DUAL_NUMBER_TYPE(type) ((type) == ESHKOL_VALUE_DUAL_NUMBER)
#define ESHKOL_IS_COMPLEX_TYPE(type)     ((type) == ESHKOL_VALUE_COMPLEX)

// Storage type checks - for cons cell setters that take int64 or double storage
// INT64 storage: INT64, BOOL, CHAR, SYMBOL, LOGIC_VAR (types that use int_val
// in the union).  LOGIC_VAR is an immediate carrying a variable id, exactly
// like BOOL/CHAR carry their payloads; omitting it here meant a logic variable
// could not be stored in a cons cell, so `'(parent alice ?child)` failed to
// build with "Invalid type for int64 storage value: 10".
// Also includes legacy pointer types (32+) and consolidated types (HEAP_PTR, CALLABLE)
// which store pointer addresses as int64
#define ESHKOL_IS_INT_STORAGE_TYPE(type) ((type) == ESHKOL_VALUE_INT64 || \
                                          (type) == ESHKOL_VALUE_BOOL || \
                                          (type) == ESHKOL_VALUE_CHAR || \
                                          (type) == ESHKOL_VALUE_SYMBOL || \
                                          (type) == ESHKOL_VALUE_LOGIC_VAR || \
                                          (type) == ESHKOL_VALUE_HEAP_PTR || \
                                          (type) == ESHKOL_VALUE_CALLABLE || \
                                          (type) >= 32)

// Consolidated type checks
#define ESHKOL_IS_HEAP_PTR_TYPE(type)    ((type) == ESHKOL_VALUE_HEAP_PTR)
#define ESHKOL_IS_CALLABLE_TYPE(type)    ((type) == ESHKOL_VALUE_CALLABLE)
#define ESHKOL_IS_LOGIC_VAR_TYPE(type)   ((type) == ESHKOL_VALUE_LOGIC_VAR)

// Neuro-symbolic consciousness engine macros
#define ESHKOL_IS_LOGIC_VAR(tv)  ((tv).type == ESHKOL_VALUE_LOGIC_VAR)
#define ESHKOL_LOGIC_VAR_ID(tv)  ((tv).data.int_val)

// ───────────────────────────────────────────────────────────────────────────
// DEPRECATED Legacy type checks - for display system backward compatibility
// New code should check HEAP_PTR/CALLABLE type and read subtype from header
// ───────────────────────────────────────────────────────────────────────────
#define ESHKOL_IS_CONS_PTR_TYPE(type)    ((type) == ESHKOL_VALUE_CONS_PTR)     // DEPRECATED
#define ESHKOL_IS_STRING_PTR_TYPE(type)  ((type) == ESHKOL_VALUE_STRING_PTR)   // DEPRECATED
#define ESHKOL_IS_VECTOR_PTR_TYPE(type)  ((type) == ESHKOL_VALUE_VECTOR_PTR)   // DEPRECATED
#define ESHKOL_IS_TENSOR_PTR_TYPE(type)  ((type) == ESHKOL_VALUE_TENSOR_PTR)   // DEPRECATED
#define ESHKOL_IS_HASH_PTR_TYPE(type)    ((type) == ESHKOL_VALUE_HASH_PTR)     // DEPRECATED
#define ESHKOL_IS_EXCEPTION_TYPE(type)   ((type) == ESHKOL_VALUE_EXCEPTION)    // DEPRECATED
#define ESHKOL_IS_CLOSURE_PTR_TYPE(type) ((type) == ESHKOL_VALUE_CLOSURE_PTR)  // DEPRECATED
#define ESHKOL_IS_LAMBDA_SEXPR_TYPE(type) ((type) == ESHKOL_VALUE_LAMBDA_SEXPR) // DEPRECATED
#define ESHKOL_IS_AD_NODE_PTR_TYPE(type) ((type) == ESHKOL_VALUE_AD_NODE_PTR)  // DEPRECATED

// Combined type checks (consolidated + legacy for display compatibility)
#define ESHKOL_IS_ANY_HEAP_TYPE(type)    (ESHKOL_IS_HEAP_PTR_TYPE(type) || \
                                          ESHKOL_IS_CONS_PTR_TYPE(type) || \
                                          ESHKOL_IS_STRING_PTR_TYPE(type) || \
                                          ESHKOL_IS_VECTOR_PTR_TYPE(type) || \
                                          ESHKOL_IS_TENSOR_PTR_TYPE(type) || \
                                          ESHKOL_IS_HASH_PTR_TYPE(type) || \
                                          ESHKOL_IS_EXCEPTION_TYPE(type))

#define ESHKOL_IS_ANY_CALLABLE_TYPE(type) (ESHKOL_IS_CALLABLE_TYPE(type) || \
                                           ESHKOL_IS_CLOSURE_PTR_TYPE(type) || \
                                           ESHKOL_IS_LAMBDA_SEXPR_TYPE(type) || \
                                           ESHKOL_IS_AD_NODE_PTR_TYPE(type))

// General pointer type check: any type that stores a pointer value
#define ESHKOL_IS_ANY_PTR_TYPE(type)     (ESHKOL_IS_ANY_HEAP_TYPE(type) || \
                                          ESHKOL_IS_ANY_CALLABLE_TYPE(type))

// Exactness checking macros
#define ESHKOL_IS_EXACT(type)         (((type) & ESHKOL_VALUE_EXACT_FLAG) != 0)
#define ESHKOL_IS_INEXACT(type)       (((type) & ESHKOL_VALUE_INEXACT_FLAG) != 0)

// Type manipulation macros
#define ESHKOL_MAKE_EXACT(type)       ((type) | ESHKOL_VALUE_EXACT_FLAG)
#define ESHKOL_MAKE_INEXACT(type)     ((type) | ESHKOL_VALUE_INEXACT_FLAG)
// For new types, no masking needed. For types with exactness flags, mask them off.
#define ESHKOL_GET_BASE_TYPE(type)    ((type) & 0x3F)  // 6 bits for base type (0-63)

// ═══════════════════════════════════════════════════════════════════════════
// OBJECT HEADER SYSTEM (Foundation for Pointer Consolidation)
// All heap-allocated objects will be prefixed with this header.
// The header enables type consolidation: multiple specific types (cons, string,
// vector, etc.) are unified under HEAP_PTR with subtypes stored in the header.
// ═══════════════════════════════════════════════════════════════════════════

// Object flags for GC, linear types, and resource management
#define ESHKOL_OBJ_FLAG_MARKED    0x01  // GC mark bit
#define ESHKOL_OBJ_FLAG_LINEAR    0x02  // Linear type (must be consumed exactly once)
#define ESHKOL_OBJ_FLAG_BORROWED  0x04  // Currently borrowed (temporary access)
#define ESHKOL_OBJ_FLAG_CONSUMED  0x08  // Linear value has been consumed
#define ESHKOL_OBJ_FLAG_SHARED    0x10  // Reference-counted shared object
#define ESHKOL_OBJ_FLAG_WEAK      0x20  // Weak reference (doesn't prevent collection)
#define ESHKOL_OBJ_FLAG_PINNED    0x40  // Pinned in memory (no relocation)
#define ESHKOL_OBJ_FLAG_EXTERNAL  0x80  // External resource (needs explicit cleanup)

/**
 * @brief 8-byte header prepended to every heap-allocated object.
 *
 * Enables pointer-type consolidation: ESHKOL_VALUE_HEAP_PTR, CALLABLE,
 * HANDLE, BUFFER, STREAM, and EVENT tagged values all point past one of
 * these headers, with `subtype` identifying the concrete representation
 * (see heap_subtype_t / callable_subtype_t / handle_subtype_t / etc.).
 * Accessed via the ESHKOL_GET_HEADER family of macros below.
 */
typedef struct eshkol_object_header {
    uint8_t  subtype;      // Distinguishes types within HEAP_PTR/CALLABLE/HANDLE
    uint8_t  flags;        // Object flags (GC marks, linear status, etc.)
    uint16_t ref_count;    // Reference count for shared objects (0 = not ref-counted)
    uint32_t size;         // Object size in bytes (excluding header)
} eshkol_object_header_t;

// Compile-time validation
ESHKOL_STATIC_ASSERT(sizeof(eshkol_object_header_t) == 8,
                     "Object header must be 8 bytes for alignment");

/* OALR object/layout ABI v2 (ADR-0001 SS3, ADR-0000 Stage 4).
 *
 * Defines the 32-byte successor header, the layout-descriptor record, and
 * static assertions pinning BOTH layouts. Selecting v2 is off by default; with
 * the flag off nothing below changes the live object ABI. Included here rather
 * than standalone because it pins the v1 layout above alongside the v2 one, and
 * because ESHKOL_STATIC_ASSERT and eshkol_object_header_t must already exist.
 * See docs/design/ABI_V2_MIGRATION_INVENTORY.md. */
#include "eshkol/memory_abi_v2.h"

// ───────────────────────────────────────────────────────────────────────────
// HEAP_PTR SUBTYPES (type = ESHKOL_VALUE_HEAP_PTR = 8)
// Data structures allocated on the arena
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete data-structure kind for a value tagged ESHKOL_VALUE_HEAP_PTR.
 *
 * Stored in the eshkol_object_header_t::subtype field prepended to the
 * object. Distinguishes the arena-allocated heap data structures (lists,
 * strings, vectors, tensors, hash tables, records, ports, bignums, and the
 * neuro-symbolic/AD structures added for the consciousness engine and
 * Taylor-tower AD) that share the single consolidated HEAP_PTR type tag.
 */
// Interior-pointer classification tags (SW-66, 2026-08-26 libclance
// architecture-verify admission).  Every member below carries a trailing
// [DEEPWALK] or [LEAF] marker: DEEPWALK means the region evacuator
// (lib/core/runtime_regions.cpp, evac_kind_for) MUST walk this subtype's
// interior tagged values/pointers when it escapes a dying region; LEAF means
// a contiguous header+payload copy is sound because the subtype holds no
// interior REGION pointer (a raw non-arena C-heap pointer is fine to
// shallow-copy, since it never dangles when the region's arena is freed).
// This is the source side of INV-oalr-interior-pointer-deepwalk
// (.icc/architecture-model.yaml), graded against a source-derived pattern
// over evac_kind_for's actual `case HEAP_SUBTYPE_X: return EVAC_...;` arms:
// adding a member here without also giving it a real case in that switch is
// exactly the class of regression the invariant exists to catch
// (KB/FACT/SUBSTITUTION/WORKSPACE were dropped to a shallow leaf copy this
// way before ESH-0214d; DNC/SDNC/TAYLOR were never given the tag OR the
// case at all before this fix, so the invariant could not see them; RATIONAL
// was invisible to an earlier hand-copied pattern list for the same reason).
// Keep both sides honest: retag a member the moment its actual evac_kind_for
// treatment changes.
typedef enum {
    HEAP_SUBTYPE_CONS        = 0,   // Cons cell (pair/list node) [DEEPWALK]
    HEAP_SUBTYPE_STRING      = 1,   // String (UTF-8 with length) [LEAF] -- self-contained payload
    HEAP_SUBTYPE_VECTOR      = 2,   // Heterogeneous vector [DEEPWALK]
    HEAP_SUBTYPE_TENSOR      = 3,   // N-dimensional numeric tensor [DEEPWALK]
    HEAP_SUBTYPE_MULTI_VALUE = 4,   // Multiple return values container [DEEPWALK]
    HEAP_SUBTYPE_HASH        = 5,   // Hash table / dictionary [DEEPWALK]
    HEAP_SUBTYPE_EXCEPTION   = 6,   // Exception object [DEEPWALK]
    HEAP_SUBTYPE_RECORD      = 7,   // User-defined record type [DEEPWALK] -- records allocate as vectors
    HEAP_SUBTYPE_BYTEVECTOR  = 8,   // Raw byte vector (R7RS) [LEAF] -- self-contained payload
    HEAP_SUBTYPE_PORT        = 9,   // I/O port [LEAF] -- wraps an OS fd/FILE*; handle intentionally shared, not copied
    HEAP_SUBTYPE_SYMBOL      = 10,  // Interned symbol (distinct from string) [LEAF] -- self-contained payload
    HEAP_SUBTYPE_BIGNUM      = 11,  // Arbitrary-precision integer (R7RS exact) [LEAF] -- self-contained payload
    // Neuro-symbolic consciousness engine types
    HEAP_SUBTYPE_SUBSTITUTION    = 12,  // Immutable binding map {var_id -> tagged_value} [DEEPWALK]
    HEAP_SUBTYPE_FACT            = 13,  // Predicate + arguments: (pred arg1 arg2 ...) [DEEPWALK]
    HEAP_SUBTYPE_RULE            = 14,  // Horn/weighted rule: head :- body... [DEEPWALK]
    HEAP_SUBTYPE_KNOWLEDGE_BASE  = 15,  // Collection of facts with query support [DEEPWALK]
    HEAP_SUBTYPE_FACTOR_GRAPH    = 16,  // Factor graph for probabilistic inference [DEEPWALK]
    HEAP_SUBTYPE_WORKSPACE       = 17,  // Global workspace for cognitive competition [DEEPWALK]
    HEAP_SUBTYPE_PROMISE         = 18,  // Lazy promise (delay/force with memoization) [DEEPWALK]
    HEAP_SUBTYPE_RATIONAL        = 19,  // Exact rational number (numerator/denominator) [DEEPWALK] -- the bignum-backed path carries raw bignum pointers
    HEAP_SUBTYPE_PRNG            = 20,  // Isolated pseudo-random number generator state [LEAF] -- self-contained state words, no interior pointers
    HEAP_SUBTYPE_DNC             = 21,  // Differentiable external memory (NTM/DNC head) [LEAF] -- VERIFIED SW-66: DncHandle.{mem,usage} (lib/core/dnc_api.c) are calloc'd on the C heap, never arena-allocated; a shallow copy preserves both pointers exactly, so they cannot dangle when the region's arena is freed
    HEAP_SUBTYPE_SDNC            = 22,  // SDNC weight-program handle (bytecode-VM-as-transformer θ) [LEAF] -- VERIFIED SW-66: SdncHandle.w (lib/core/sdnc_api.c) is calloc'd on the C heap (not arena-allocated) and .pe[][] is inline scalar data; same reasoning as DNC
    HEAP_SUBTYPE_TAYLOR          = 23,  // Truncated-Taylor tower for arbitrary-order AD (ESH-0186) [DEEPWALK] -- SW-66: a COEFF_RATIONAL (exact) tower's c[] is an array of eshkol_tagged_value_t that can hold HEAP_PTRs to arena-resident HEAP_SUBTYPE_BIGNUM/HEAP_SUBTYPE_RATIONAL coefficients (lib/core/runtime_taylor.c); a COEFF_F64 tower's c[] is raw doubles (nothing to walk, the walk is a cheap no-op)
    HEAP_SUBTYPE_PARAMETER       = 24,  // R7RS dynamic parameter object (make-parameter/parameterize) [DEEPWALK] -- current value, converter, and malloc-owned dynamic-binding stack can carry arena pointers
    HEAP_SUBTYPE_I128            = 25,  // Native fixed-width 128-bit integer (wraps; OFF the numeric tower) [LEAF] -- flat {lo,hi} POD, no interior pointers
    // Reserved: 26-255 for future heap types
} heap_subtype_t;

/**
 * @brief Is @p sub a DECLARED member of heap_subtype_t?
 *
 * The one predicate that separates the two halves of every heap-subtype
 * dispatch.  A subtype byte read out of an object header is untrusted input —
 * a corrupt pointer, a foreign object, a headerless allocation — so a switch
 * over it is dispatching on an OPEN set no matter how closed the enum is.
 * Ask this first: false means "not one of ours", which every caller answers
 * with a loud, value-naming fallback; true means the value IS a declared
 * member, and the switch that follows can then be exhaustive with no
 * `default:` at all, so the compiler catches a subtype nobody handled.
 *
 * Splitting the question this way is what lets both halves be honest at once.
 * The single `default:` those switches used to carry answered "corrupt byte"
 * and "enum member added last week" with the same shrug — which is how
 * KB / FACT / SUBSTITUTION / WORKSPACE were shallow-copied by the region
 * evacuator (ESH-0214d) and how four tensor AD node types came back with
 * gradients of exactly zero (PR #498).
 *
 * This switch is itself exhaustive and has no default, so adding a member to
 * heap_subtype_t without listing it here is a compile error.
 */
static inline bool eshkol_heap_subtype_is_declared(uint8_t sub) {
    ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
    switch ((heap_subtype_t)sub) {
        case HEAP_SUBTYPE_CONS:
        case HEAP_SUBTYPE_STRING:
        case HEAP_SUBTYPE_VECTOR:
        case HEAP_SUBTYPE_TENSOR:
        case HEAP_SUBTYPE_MULTI_VALUE:
        case HEAP_SUBTYPE_HASH:
        case HEAP_SUBTYPE_EXCEPTION:
        case HEAP_SUBTYPE_RECORD:
        case HEAP_SUBTYPE_BYTEVECTOR:
        case HEAP_SUBTYPE_PORT:
        case HEAP_SUBTYPE_SYMBOL:
        case HEAP_SUBTYPE_BIGNUM:
        case HEAP_SUBTYPE_SUBSTITUTION:
        case HEAP_SUBTYPE_FACT:
        case HEAP_SUBTYPE_RULE:
        case HEAP_SUBTYPE_KNOWLEDGE_BASE:
        case HEAP_SUBTYPE_FACTOR_GRAPH:
        case HEAP_SUBTYPE_WORKSPACE:
        case HEAP_SUBTYPE_PROMISE:
        case HEAP_SUBTYPE_RATIONAL:
        case HEAP_SUBTYPE_PRNG:
        case HEAP_SUBTYPE_DNC:
        case HEAP_SUBTYPE_SDNC:
        case HEAP_SUBTYPE_TAYLOR:
        case HEAP_SUBTYPE_PARAMETER:
        case HEAP_SUBTYPE_I128:
            return true;
    }
    ESHKOL_EXHAUSTIVE_SWITCH_END
    return false;  /* value 14 (reserved for RULE) and 26-255 */
}


// ───────────────────────────────────────────────────────────────────────────
// CALLABLE SUBTYPES (type = ESHKOL_VALUE_CALLABLE = 9)
// Function-like objects that can be invoked
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete callable kind for a value tagged ESHKOL_VALUE_CALLABLE.
 *
 * Stored in the eshkol_object_header_t::subtype field prepended to the
 * callable object, distinguishing compiled closures, homoiconic
 * lambda-as-data representations, autodiff nodes, built-in primitives, and
 * (reserved for future use) first-class continuations.
 */
typedef enum {
    CALLABLE_SUBTYPE_CLOSURE      = 0,  // Compiled closure (func_ptr + env)
    CALLABLE_SUBTYPE_LAMBDA_SEXPR = 1,  // Lambda as data (homoiconicity)
    CALLABLE_SUBTYPE_AD_NODE      = 2,  // Autodiff computation node
    CALLABLE_SUBTYPE_PRIMITIVE    = 3,  // Built-in primitive function
    CALLABLE_SUBTYPE_CONTINUATION = 4,  // First-class continuation (future)
    // Reserved: 5-255 for future callable types
} callable_subtype_t;

/**
 * @brief Is @p sub a DECLARED member of callable_subtype_t?  See
 *        eshkol_heap_subtype_is_declared for why this predicate exists.
 */
static inline bool eshkol_callable_subtype_is_declared(uint8_t sub) {
    ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
    switch ((callable_subtype_t)sub) {
        case CALLABLE_SUBTYPE_CLOSURE:
        case CALLABLE_SUBTYPE_LAMBDA_SEXPR:
        case CALLABLE_SUBTYPE_AD_NODE:
        case CALLABLE_SUBTYPE_PRIMITIVE:
        case CALLABLE_SUBTYPE_CONTINUATION:
            return true;
    }
    ESHKOL_EXHAUSTIVE_SWITCH_END
    return false;
}

// ───────────────────────────────────────────────────────────────────────────
// HANDLE SUBTYPES (type = ESHKOL_VALUE_HANDLE = 16, future multimedia)
// External resources requiring explicit lifecycle management
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete external-resource kind for a value tagged ESHKOL_VALUE_HANDLE.
 *
 * Reserved for the future multimedia/systems API: window, GPU context,
 * audio/MIDI/camera devices, sockets, framebuffers, files, threads, and
 * mutexes each requiring explicit lifecycle management outside the GC.
 */
typedef enum {
    HANDLE_SUBTYPE_WINDOW       = 0,   // Window/surface handle
    HANDLE_SUBTYPE_GL_CONTEXT   = 1,   // OpenGL/Vulkan/Metal context
    HANDLE_SUBTYPE_AUDIO_DEVICE = 2,   // Audio output device
    HANDLE_SUBTYPE_MIDI_PORT    = 3,   // MIDI I/O port
    HANDLE_SUBTYPE_CAMERA       = 4,   // Camera capture device
    HANDLE_SUBTYPE_SOCKET       = 5,   // Network socket
    HANDLE_SUBTYPE_FRAMEBUFFER  = 6,   // Offscreen render target
    HANDLE_SUBTYPE_FILE         = 7,   // File handle (distinct from PORT)
    HANDLE_SUBTYPE_THREAD       = 8,   // Thread handle
    HANDLE_SUBTYPE_MUTEX        = 9,   // Mutex/lock handle
    // Reserved: 10-255 for future handle types
} handle_subtype_t;

// ───────────────────────────────────────────────────────────────────────────
// BUFFER SUBTYPES (type = ESHKOL_VALUE_BUFFER = 17, future multimedia)
// Memory regions for zero-copy data transfer
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete memory-region kind for a value tagged ESHKOL_VALUE_BUFFER.
 *
 * Reserved for the future multimedia API's zero-copy data buffers (raw
 * bytes, image/audio samples, GPU vertex/index/uniform buffers, textures,
 * and memory-mapped files).
 */
typedef enum {
    BUFFER_SUBTYPE_RAW         = 0,   // Raw byte buffer
    BUFFER_SUBTYPE_IMAGE       = 1,   // Image pixel data
    BUFFER_SUBTYPE_AUDIO       = 2,   // Audio sample data
    BUFFER_SUBTYPE_VERTEX      = 3,   // GPU vertex buffer
    BUFFER_SUBTYPE_INDEX       = 4,   // GPU index buffer
    BUFFER_SUBTYPE_UNIFORM     = 5,   // GPU uniform buffer
    BUFFER_SUBTYPE_TEXTURE     = 6,   // Texture data
    BUFFER_SUBTYPE_MAPPED      = 7,   // Memory-mapped file
    // Reserved: 8-255 for future buffer types
} buffer_subtype_t;

// ───────────────────────────────────────────────────────────────────────────
// STREAM SUBTYPES (type = ESHKOL_VALUE_STREAM = 18, future multimedia)
// Async I/O and data flow pipelines
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete async data-flow kind for a value tagged ESHKOL_VALUE_STREAM.
 *
 * Reserved for the future multimedia API's lazy/async I/O pipelines (byte,
 * audio, video, MIDI, and network streams, plus transform/filter stages).
 */
typedef enum {
    STREAM_SUBTYPE_BYTE        = 0,   // Raw byte stream
    STREAM_SUBTYPE_AUDIO       = 1,   // Audio sample stream
    STREAM_SUBTYPE_VIDEO       = 2,   // Video frame stream
    STREAM_SUBTYPE_MIDI        = 3,   // MIDI event stream
    STREAM_SUBTYPE_NETWORK     = 4,   // Network data stream
    STREAM_SUBTYPE_TRANSFORM   = 5,   // Transform/filter pipeline
    // Reserved: 6-255 for future stream types
} stream_subtype_t;

// ───────────────────────────────────────────────────────────────────────────
// EVENT SUBTYPES (type = ESHKOL_VALUE_EVENT = 19, future multimedia)
// Real-time event handling
// ───────────────────────────────────────────────────────────────────────────
/**
 * @brief Concrete real-time event kind for a value tagged ESHKOL_VALUE_EVENT.
 *
 * Reserved for the future multimedia API's event system (input, window,
 * audio, MIDI, timer, network, and user-defined custom events).
 */
typedef enum {
    EVENT_SUBTYPE_INPUT        = 0,   // Keyboard/mouse/touch input
    EVENT_SUBTYPE_WINDOW       = 1,   // Window resize/focus/close
    EVENT_SUBTYPE_AUDIO        = 2,   // Audio buffer ready/underrun
    EVENT_SUBTYPE_MIDI         = 3,   // MIDI note/CC/sysex
    EVENT_SUBTYPE_TIMER        = 4,   // Timer tick
    EVENT_SUBTYPE_NETWORK      = 5,   // Network packet/connection
    EVENT_SUBTYPE_CUSTOM       = 6,   // User-defined event
    // Reserved: 7-255 for future event types
} event_subtype_t;

// ───────────────────────────────────────────────────────────────────────────
// HEADER ACCESS MACROS
// These macros allow accessing the header from a data pointer
// Memory layout: [header (8 bytes)][object data (variable)]
// ───────────────────────────────────────────────────────────────────────────

// Get active ABI header pointer from data pointer (8B in v1, 32B in v2)
#define ESHKOL_GET_HEADER_ACTIVE(data_ptr) \
    ((eshkol_object_header_active_t*)((uint8_t*)(data_ptr) - ESHKOL_OBJECT_HEADER_SIZE))

// Get header pointer from data pointer (legacy v1 alias; active-aware)
#define ESHKOL_GET_HEADER(data_ptr) \
    ESHKOL_GET_HEADER_ACTIVE(data_ptr)

// Get data pointer from header pointer (adds active header size)
#define ESHKOL_GET_DATA_PTR(header_ptr) \
    ((void*)((uint8_t*)(header_ptr) + ESHKOL_OBJECT_HEADER_SIZE))

// Get subtype from data pointer
#define ESHKOL_GET_SUBTYPE(data_ptr) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->subtype)

// Get flags from data pointer
#define ESHKOL_GET_FLAGS(data_ptr) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->flags)

// Set subtype on data pointer
#define ESHKOL_SET_SUBTYPE(data_ptr, st) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->subtype = (st))

// Set flags on data pointer
#define ESHKOL_SET_FLAGS(data_ptr, fl) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->flags = (fl))

// Check if object has specific flag
#define ESHKOL_HAS_FLAG(data_ptr, flag) \
    ((ESHKOL_GET_FLAGS(data_ptr) & (flag)) != 0)

// Set a specific flag
#define ESHKOL_ADD_FLAG(data_ptr, flag) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->flags |= (flag))

// Clear a specific flag
#define ESHKOL_CLEAR_FLAG(data_ptr, flag) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->flags &= ~(flag))

// Get object payload size from data pointer (v1: size, v2: payload_size)
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
#define ESHKOL_GET_OBJ_SIZE(data_ptr) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->payload_size)
#else
#define ESHKOL_GET_OBJ_SIZE(data_ptr) \
    (ESHKOL_GET_HEADER_ACTIVE(data_ptr)->size)
#endif

// Stamp an active-ABI heap object header (8B v1 or 32B v2) at @p mem.
static inline void eshkol_stamp_object_header(void* mem,
                                              uint8_t subtype,
                                              uint8_t flags,
                                              uint32_t payload_size) {
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    eshkol_object_header_v2_t* hdr = (eshkol_object_header_v2_t*)mem;
    hdr->payload_size = payload_size;
    hdr->layout_id = eshkol_layout_id_for_heap_subtype_inline(subtype);
    hdr->subtype = subtype;
    hdr->flags = flags;
    hdr->object_id = (uint64_t)(uintptr_t)((uint8_t*)mem + ESHKOL_OBJECT_HEADER_SIZE);
    hdr->home = NULL;
    hdr->aux = 0;
#else
    eshkol_object_header_t* hdr = (eshkol_object_header_t*)mem;
    hdr->subtype = subtype;
    hdr->flags = flags;
    hdr->ref_count = 0;
    hdr->size = payload_size;
#endif
}

// Stamp an active-ABI callable object header (8B v1 or 32B v2) at @p mem
// using the callable subtype namespace (not heap_subtype_t, which aliases 0..4).
static inline void eshkol_stamp_callable_header(void* mem,
                                                uint8_t callable_subtype,
                                                uint8_t flags,
                                                uint32_t payload_size) {
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    eshkol_object_header_v2_t* hdr = (eshkol_object_header_v2_t*)mem;
    hdr->payload_size = payload_size;
    hdr->layout_id = eshkol_layout_id_for_callable_subtype_inline(callable_subtype);
    hdr->subtype = callable_subtype;
    hdr->flags = flags;
    hdr->object_id = (uint64_t)(uintptr_t)((uint8_t*)mem + ESHKOL_OBJECT_HEADER_SIZE);
    hdr->home = NULL;
    hdr->aux = 0;
#else
    eshkol_object_header_t* hdr = (eshkol_object_header_t*)mem;
    hdr->subtype = callable_subtype;
    hdr->flags = flags;
    hdr->ref_count = 0;
    hdr->size = payload_size;
#endif
}

// Base address of the whole allocation (header first) for a payload pointer.
// The inverse of ESHKOL_GET_DATA_PTR.
#define ESHKOL_GET_OBJECT_BASE(data_ptr) \
    ((void*)ESHKOL_GET_HEADER(data_ptr))

// Total allocated footprint of a header-prefixed object, header included and
// rounded exactly the way arena_allocate_with_header() rounds it. A caller that
// needs to COPY a whole object — the arena's scope-retention primitive
// (arena_scope_end_retaining) does — asks here instead of recomputing the
// layout, so the header change this family exists to absorb reaches it too.
#define ESHKOL_GET_OBJECT_TOTAL_SIZE(data_ptr) \
    ((size_t)((ESHKOL_OBJECT_HEADER_SIZE + \
               (size_t)ESHKOL_GET_OBJ_SIZE(data_ptr) + \
               (ESHKOL_OBJECT_PAYLOAD_ALIGN - 1u)) & ~(size_t)(ESHKOL_OBJECT_PAYLOAD_ALIGN - 1u)))

#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V1
// Get reference count from data pointer (ABI v1 only; v2 uses OALR regions)
#define ESHKOL_GET_REF_COUNT(data_ptr) \
    (ESHKOL_GET_HEADER(data_ptr)->ref_count)

// Increment reference count (returns new count)
#define ESHKOL_INC_REF(data_ptr) \
    (++(ESHKOL_GET_HEADER(data_ptr)->ref_count))

// Decrement reference count (returns new count)
#define ESHKOL_DEC_REF(data_ptr) \
    (--(ESHKOL_GET_HEADER(data_ptr)->ref_count))
#endif

// ───────────────────────────────────────────────────────────────────────────
// COMPATIBILITY MACROS FOR TYPE CHECKING (Display System Use)
// ───────────────────────────────────────────────────────────────────────────
// These macros support BOTH legacy and consolidated formats for the display
// system to render old data. M1 Migration is COMPLETE - new code should use:
//   - HEAP_PTR type + ESHKOL_GET_SUBTYPE() to check heap subtypes
//   - CALLABLE type + ESHKOL_GET_SUBTYPE() to check callable subtypes
// ───────────────────────────────────────────────────────────────────────────

// Check if value is a cons cell (legacy CONS_PTR or new HEAP_PTR with CONS subtype)
#define ESHKOL_IS_CONS_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_CONS_PTR || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_CONS))

// Check if value is a string (legacy STRING_PTR or new HEAP_PTR with STRING subtype)
#define ESHKOL_IS_STRING_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_STRING_PTR || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_STRING))

// Check if value is a vector (legacy VECTOR_PTR or new HEAP_PTR with VECTOR subtype)
#define ESHKOL_IS_VECTOR_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_VECTOR_PTR || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_VECTOR))

// Check if value is a tensor (legacy TENSOR_PTR or new HEAP_PTR with TENSOR subtype)
#define ESHKOL_IS_TENSOR_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_TENSOR_PTR || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_TENSOR))

// Check if value is a hash table (legacy HASH_PTR or new HEAP_PTR with HASH subtype)
#define ESHKOL_IS_HASH_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_HASH_PTR || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_HASH))

// Check if value is an exception (legacy EXCEPTION or new HEAP_PTR with EXCEPTION subtype)
#define ESHKOL_IS_EXCEPTION_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_EXCEPTION || \
     ((val).type == ESHKOL_VALUE_HEAP_PTR && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_EXCEPTION))

// Check if value is a multi-value (ONLY new HEAP_PTR with MULTI_VALUE subtype)
#define ESHKOL_IS_MULTI_VALUE(val) \
    ((val).type == ESHKOL_VALUE_HEAP_PTR && \
     (val).data.ptr_val != 0 && \
     ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_MULTI_VALUE)

// Check if value is a bignum
#define ESHKOL_IS_BIGNUM(val) \
    ((val).type == ESHKOL_VALUE_HEAP_PTR && \
     (val).data.ptr_val != 0 && \
     ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_BIGNUM)

// Check if value is a closure (legacy CLOSURE_PTR or new CALLABLE with CLOSURE subtype)
#define ESHKOL_IS_CLOSURE_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_CLOSURE_PTR || \
     ((val).type == ESHKOL_VALUE_CALLABLE && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == CALLABLE_SUBTYPE_CLOSURE))

// Check if value is a lambda sexpr (legacy LAMBDA_SEXPR or new CALLABLE with LAMBDA_SEXPR subtype)
#define ESHKOL_IS_LAMBDA_SEXPR_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_LAMBDA_SEXPR || \
     ((val).type == ESHKOL_VALUE_CALLABLE && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == CALLABLE_SUBTYPE_LAMBDA_SEXPR))

// Check if value is an AD node (legacy AD_NODE_PTR or new CALLABLE with AD_NODE subtype)
#define ESHKOL_IS_AD_NODE_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_AD_NODE_PTR || \
     ((val).type == ESHKOL_VALUE_CALLABLE && \
      (val).data.ptr_val != 0 && \
      ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == CALLABLE_SUBTYPE_AD_NODE))

// Check if value is any heap pointer (legacy individual types OR new consolidated HEAP_PTR)
#define ESHKOL_IS_HEAP_PTR_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_HEAP_PTR || \
     (val).type == ESHKOL_VALUE_CONS_PTR || \
     (val).type == ESHKOL_VALUE_STRING_PTR || \
     (val).type == ESHKOL_VALUE_VECTOR_PTR || \
     (val).type == ESHKOL_VALUE_TENSOR_PTR || \
     (val).type == ESHKOL_VALUE_HASH_PTR || \
     (val).type == ESHKOL_VALUE_EXCEPTION)

// Check if value is any callable (legacy individual types OR new consolidated CALLABLE)
#define ESHKOL_IS_CALLABLE_COMPAT(val) \
    ((val).type == ESHKOL_VALUE_CALLABLE || \
     (val).type == ESHKOL_VALUE_CLOSURE_PTR || \
     (val).type == ESHKOL_VALUE_LAMBDA_SEXPR || \
     (val).type == ESHKOL_VALUE_AD_NODE_PTR)

// Check if value is a multimedia handle
#define ESHKOL_IS_HANDLE(val) ((val).type == ESHKOL_VALUE_HANDLE)

// Check if value is a multimedia buffer
#define ESHKOL_IS_BUFFER(val) ((val).type == ESHKOL_VALUE_BUFFER)

// Check if value is a multimedia stream
#define ESHKOL_IS_STREAM(val) ((val).type == ESHKOL_VALUE_STREAM)

// Check if value is a multimedia event
#define ESHKOL_IS_EVENT(val)  ((val).type == ESHKOL_VALUE_EVENT)

// ═══════════════════════════════════════════════════════════════════════════
// END OBJECT HEADER SYSTEM
// ═══════════════════════════════════════════════════════════════════════════

// Dual number helper functions for forward-mode automatic differentiation
/**
 * @brief Construct a dual number from a value and its derivative.
 * @param value Function value f(x).
 * @param derivative Derivative value f'(x).
 * @return An eshkol_dual_number_t with both fields set.
 */
static inline eshkol_dual_number_t eshkol_make_dual(double value, double derivative) {
    eshkol_dual_number_t result = {0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0};
    result.value = value;
    result.derivative = derivative;
    return result;
}

/**
 * @brief Read the value component f(x) of a dual number.
 * @param d Dual number to read.
 * @return The `value` field.
 */
static inline double eshkol_dual_value(const eshkol_dual_number_t* d) {
    return d->value;
}

/**
 * @brief Read the derivative component f'(x) of a dual number.
 * @param d Dual number to read.
 * @return The `derivative` field.
 */
static inline double eshkol_dual_derivative(const eshkol_dual_number_t* d) {
    return d->derivative;
}

// ===== COMPUTATIONAL GRAPH NODE TYPES =====
// AD node types for reverse-mode automatic differentiation

/**
 * @brief Operation kind recorded at each node of the reverse-mode AD tape.
 *
 * Selects which forward computation and backward gradient rule ad_node_t
 * represents: constants/variables, elementwise arithmetic and math
 * functions, neural-network activation and tensor/transformer operations,
 * qLLM hyperbolic-geometry operations, and their scalar/tensor variants.
 * AD_NODE_TYPE_COUNT is a sentinel for bounds-checked dispatch tables and is
 * not itself a valid node type.
 */
/*
 * GENERATED FROM inc/eshkol/ad_node_registry.def — do not add members here.
 *
 * Every member below is one ESHKOL_AD_NODE row in that file, which also states
 * the node's payload kind (scalar or tensor) and what its reverse pass does in
 * eshkol_tensor_backward_dispatch.  Declaring the node type and declaring its
 * backward disposition are the same act, so a node type cannot enter this enum
 * without saying what happens when a gradient reaches it.  This is the fix for
 * the #498 class: a dispatch switch whose `default:` asserted, in a comment,
 * that no tensor node could reach it, while four already did — and returned
 * gradients of exactly 0.0 with no diagnostic and exit 0.  See the header of
 * ad_node_registry.def for the full argument and for how to add a node type.
 *
 * The numeric values are an ABI (emitted LLVM IR compares node->type against
 * integer literals), so each row states its value explicitly and the assertion
 * below proves the set stays dense — dense is what the node-type-indexed
 * dispatch tables rely on.
 */
typedef enum {
#define ESHKOL_AD_NODE(NAME, VALUE, PAYLOAD, TENSOR_BACKWARD, BRIDGE_FN) \
    AD_NODE_##NAME = (VALUE),
#include "eshkol/ad_node_registry.def"
#undef ESHKOL_AD_NODE

    // Sentinel for bounds checking
    AD_NODE_TYPE_COUNT
} ad_node_type_t;

/** @brief Number of rows in ad_node_registry.def. */
enum {
    ESHKOL_AD_NODE_REGISTRY_ROWS = 0
#define ESHKOL_AD_NODE(NAME, VALUE, PAYLOAD, TENSOR_BACKWARD, BRIDGE_FN) + 1
#include "eshkol/ad_node_registry.def"
#undef ESHKOL_AD_NODE
};

/* Prove every explicit ABI value equals the generated row ordinal. Counting
 * rows alone cannot detect two swapped explicit values. */
enum {
#define ESHKOL_AD_NODE(NAME, VALUE, PAYLOAD, TENSOR_BACKWARD, BRIDGE_FN) \
    ESHKOL_AD_NODE_ORDINAL_##NAME,
#include "eshkol/ad_node_registry.def"
#undef ESHKOL_AD_NODE
    ESHKOL_AD_NODE_ORDINAL_COUNT
};

#define ESHKOL_AD_NODE(NAME, VALUE, PAYLOAD, TENSOR_BACKWARD, BRIDGE_FN) \
    ESHKOL_STATIC_ASSERT((int)AD_NODE_##NAME == (int)ESHKOL_AD_NODE_ORDINAL_##NAME, \
        "ad_node_registry.def VALUE must equal its row ordinal");
#include "eshkol/ad_node_registry.def"
#undef ESHKOL_AD_NODE

/* Cast to int on both sides: these are two DIFFERENT enum types (the row
 * counter is its own anonymous enum), and C++20 deprecates comparing them. */
ESHKOL_STATIC_ASSERT((int)ESHKOL_AD_NODE_REGISTRY_ROWS == (int)AD_NODE_TYPE_COUNT,
    "ad_node_registry.def values must be dense: one row per value, "
    "0..AD_NODE_TYPE_COUNT-1, no gaps and no duplicates");

/**
 * Custom vector-Jacobian-product descriptor for AD_NODE_CUSTOM.
 *
 * An AD_NODE_CUSTOM node models an opaque scalar-valued primitive y = f(x_0..x_{n-1})
 * whose reverse-mode adjoint is supplied externally rather than by a hardcoded
 * formula. During the backward pass the node's accumulated upstream gradient
 * (dL/dy) is passed to `backward`, which fills `out_grads[i] = dy/dx_i` as an
 * unscaled local partial; the runtime then accumulates
 * `upstream * out_grads[i]` into `inputs[i]`.
 *
 * A pointer to this struct is stored in ad_node_t::saved_tensors[0]; the node's
 * num_saved is 1. The struct, its `inputs` array, and its `ctx` are arena-owned
 * with the same lifetime as the tape.
 */
typedef struct eshkol_custom_vjp {
    /* Receives upstream for context, but fills unscaled dy/dx_i local partials. */
    void (*backward)(void* ctx, double upstream, double* out_grads, int n);
    void* ctx;              /* Opaque context (e.g. Hamiltonian handle + params). */
    struct ad_node** inputs;/* n input variable nodes to accumulate into. */
    int n;                  /* Number of inputs / gradient components. */
} eshkol_custom_vjp_t;

/**
 * @brief One node of the reverse-mode AD computational graph.
 *
 * Records a single operation's forward value, accumulated backward
 * gradient, and links to its input nodes so the tape can be walked in
 * reverse topological order during backpropagation. Scalar operations use
 * `value`/`gradient`; tensor operations additionally use `tensor_value` /
 * `tensor_gradient` and, where a backward rule needs forward-pass
 * intermediates (softmax output, conv indices, etc.), `saved_tensors`.
 * `params` holds the small set of operation-specific scalars (e.g. conv
 * kernel/stride/padding, attention head count) needed to run the correct
 * backward rule for `type`.
 */
typedef struct ad_node {
    ad_node_type_t type;     // Type of operation
    double value;            // Computed value during forward pass (scalar)
    double gradient;         // Accumulated gradient during backward pass (scalar)
    struct ad_node* input1;  // First parent node (null for constants/variables)
    struct ad_node* input2;  // Second parent node (null for unary ops)
    size_t id;              // Unique node ID for topological sorting

    // === Extended fields for tensor operations ===
    // These are optional and only used for tensor-based AD nodes

    // Tensor data (when operating on tensors instead of scalars)
    void* tensor_value;      // Pointer to tensor value (null for scalar nodes)
    void* tensor_gradient;   // Pointer to tensor gradient (null for scalar nodes)

    // Additional inputs for multi-input operations (attention, etc.)
    struct ad_node* input3;  // Third input (e.g., V in attention)
    struct ad_node* input4;  // Fourth input (e.g., mask in attention)

    // Saved tensors for backward pass (e.g., softmax output, conv indices)
    void** saved_tensors;    // Array of saved tensors for backward
    size_t num_saved;        // Number of saved tensors

    // Operation parameters
    union {
        double alpha;        // For leaky_relu, dropout rate, etc.
        double curvature;    // For hyperbolic/Poincare operations
        int64_t axis;        // For reduction operations (sum, mean)
        struct {
            int64_t kernel_h, kernel_w;   // For conv2d, pooling
            int64_t stride_h, stride_w;
            int64_t pad_h, pad_w;
        } conv_params;
        struct {
            int64_t num_heads;            // For multi-head attention
            int64_t head_dim;
        } attention_params;
    } params;

    // Shape information for tensor operations
    int64_t* shape;          // Output shape
    size_t ndim;             // Number of dimensions

    // Exact scalar payloads used by mixed Taylor/reverse-mode nodes.  The
    // double fields above remain the fast numeric projection, while these
    // optional arena-owned tagged values are authoritative whenever present.
    // Keeping them out-of-line preserves the existing node field offsets and
    // lets exact bignum/rational tangents survive tape recording and region
    // evacuation without reinterpreting a pointer as an f64.
    eshkol_tagged_value_t* exact_value;
    eshkol_tagged_value_t* exact_gradient;
} ad_node_t;

/**
 * @brief Tape recording all AD nodes created during a forward pass.
 *
 * Nodes are appended to `nodes` in evaluation (creation) order as the
 * forward computation executes; backpropagation walks the tape in reverse.
 * `variables` tracks the subset of nodes that are independent input
 * variables, so gradients with respect to them can be extracted after the
 * backward pass completes.
 *
 * `owner_arena` is a dedicated child arena containing only this tape's header,
 * node array, and recorded nodes. `parent_arena` is the caller's allocation
 * arena; it owns the child for region teardown, while explicit release destroys
 * only the child. This separation ensures a tape release cannot rewind or
 * poison user-visible allocations made during the differentiated function.
 */
typedef struct ad_tape {
    ad_node_t** nodes;         // Array of nodes in evaluation order
    size_t num_nodes;          // Current number of nodes
    size_t capacity;           // Allocated capacity
    ad_node_t** variables;     // Input variable nodes
    size_t num_variables;      // Number of input variables
    struct arena* owner_arena; // Dedicated tape-only arena; growth and nodes use it
    struct arena* parent_arena; // Caller/region arena that owns this child arena
    struct arena_scope* allocation_scope; // Reserved for legacy tapes; never caller-owned
    bool backward_active; // True while a reverse traversal is reading this tape
} ad_tape_t;

// ===== CLOSURE ENVIRONMENT STRUCTURES =====
// Support for lexical closures - capturing parent scope variables

// Closure environment structure (arena-allocated)
// Holds captured variables from parent scope for nested functions
//
// VARIADIC ENCODING: The num_captures field encodes both capture count and variadic info:
//   - Bits 0-31:  num_captures
//   - Bits 32-47: fixed_param_count (up to 65535 fixed params)
//   - Bit 63:     is_variadic flag (1 = variadic, 0 = not variadic)
//
// Use the macros below to extract/encode these values:
/**
 * @brief Accessors/constructor for the packed `num_captures` field of
 * eshkol_closure_env_t.
 *
 * The single size_t packs three logically distinct values so the header
 * stays minimal: capture count, fixed parameter count, and a variadic flag
 * (see field layout above). CLOSURE_ENV_PACK builds the packed value;
 * the GET_* macros extract each component.
 */
#define CLOSURE_ENV_GET_NUM_CAPTURES(packed) ((uint64_t)(packed) & UINT64_C(0xFFFFFFFF))
#define CLOSURE_ENV_GET_FIXED_PARAMS(packed) (((uint64_t)(packed) >> 32) & UINT64_C(0xFFFF))
#define CLOSURE_ENV_IS_VARIADIC(packed) (((packed) >> 63) & 1)
#define CLOSURE_ENV_PACK(num_caps, fixed_params, is_var) \
    (((uint64_t)(num_caps) & UINT64_C(0xFFFFFFFF)) | \
     (((uint64_t)(fixed_params) & UINT64_C(0xFFFF)) << 32) | \
     ((uint64_t)(is_var) << 63))

/**
 * @brief Arena-allocated environment holding a closure's captured variables.
 *
 * Laid out as a minimal packed header (`num_captures`, see the
 * CLOSURE_ENV_* macros) followed by a flexible array of the captured
 * tagged values themselves, so the whole environment is a single
 * contiguous allocation.
 */
typedef struct eshkol_closure_env {
    uint64_t num_captures;                // Packed: captures | (fixed_params << 32) | (is_variadic << 63)
    eshkol_tagged_value_t captures[];     // Flexible array of captured values
} eshkol_closure_env_t;

// Compile-time size validation
ESHKOL_STATIC_ASSERT(sizeof(eshkol_closure_env_t) == sizeof(uint64_t),
                     "Closure environment header must be minimal");

// Closure return type constants (matches eshkol_value_type_t but with additional info)
// These are used to determine function behavior without calling it
#define CLOSURE_RETURN_UNKNOWN     0x00  // Return type not known (untyped lambda)
#define CLOSURE_RETURN_SCALAR      0x01  // Returns a scalar (int64 or double)
#define CLOSURE_RETURN_VECTOR      0x02  // Returns a vector/tensor
#define CLOSURE_RETURN_LIST        0x03  // Returns a list (cons cells)
#define CLOSURE_RETURN_FUNCTION    0x04  // Returns another function (higher-order)
#define CLOSURE_RETURN_BOOL        0x05  // Returns a boolean
#define CLOSURE_RETURN_STRING      0x06  // Returns a string
#define CLOSURE_RETURN_VOID        0x07  // Returns null/void

// Closure flags (stored in closure->flags field)
#define CLOSURE_FLAG_VARIADIC              0x01  // Closure accepts variadic arguments
#define CLOSURE_FLAG_NAMED                 0x02  // Closure has a bound name
#define ESHKOL_CLOSURE_FLAG_VARIADIC       CLOSURE_FLAG_VARIADIC  // Alias for consistency
#define ESHKOL_CLOSURE_FLAG_NAMED          CLOSURE_FLAG_NAMED     // Alias for consistency

/**
 * @brief Most parameters a procedure may declare, on every engine.
 *
 * A declaration wider than this is refused where it is written, by the native
 * code generator and by the bytecode compiler, with the same diagnostic.
 * The bound is the point up to which native compilation stays linear in the
 * parameter count: a call passes one staged argument per parameter, and the
 * parameter list itself costs one argument slot each.
 */
#define ESHKOL_MAX_PARAMETERS 4096

/**
 * @brief Most FIXED parameters a procedure may have to be called through a
 *        procedure VALUE (a closure, rather than by name).
 *
 * A call through a value does not know which procedure it will enter, so it
 * dispatches on the arity the callee reports: one arm per fixed arity, each
 * entering the procedure with that many arguments. The arms are quadratic in
 * this bound and nothing else at a call site is, so the bound is what keeps a
 * wide call linear in its argument count. It is also the range a closure
 * object records its arity in (@ref eshkol_closure_t::input_arity).
 *
 * A procedure with more fixed parameters than this is still declared and
 * called by name; applying it as a value raises a catchable error that names
 * the limit. Both engines use the same wording.
 */
#define ESHKOL_MAX_VALUE_CALL_PARAMETERS 255

/**
 * @brief Most arguments one call may spell out, on every engine.
 *
 * A call site stages one argument slot per argument and the code generator
 * emits one store and one load for each, so its own cost is linear; the
 * engines' argument counts, staging widths and bytecode operands are all
 * described in sixteen bits. A call that spells out more than this is refused
 * where it is written, with the same diagnostic on both engines, rather than
 * compiled into something no engine can describe.
 */
#define ESHKOL_MAX_CALL_ARGUMENTS 65535

/**
 * @brief Full closure object: function pointer plus captured environment.
 *
 * Allocated whenever a closure-returning form (lambda, named let, etc.)
 * produces a first-class function value. `env` may be NULL for closures
 * with no captures (top-level defines). `sexpr_ptr` links back to the
 * closure's S-expression form to support homoiconicity (e.g. `(display
 * some-lambda)`); `return_type` records enough static information
 * (CLOSURE_RETURN_*) to make dispatch decisions (e.g. for autodiff) without
 * invoking the closure.
 */
typedef struct eshkol_closure {
    uint64_t func_ptr;                    // Pointer to the lambda function
    eshkol_closure_env_t* env;            // Pointer to captured environment (may be NULL for no captures)
    uint64_t sexpr_ptr;                   // Pointer to S-expression representation for homoiconicity
    const char* name;                     // Bound name from (define name ...) or NULL for anonymous lambdas
    uint8_t return_type;                  // Return type category (CLOSURE_RETURN_*)
    uint8_t input_arity;                  // Low 8 bits of the expected argument count
    uint8_t flags;                        // Additional flags (CLOSURE_FLAG_VARIADIC, etc.)
    uint8_t input_arity_high;             // High 8 bits of that count: see ESHKOL_CLOSURE_ARITY
    uint32_t hott_type_id;                // HoTT TypeId for the return type (0 = unknown)
} eshkol_closure_t;

/**
 * @brief A closure's declared argument count (its fixed count when variadic).
 *
 * The count is kept in two bytes rather than one so that it can describe
 * every procedure up to ESHKOL_MAX_PARAMETERS. The low byte keeps the offset
 * the field has always had, and the high byte occupies what was padding, so
 * nothing else in the object moved.
 */
#define ESHKOL_CLOSURE_ARITY(closure) \
    ((uint32_t)(closure)->input_arity | ((uint32_t)(closure)->input_arity_high << 8))

/** @brief Store @p arity in a closure's two arity bytes. */
#define ESHKOL_CLOSURE_SET_ARITY(closure, arity)                      \
    do {                                                              \
        (closure)->input_arity = (uint8_t)((arity) & 0xFF);           \
        (closure)->input_arity_high = (uint8_t)(((arity) >> 8) & 0xFF); \
    } while (0)

/**
 * @brief Pack the metadata a closure allocation carries beside its arity.
 *
 * return_type occupies bits 0-7, the argument count bits 8-23 (sixteen, so
 * ESHKOL_MAX_PARAMETERS fits), and the HoTT type id the bits above it.
 */
#define ESHKOL_CLOSURE_RETURN_TYPE_INFO(return_type, arity, hott_type_id) \
    ((uint64_t)((return_type) & 0xFF) |                                   \
     (((uint64_t)(arity) & 0xFFFF) << 8) |                                \
     ((uint64_t)(hott_type_id) << 24))
#define ESHKOL_CLOSURE_INFO_RETURN_TYPE(info) ((uint8_t)((info) & 0xFF))
#define ESHKOL_CLOSURE_INFO_ARITY(info) ((uint32_t)(((info) >> 8) & 0xFFFF))
#define ESHKOL_CLOSURE_INFO_HOTT_ID(info) ((uint32_t)(((info) >> 24) & 0xFFFFFFFF))

// Compile-time size validation for closure structure
ESHKOL_STATIC_ASSERT(sizeof(eshkol_closure_t) == 40,
                     "Closure structure must be 40 bytes for alignment");
// Generated code addresses these fields by byte offset, and the browser lite
// runtimes write them by offset too, so a reorder has to be a compile error
// here rather than a wrong answer there. The object-ABI fingerprint pins the
// object HEADER, which every object shares; a single object's field order is
// pinned here, and a stale artifact is refused by the stdlib identity digest
// and the JIT object-cache key, both derived from this header's contents.
#if UINTPTR_MAX == UINT64_MAX
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, return_type) == 32,
                     "closure return_type must stay at offset 32");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, input_arity) == 33,
                     "closure arity low byte must stay at offset 33");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, flags) == 34,
                     "closure flags must stay at offset 34");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, input_arity_high) == 35,
                     "closure arity high byte must stay at offset 35");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, hott_type_id) == 36,
                     "closure HoTT type id must stay at offset 36");
#else
/* 32-bit targets (e.g. wasm32): env (4B+4B pad) + name (4B) place trailing
 * metadata at offsets 28..32 while keeping sizeof(eshkol_closure_t) == 40. */
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, return_type) == 28,
                     "32-bit closure return_type must stay at offset 28");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, input_arity) == 29,
                     "32-bit closure arity low byte must stay at offset 29");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, flags) == 30,
                     "32-bit closure flags must stay at offset 30");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, input_arity_high) == 31,
                     "32-bit closure arity high byte must stay at offset 31");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_closure_t, hott_type_id) == 32,
                     "32-bit closure HoTT type id must stay at offset 32");
#endif
ESHKOL_STATIC_ASSERT(ESHKOL_MAX_PARAMETERS <= 0xFFFF,
                     "a procedure's arity must fit the two bytes the closure records it in");

// Helper macros for closure type queries
#define CLOSURE_RETURNS_VECTOR(closure) ((closure)->return_type == CLOSURE_RETURN_VECTOR)
#define CLOSURE_RETURNS_SCALAR(closure) ((closure)->return_type == CLOSURE_RETURN_SCALAR)
#define CLOSURE_RETURNS_FUNCTION(closure) ((closure)->return_type == CLOSURE_RETURN_FUNCTION)
#define CLOSURE_TYPE_KNOWN(closure) ((closure)->return_type != CLOSURE_RETURN_UNKNOWN)

/**
 * @brief Get a closure's static return-type category from a tagged value.
 *
 * Supports both the consolidated CALLABLE type (verifying the object
 * header's subtype is CALLABLE_SUBTYPE_CLOSURE before dereferencing) and
 * the deprecated legacy CLOSURE_PTR tag.
 *
 * @param tagged Tagged value expected to hold a closure.
 * @return One of the CLOSURE_RETURN_* constants, or CLOSURE_RETURN_UNKNOWN
 *         if @p tagged is not a closure, is NULL, or has an unrecognized
 *         subtype.
 */
static inline uint8_t eshkol_closure_get_return_type(eshkol_tagged_value_t tagged) {
    uint8_t base_type = tagged.type & 0x3F;  // Mask off flags

    // Check for consolidated CALLABLE type
    if (base_type == ESHKOL_VALUE_CALLABLE) {
        uint64_t ptr = tagged.data.ptr_val;
        if (!ptr) return CLOSURE_RETURN_UNKNOWN;
        // For CALLABLE, verify subtype is closure before reading
        eshkol_object_header_active_t* header = ESHKOL_GET_HEADER_ACTIVE((void*)ptr);
        if (header->subtype != CALLABLE_SUBTYPE_CLOSURE) {
            return CLOSURE_RETURN_UNKNOWN;
        }
        eshkol_closure_t* closure = (eshkol_closure_t*)ptr;
        return closure->return_type;
    }

    // Legacy support: CLOSURE_PTR (deprecated)
    if (base_type == ESHKOL_VALUE_CLOSURE_PTR) {
        uint64_t ptr = tagged.data.ptr_val;
        eshkol_closure_t* closure = (eshkol_closure_t*)ptr;
        return closure ? closure->return_type : CLOSURE_RETURN_UNKNOWN;
    }

    return CLOSURE_RETURN_UNKNOWN;
}

/**
 * @brief Check whether a closure's static return type is a vector/tensor.
 * @param tagged Tagged value expected to hold a closure.
 * @return true if eshkol_closure_get_return_type() reports CLOSURE_RETURN_VECTOR.
 * @note Used by autodiff to pick the scalar vs. tensor differentiation path.
 */
static inline bool eshkol_closure_returns_vector(eshkol_tagged_value_t tagged) {
    return eshkol_closure_get_return_type(tagged) == CLOSURE_RETURN_VECTOR;
}

/**
 * @brief Check whether a closure's static return type is a scalar.
 * @param tagged Tagged value expected to hold a closure.
 * @return true if eshkol_closure_get_return_type() reports CLOSURE_RETURN_SCALAR.
 * @note Used by autodiff to pick the scalar vs. tensor differentiation path.
 */
static inline bool eshkol_closure_returns_scalar(eshkol_tagged_value_t tagged) {
    return eshkol_closure_get_return_type(tagged) == CLOSURE_RETURN_SCALAR;
}

// ===== PRIMITIVE FUNCTION STRUCTURE =====
// Primitive functions are built-in operations that are not closures.
// Unlike closures, they don't have captured environments or S-expression representations.
// The object header's subtype field indicates CALLABLE_SUBTYPE_PRIMITIVE.

// Primitive flags
#define PRIMITIVE_FLAG_VARIADIC    0x01  // Primitive accepts variadic arguments
#define PRIMITIVE_FLAG_PURE        0x02  // Primitive has no side effects

/**
 * Runtime representation of a primitive/builtin function.
 *
 * Primitives are similar to closures but without captured environments.
 * They store metadata needed for introspection (arity, name, type).
 */
typedef struct eshkol_primitive {
    uint64_t func_ptr;                    // Pointer to the native function implementation
    const char* name;                     // Name of the primitive (e.g., "car", "cdr", "+")
    uint8_t input_arity;                  // Number of expected input arguments (0-255)
    uint8_t flags;                        // Primitive flags (variadic, pure, etc.)
    uint16_t reserved;                    // Padding for alignment
    uint32_t hott_type_id;                // HoTT TypeId for function signature (0 = unknown)
} eshkol_primitive_t;

// Compile-time size validation for primitive structure
ESHKOL_STATIC_ASSERT(sizeof(eshkol_primitive_t) == 24,
                     "Primitive structure must be 24 bytes for alignment");

// Helper to check if primitive is variadic
#define PRIMITIVE_IS_VARIADIC(prim) (((prim)->flags & PRIMITIVE_FLAG_VARIADIC) != 0)

// Helper to check if primitive is pure (no side effects)
#define PRIMITIVE_IS_PURE(prim) (((prim)->flags & PRIMITIVE_FLAG_PURE) != 0)

// ===== END CLOSURE ENVIRONMENT STRUCTURES =====

// ===== EXCEPTION HANDLING STRUCTURES =====
// Support for R7RS-compatible exception handling (guard, raise, error)

/**
 * @brief Built-in exception type codes for R7RS-style error handling.
 *
 * Stored in eshkol_exception_t::type; ESHKOL_EXCEPTION_USER_DEFINED marks
 * exceptions raised by user code via `(raise ...)` / `(error ...)` with a
 * condition type not covered by the built-in categories.
 */
typedef enum {
    ESHKOL_EXCEPTION_ERROR = 0,        // Generic error
    ESHKOL_EXCEPTION_TYPE_ERROR,       // Type mismatch
    ESHKOL_EXCEPTION_FILE_ERROR,       // File operation failed
    ESHKOL_EXCEPTION_READ_ERROR,       // Read/parse error
    ESHKOL_EXCEPTION_SYNTAX_ERROR,     // Syntax error
    ESHKOL_EXCEPTION_RANGE_ERROR,      // Index out of bounds
    ESHKOL_EXCEPTION_ARITY_ERROR,      // Wrong number of arguments
    ESHKOL_EXCEPTION_DIVIDE_BY_ZERO,   // Division by zero
    ESHKOL_EXCEPTION_USER_DEFINED      // User-defined exception
} eshkol_exception_type_t;

/**
 * @brief Arena-allocated exception/condition object.
 *
 * Represents a raised R7RS condition: its type code, human-readable
 * message, an array of irritant values (additional data attached via
 * `error`/`raise`), and source location for diagnostics. Wrapped in a
 * tagged value via eshkol_make_exception_value() for use as an ordinary
 * Scheme value (e.g. bound by `guard`).
 */
typedef struct eshkol_exception {
    eshkol_exception_type_t type;      // Exception type code
    char* message;                      // Error message
    eshkol_tagged_value_t* irritants;   // Array of irritant values
    uint32_t num_irritants;             // Number of irritants
    uint32_t line;                      // Source line (0 = unknown)
    uint32_t column;                    // Source column (0 = unknown)
    char* filename;                     // Source filename (NULL = unknown)
} eshkol_exception_t;

/**
 * @brief One entry in the `guard`/exception handler stack.
 *
 * Each active `guard` form pushes one of these, storing the setjmp buffer
 * to longjmp back into when an exception is raised, and linking to the
 * previously active handler so it can be restored on exit.
 */
typedef struct eshkol_exception_handler {
    void* jmp_buf_ptr;                  // Pointer to setjmp buffer
    // Dynamic-wind stack present when this handler was installed.  A raise
    // must run after-thunks for every extent entered after this point before
    // it transfers control with longjmp.
    void* wind_mark;
    // Innermost promise evaluation active when the handler was installed.
    // A raise rolls back every later evaluation before longjmp so failed
    // promise computations remain retryable per R7RS.
    void* promise_mark;
    // #341: region-stack depth when this handler was installed. A raise closes
    // every region opened after this point — `with-region` bodies and open
    // `region-open` handles alike — after deep-promoting the raised value out of
    // them, so a non-local exit can neither leak a region nor leave the
    // allocation slot pointing at an arena it is about to free.
    uint64_t region_mark;
    // Reverse-mode AD state when this handler was installed.
    //
    // A gradient/jacobian/hessian pass turns AD MODE on, pushes its tape, calls
    // the differentiated function and turns AD mode off again on the normal
    // exit.  A raise from inside that call -- the differentiated function's own
    // error, or the operator's admission refusal -- skips the normal exit, so
    // without this the whole rest of the program keeps running in AD mode with
    // a dead tape published: every later tensor op silently returns an AD-node
    // carrier where the program asks for a number, and every later gradient
    // records onto a tape that is no longer the innermost one.  This is the
    // same mark-and-unwind contract the dynamic-wind, promise and region marks
    // above already implement; AD state is dynamic state too.
    unsigned char ad_mode_active;
    uint64_t ad_tape_depth;
    void* ad_tape_current;
    void* ad_seed_node;
    uint64_t ad_mixed_record_count;
    struct eshkol_exception_handler* prev;  // Previous handler in stack
    // SW-58: guard-loop replay snapshot.
    //
    // A self-recursive tail call in the body of a `guard` is lowered as a loop
    // back edge (ESH-0222), which is what makes a resident tick loop run in
    // constant stack. R7RS's semantics for the same program keep one LIVE
    // guard per activation, so a re-raise out of the innermost handler must
    // find the NEXT activation's handler, holding THAT activation's variable
    // values. The back edge therefore does not drop the handler frame: it
    // leaves it on `g_exception_handler_stack` and attaches the departing
    // activation's loop-carried values here. When a raise lands on such a
    // frame, the landing pad restores those values before running the clauses,
    // so the handler chain a program observes is exactly the one it would have
    // observed had every activation kept a native frame — the collapse buys
    // stack, never semantics.
    //
    // replay_active is clear on an ordinary handler frame. The buffer is
    // malloc'd, owned by the frame, and kept (with its capacity) across
    // recycling so a re-entered guard loop allocates at most once per
    // handler-chain depth. Zero-arity replay uses the active bit because its
    // value count is necessarily zero.
    eshkol_tagged_value_t* replay_values;
    uint8_t replay_active;      // set even for a zero-arity replay snapshot
    int64_t replay_count;       // live entries in replay_values
    int64_t replay_capacity;    // allocated entries
    // with-exception-handler's handler procedure. raise-continuable calls it
    // in the dynamic environment of the raise and returns its value, instead
    // of transferring control to this frame. A guard frame has none.
    eshkol_tagged_value_t handler_proc;
    uint8_t has_handler_proc;
    // Set while handler_proc runs for a raise-continuable. R7RS 6.11 calls a
    // handler with the handlers outside its own installed, so a raise inside
    // it passes over this frame; transferring control outward also leaves
    // this frame's extent, so that raise retires the frame.
    uint8_t handler_running;
} eshkol_exception_handler_t;

// Global exception state (thread-local in multi-threaded context)
#if defined(__cplusplus)
#define ESHKOL_RUNTIME_THREAD_LOCAL thread_local
#elif defined(_MSC_VER)
#define ESHKOL_RUNTIME_THREAD_LOCAL __declspec(thread)
#else
#define ESHKOL_RUNTIME_THREAD_LOCAL _Thread_local
#endif
// Current exception being handled (NULL if none)
extern ESHKOL_RUNTIME_THREAD_LOCAL eshkol_exception_t* g_current_exception;
// Top of exception handler stack (NULL if no handlers)
extern ESHKOL_RUNTIME_THREAD_LOCAL eshkol_exception_handler_t* g_exception_handler_stack;

// Exception API functions (implemented in arena_memory.cpp)
/**
 * @brief Allocate a new exception object of the given type and message.
 * @param type Exception type code.
 * @param message Human-readable error message; copied/owned by the runtime arena.
 * @return Newly allocated eshkol_exception_t, with no irritants and no location set.
 *         Always preceded by its object header (subtype HEAP_SUBTYPE_EXCEPTION),
 *         exactly as eshkol_make_exception_with_header() builds it, because
 *         eshkol_raise() hands every raised exception to a handler as a
 *         HEAP_PTR value. Before the runtime arena exists the object comes
 *         from the C heap.
 */
eshkol_exception_t* eshkol_make_exception(eshkol_exception_type_t type, const char* message);
/**
 * @brief Like eshkol_make_exception(), but also allocates the object's heap header.
 *
 * Use this variant when the exception will be wrapped directly into an
 * ESHKOL_VALUE_HEAP_PTR-tagged value (subtype HEAP_SUBTYPE_EXCEPTION) rather
 * than the legacy ESHKOL_VALUE_EXCEPTION tag.
 * @param type Exception type code.
 * @param message Human-readable error message.
 * @return Newly allocated eshkol_exception_t preceded by an object header.
 */
eshkol_exception_t* eshkol_make_exception_with_header(eshkol_exception_type_t type, const char* message);
/**
 * @brief Append an irritant value to an exception's irritant list.
 * @param exc Exception to modify.
 * @param irritant Tagged value to append (copied by value).
 */
void eshkol_exception_add_irritant(eshkol_exception_t* exc, eshkol_tagged_value_t irritant);
/**
 * @brief Append an irritant value to an exception's irritant list, by pointer.
 * @param exc Exception to modify.
 * @param irritant Pointer to the tagged value to append (dereferenced and copied).
 */
void eshkol_exception_add_irritant_ptr(eshkol_exception_t* exc, const eshkol_tagged_value_t* irritant);
/**
 * @brief Attach source-location information to an exception for diagnostics.
 * @param exc Exception to modify.
 * @param line Source line (0 = unknown).
 * @param column Source column (0 = unknown).
 * @param filename Source file name (NULL = unknown); ownership per the implementation's convention.
 */
void eshkol_exception_set_location(eshkol_exception_t* exc, uint32_t line, uint32_t column, const char* filename);
/**
 * @brief Raise an exception, transferring control to the innermost active handler.
 *
 * Sets @p exception as `g_current_exception` and longjmps to the buffer at
 * the top of `g_exception_handler_stack`. Does not return if a handler is
 * active; behavior with no active handler follows the runtime's top-level
 * uncaught-exception path.
 * @param exception Exception to raise.
 */
void eshkol_raise(eshkol_exception_t* exception);

/**
 * @brief Raise the secondary exception required when a non-continuable
 *        handler returns.
 * @param original The original condition, used to identify the failure in
 *        the secondary exception message.
 *
 * R7RS 6.11 requires a handler that returns from `raise` to cause a new
 * exception in the handler's dynamic environment. The handler itself has
 * already been removed from the active stack when this is called, so an
 * enclosing handler receives the secondary exception.
 */
void eshkol_raise_secondary_exception(eshkol_exception_t* original);
// R7RS error-object accessors (implemented in runtime_exceptions_hosted.cpp)
/**
 * @brief R7RS `error-object?` predicate.
 * @param obj Tagged value to test.
 * @return Nonzero if @p obj is an error/exception object, zero otherwise.
 */
int  eshkol_error_object_p(const eshkol_tagged_value_t* obj);
/**
 * @brief R7RS `error-object-message` accessor.
 * @param obj Error object to query.
 * @param out Output tagged value receiving the message string.
 */
void eshkol_error_object_message(const eshkol_tagged_value_t* obj, eshkol_tagged_value_t* out);
/**
 * @brief R7RS `error-object-irritants` accessor.
 * @param obj Error object to query.
 * @param out Output tagged value receiving the list of irritants.
 */
void eshkol_error_object_irritants(const eshkol_tagged_value_t* obj, eshkol_tagged_value_t* out);
/**
 * @brief Push a new exception handler frame onto the handler stack.
 * @param jmp_buf_ptr Pointer to the setjmp buffer to longjmp to on raise.
 */
void eshkol_push_exception_handler(void* jmp_buf_ptr);
/**
 * @brief Pop the innermost exception handler frame, restoring the previous one.
 */
void eshkol_pop_exception_handler(void);
/**
 * @brief Record @p proc as the handler procedure of the innermost handler
 *        frame (with-exception-handler), for raise-continuable.
 */
void eshkol_set_exception_handler_procedure(const eshkol_tagged_value_t* proc);
/**
 * @brief Begin (raise-continuable *obj).
 *
 * When the current handler frame has a procedure, marks the frame running,
 * writes the procedure to @p proc_out and returns the frame; the caller calls
 * the procedure with *obj and then calls eshkol_raise_continuable_end(frame).
 * Otherwise (a guard frame, or no handler) raises *obj as `raise` does and
 * does not return.
 */
void* eshkol_raise_continuable_begin(const eshkol_tagged_value_t* obj,
                                     eshkol_tagged_value_t* proc_out);
/**
 * @brief Finish a raise-continuable begun by eshkol_raise_continuable_begin.
 */
void eshkol_raise_continuable_end(void* frame);

/**
 * @brief Number of exception handler frames currently installed.
 *
 * SW-58: a TCO'd guard loop records this at loop setup and unwinds back to it
 * on every exit, so the replay frames its back edges leave standing cannot
 * outlive the loop.
 * @return Current depth of `g_exception_handler_stack`.
 */
int64_t eshkol_exception_handler_depth(void);

/**
 * @brief Pop exception handler frames until the chain is @p depth deep.
 *
 * A no-op when the chain is already at or below @p depth.
 * @param depth Target depth, as returned earlier by eshkol_exception_handler_depth().
 */
void eshkol_exception_handlers_unwind_to(int64_t depth);

/**
 * @brief Attach a guard-loop replay snapshot to the top @p frames handler frames.
 *
 * SW-58. Called on a TCO back edge taken from inside @p frames open `guard`
 * bodies: the frames stay installed (they are the enclosing activations'
 * handlers) and each records the loop-carried values of the activation that is
 * about to be replaced.
 * @param vals   Contiguous array of @p count tagged values (the loop parameters).
 * @param count  Number of values.
 * @param frames How many top-of-chain frames to attach the snapshot to.
 */
void eshkol_guard_replay_snapshot(const eshkol_tagged_value_t* vals,
                                  int64_t count, int64_t frames);

/**
 * @brief Restore a guard-loop replay snapshot from the handler frame that fired.
 *
 * SW-58. Called at the top of a `guard`'s landing pad, before the frame is
 * popped. When the frame that just fired carries a snapshot of @p count values
 * they are copied into @p out and 1 is returned; otherwise @p out is untouched
 * and 0 is returned (the raise came from the innermost activation, whose values
 * are already live).
 * @param out   Destination array of @p count tagged values.
 * @param count Number of values expected.
 * @return 1 if a snapshot was restored, 0 otherwise.
 */
int eshkol_guard_replay_restore(eshkol_tagged_value_t* out, int64_t count);

/* Native continuation support for the heap/TLS exception-handler chain. */
void* eshkol_exception_handler_snapshot(void);
void eshkol_exception_handler_restore_snapshot(void* snapshot);

/**
 * @brief Snapshot the current native promise-evaluation chain.
 * @return Opaque mark accepted by eshkol_promise_eval_commit_to() and
 *         eshkol_promise_eval_unwind_to().
 */
void* eshkol_promise_eval_mark(void);
/** Begin evaluating an unforced promise (original_state is 0 or 2). */
void eshkol_promise_eval_begin(void* promise, int64_t original_state);
/** Commit the current ordinary promise to @p result. */
void eshkol_promise_eval_commit_one(void* promise,
                                    const eshkol_tagged_value_t* result);
/** Commit all pending delay-force promises back to @p mark. */
void eshkol_promise_eval_commit_to(void* mark,
                                   const eshkol_tagged_value_t* result);
/** Roll back all active promise evaluations back to @p mark. */
void eshkol_promise_eval_unwind_to(void* mark);
/**
 * @brief Test whether an exception matches a given type code.
 * @param exc Exception to test.
 * @param type Type code to compare against.
 * @return Nonzero if `exc->type == type`, zero otherwise.
 */
int eshkol_exception_type_matches(eshkol_exception_t* exc, eshkol_exception_type_t type);

/**
 * @brief Wrap an exception pointer in a tagged value (legacy EXCEPTION tag).
 * @param exc Exception object to wrap.
 * @return A tagged value of type ESHKOL_VALUE_EXCEPTION pointing at @p exc.
 */
static inline eshkol_tagged_value_t eshkol_make_exception_value(eshkol_exception_t* exc) {
    eshkol_tagged_value_t result;
    result.type = ESHKOL_VALUE_EXCEPTION;
    result.flags = 0;
    result.reserved = 0;
    result.data.ptr_val = (uint64_t)exc;
    return result;
}

// ===== END EXCEPTION HANDLING STRUCTURES =====

// ===== FIRST-CLASS CONTINUATIONS =====

/**
 * @brief Captured state for a first-class continuation created by `call/cc`.
 *
 * Holds the setjmp point on the capturing call/cc's stack frame, the value
 * to be delivered when the continuation is later invoked, and the
 * dynamic-wind stack marker at capture time (used to correctly run
 * before/after thunks when the continuation is invoked from a different
 * dynamic extent).
 */
typedef struct eshkol_continuation_state {
    void* jmp_buf_ptr;                  // Points to jmp_buf on the call/cc caller's stack
    eshkol_tagged_value_t value;        // Value passed when continuation is invoked
    void* wind_mark;                    // Dynamic-wind stack marker at capture time
    void* promise_mark;                 // Promise-evaluation chain marker at capture time
    // #341: region-stack depth at capture time. Invoking the continuation closes
    // every region opened since, after deep-promoting the delivered value out of
    // them (see eshkol_region_unwind_for_continuation).
    uint64_t region_mark;
    // Durable copy of the C stack frames this continuation needs, so it stays
    // re-invocable after the frame that captured it has returned and its
    // memory been reused. `jmp_buf_ptr` alone only survives while that frame
    // is still live, which is why re-entry into a returned frame previously
    // SIGILL'd/SIGSEGV'd (ledger SW-60).
    //
    // stack_lo/stack_hi bound the captured region [lo, hi) in the ORIGINAL
    // address range; the bytes are restored to exactly those addresses on
    // resume, so every interior pointer (frame pointers, addresses of locals
    // held in closures, the jmp_buf itself) stays valid without relocation.
    // saved_stack is arena-owned and never mutated, which is what makes the
    // continuation multi-shot: each resume re-copies the same pristine image.
    void* stack_lo;
    void* stack_hi;
    void* saved_stack;
    uint64_t saved_len;
    // Set when the bounded region-pin budget rejected this continuation.
    // Such a continuation is never resumed: failing at capture is safer than
    // allowing a later resume to dereference an arena that has been reclaimed.
    // The in-tree capture path now enforces exactly that — it raises out of
    // eshkol_make_continuation_state_flags() rather than returning a state
    // carrying this flag — so an in-tree program can no longer hold one. The
    // field stays in this published struct for ABI stability and as the resume
    // path's backstop against an out-of-tree producer.
    uint8_t region_pin_failed;
    // Native continuations also capture the dynamic exception-handler chain.
    // The handler nodes contain jmp_buf pointers into the saved stack image,
    // so the chain must be restored before resuming that image. The snapshot
    // is an opaque runtime-owned template; each resume receives a fresh clone
    // so multi-shot invocation cannot consume it.
    void* handler_snapshot;
} eshkol_continuation_state_t;

/**
 * @brief Widest argument list a single tail transfer may carry.
 *
 * A transfer copies the callee's arguments into the thread's transfer record,
 * so the record fixes the arity a transfer can express. A call site with more
 * arguments than this keeps the ordinary (stack-consuming, loud) lowering
 * rather than silently dropping arguments -- the code generator checks the
 * bound before it chooses the transfer path.
 *
 * 32 matches GRAD_MAX_ARITY, the widest arity any other dispatch path in the
 * backend admits.
 */
#define ESHKOL_TAIL_TRANSFER_MAX_ARGS 32

/**
 * @brief The pending general tail call of one thread (ADR-0006 section 3).
 *
 * A tail call that `musttail` cannot take -- different arity between the two
 * procedures, a `guard` frame that owes a handler pop, or a target whose LLVM
 * backend refuses an aggregate-return musttail -- is performed by RETURNING
 * rather than calling. The caller fills this record, sets @c pending, and
 * returns normally so that every epilogue it owes still runs; the driver loop
 * in the nearest ordinary entry then invokes @c target. Native stack stays
 * constant across the whole chain.
 *
 * @c argv is owned by the record, never by a frame: the uniform entry named by
 * @c target loads all @c argc slots before it calls the real body, so a
 * transfer performed by that body may overwrite the buffer safely.
 */
typedef struct eshkol_tail_transfer {
    uint32_t pending;   // 1 while a transfer is queued; the driver clears it
    uint32_t argc;      // Number of live slots in argv
    void* target;       // Uniform entry: eshkol_tagged_value_t (*)(const eshkol_tagged_value_t*, uint64_t)
    // Field order is part of the compiled ABI: generated code addresses argv
    // by byte offset. A change here cannot be read by an older artifact,
    // because both caches key on content that includes this header -- the
    // precompiled stdlib carries an identity symbol derived from a digest of
    // inc/eshkol/* (a stale stdlib.o or .bc is refused by name at load), and
    // the JIT object cache keys on a hash of the bitcode those offsets are
    // compiled into.
    void* handoff;      // Code address a closure uniform entry is about to enter; that
                        // procedure's driver consumes it and runs its body without
                        // driving, leaving any transfer it queues to the driver that
                        // dispatched it. NULL otherwise.
    eshkol_tagged_value_t argv[ESHKOL_TAIL_TRANSFER_MAX_ARGS];
} eshkol_tail_transfer_t;

/**
 * @brief Address of the calling thread's tail-transfer record.
 *
 * Per-thread because worker threads (parallel-map and friends) run compiled
 * closures concurrently and must not overwrite each other's pending transfer.
 *
 * @return Never NULL.
 */
eshkol_tail_transfer_t* eshkol_tail_transfer_slot(void);

/**
 * @brief Drop any queued tail transfer and pending hand-off for this thread.
 *
 * Called where compiled code catches an exception or resumes a continuation:
 * the records belong to frames that no longer exist.
 */
void eshkol_tail_transfer_reset(void);

/**
 * @brief Enters a nullary procedure on behalf of the runtime.
 *
 * The compiler emits one of these per module. It applies the closure-call
 * protocol of ordinary generated calls -- the callee's capture layout, its
 * arity and variadic checks, continuations and parameters used as procedures
 * -- to the procedure at @p thunk and stores its value at @p result. Only
 * pointers cross the boundary, so the runtime never has to know how a
 * procedure receives its captured variables.
 */
typedef void (*eshkol_thunk_caller_t)(const eshkol_tagged_value_t* thunk,
                                      eshkol_tagged_value_t* result);

/**
 * @brief One entry in the `dynamic-wind` stack.
 *
 * Records the before/after thunks of an active `dynamic-wind` so that the
 * runtime can run them when a continuation invocation or a raise leaves or
 * re-enters this dynamic extent. The thunks are entered through
 * `call_thunk`, the caller emitted by the compiler that produced them.
 */
typedef struct eshkol_dynamic_wind_entry {
    eshkol_tagged_value_t before;       // Before thunk (callable)
    eshkol_tagged_value_t after;        // After thunk (callable)
    struct eshkol_dynamic_wind_entry* prev;  // Previous entry in stack
    // Native cleanup run instead of `after` when non-NULL. Borrow scopes
    // (call-with-port, call-with-input-file, call-with-output-file) use it to
    // close their handle on an exception or continuation escape as well as
    // on normal return.
    void (*native_after)(void* arg);
    void* native_after_arg;
    // Enters `before` and `after`; NULL for native-cleanup entries.
    eshkol_thunk_caller_t call_thunk;
} eshkol_dynamic_wind_entry_t;

// Global dynamic-wind stack
extern ESHKOL_RUNTIME_THREAD_LOCAL eshkol_dynamic_wind_entry_t* g_dynamic_wind_stack;

// Continuation runtime functions

/**
 * @brief Capture-site classification flags for eshkol_make_continuation_state_flags().
 *
 * SW-74. The only flag that exists says what the compiler was able to PROVE
 * about the continuation it is about to create; the zero value is always the
 * conservative answer, so a caller that knows nothing passes 0 and gets the
 * historical behaviour.
 */
enum {
    /**
     * The continuation provably cannot outlive the frame capturing it: `proc`
     * is a literal one-parameter lambda whose body only ever uses its parameter
     * as the operator of a direct call (callCCContinuationStaysLocal(),
     * lib/backend/llvm_codegen.cpp). That is the early-return / escape idiom.
     *
     * Two things follow, and both are memory policy, never semantics:
     *   • no C-stack image is captured (the frame is still live at every
     *     possible invocation, so plain setjmp/longjmp is already correct);
     *   • no open region is PINNED. A region's dynamic extent strictly contains
     *     the frame's, so such a continuation cannot be invoked after the region
     *     closes, and pinning it would retain the whole arena for nothing. This
     *     is the fix for SW-74: before it, an escape-only `call/cc` inside a
     *     `with-region` loop permanently leaked one region arena per iteration.
     */
    ESHKOL_CONT_FLAG_ESCAPE_ONLY = 1u << 0
};

/**
 * @brief Allocate the captured state for a new continuation, with the capture
 *        site's escape classification.
 *
 * @param arena Arena to allocate from.
 * @param jmp_buf_ptr setjmp buffer captured at the call/cc call site.
 * @param flags Bitwise OR of ESHKOL_CONT_FLAG_* — 0 means "assume this
 *        continuation may outlive its frame", which is always safe.
 * @return Newly allocated eshkol_continuation_state_t.
 */
eshkol_continuation_state_t* eshkol_make_continuation_state_flags(void* arena,
                                                                 void* jmp_buf_ptr,
                                                                 uint64_t flags);
/**
 * @brief Allocate the captured state for a new continuation (conservative).
 *
 * Equivalent to eshkol_make_continuation_state_flags(arena, jmp_buf_ptr, 0):
 * the continuation is assumed to be able to outlive its frame, so every open
 * region is pinned. Kept as the stable ABI entry point for callers that have
 * no classification to offer.
 *
 * @param arena Arena to allocate from.
 * @param jmp_buf_ptr setjmp buffer captured at the call/cc call site.
 * @return Newly allocated eshkol_continuation_state_t.
 */
eshkol_continuation_state_t* eshkol_make_continuation_state(void* arena, void* jmp_buf_ptr);
/**
 * @brief Wrap a captured continuation state in an invocable closure.
 * @param arena Arena to allocate the closure from.
 * @param state_ptr Continuation state previously created by
 *        eshkol_make_continuation_state(); invoking the returned closure
 *        with a value longjmps back to the capture point delivering it.
 * @return Opaque pointer to the resulting closure object.
 */
void* eshkol_make_continuation_closure(void* arena, void* state_ptr);
/**
 * @brief Snapshot the live C stack into the continuation, making it re-entrant.
 *
 * Must be called on the call/cc normal path *after* setjmp has written the
 * jmp_buf, so the captured image holds a jmp_buf worth jumping through. Copies
 * [current frame, thread stack base) into @p arena. On any failure the
 * continuation keeps the historical escape-only behaviour rather than a
 * half-captured image.
 *
 * @param arena Arena to allocate the stack image from.
 * @param state_ptr Continuation state from eshkol_make_continuation_state().
 */
void eshkol_continuation_capture_stack(void* arena, void* state_ptr);
/** Capture the currently installed native exception-handler chain. */
void eshkol_continuation_capture_handlers(void* state_ptr);
/**
 * @brief Resume a captured continuation, delivering state->value. Never returns.
 *
 * Restores the continuation's saved stack image to its original addresses and
 * longjmps to the capture point. Because the image is never mutated, the same
 * continuation may be resumed any number of times.
 *
 * @param state_ptr Continuation state to resume.
 */
void eshkol_continuation_resume(void* state_ptr);
/** Restore the handler chain captured in a native continuation. */
void eshkol_continuation_restore_handlers(void* state_ptr);
/**
 * @brief Move the dynamic-wind stack to @p target_mark, running the `after`
 *        thunks of extents being left and the `before` thunks of extents being
 *        entered (R7RS 6.10 rerooting).
 *
 * Used on the continuation-invoke path. Unlike eshkol_unwind_dynamic_wind(),
 * which only handles escapes to an ancestor extent, this is correct for
 * re-entry into an extent that was already left — the multi-shot case.
 *
 * @param target_mark Wind-stack mark saved at capture time.
 */
void eshkol_reroot_dynamic_wind(void* target_mark);
/**
 * @brief Probe returning the highest address of the calling thread's stack.
 *
 * Returns 0 when the geometry is unknown, in which case continuations stay
 * escape-only rather than capturing a stack image.
 */
typedef uintptr_t (*eshkol_stack_base_fn)(void);
/**
 * @brief Install the thread-stack-base probe used by continuation capture.
 *
 * Stack geometry is platform-specific, so the freestanding runtime core does
 * not query it directly; the hosted runtime installs a probe at startup. With
 * no probe installed, `call/cc` keeps its escape-only behaviour.
 *
 * @param fn Probe to install, or NULL to disable stack capture.
 */
void eshkol_set_stack_base_hook(eshkol_stack_base_fn fn);

/** Restore a jump buffer after a continuation has replaced the native stack.
 * The hosted implementation must not unwind the overwritten frames and must
 * not return. Targets without such a requirement keep the default longjmp.
 */
typedef void (*eshkol_continuation_restore_fn)(void* jump_buffer, int value);
void eshkol_set_continuation_restore_hook(eshkol_continuation_restore_fn fn);
/**
 * @brief Push a new dynamic-wind frame with the given before/after thunks.
 * @param arena Arena to allocate the stack entry from.
 * @param before Thunk invoked when entering this dynamic extent.
 * @param after Thunk invoked when leaving this dynamic extent.
 * @param call_thunk Caller the runtime uses to enter @p before and @p after
 *        when a transfer of control crosses this extent.
 */
void eshkol_push_dynamic_wind(void* arena, const eshkol_tagged_value_t* before,
                              const eshkol_tagged_value_t* after,
                              eshkol_thunk_caller_t call_thunk);
/**
 * @brief Pop the innermost dynamic-wind frame without running its after-thunk.
 *
 * Used for normal (non-continuation) exit from the dynamic-wind body, where
 * the after-thunk is invoked directly by the generated code.
 */
void eshkol_pop_dynamic_wind(void);
/**
 * @brief Push a dynamic-wind frame whose exit action is a native cleanup.
 *
 * The frame has no before thunk. @p cleanup runs once with @p arg when a
 * raise or a continuation escape unwinds past the frame. On normal exit the
 * generated code pops the frame and performs the same cleanup itself.
 */
void eshkol_push_dynamic_wind_cleanup(void* arena, void (*cleanup)(void* arg), void* arg);
/**
 * @brief Run after-thunks for all dynamic-wind frames above a saved marker.
 *
 * Invoked when a continuation is called from outside the dynamic extent in
 * which it was captured, to correctly unwind (running after-thunks) or
 * rewind (running before-thunks) through intervening dynamic-wind frames.
 * @param saved_wind_mark Dynamic-wind stack marker captured with the
 *        continuation (eshkol_continuation_state_t::wind_mark).
 */
void eshkol_unwind_dynamic_wind(void* saved_wind_mark);

// ===== END FIRST-CLASS CONTINUATIONS =====

// ===== R7RS DYNAMIC PARAMETERS =====
// The by-value entry points are the stable hosted C ABI.  The pointer forms
// are provided for generated LLVM code, whose ABI passes tagged aggregates by
// address on every supported target.
void* eshkol_make_parameter(void* arena, eshkol_tagged_value_t default_val);
void eshkol_parameter_push(void* param, eshkol_tagged_value_t value);
void eshkol_parameter_pop(void* param);
eshkol_tagged_value_t eshkol_parameter_ref(void* param);
void eshkol_parameter_set(void* param, eshkol_tagged_value_t value);
void eshkol_parameter_set_converter(void* param, eshkol_tagged_value_t converter);
eshkol_tagged_value_t eshkol_parameter_converter_ref(void* param);

void* eshkol_make_parameter_ptr(void* arena, const eshkol_tagged_value_t* default_val);
void eshkol_parameter_push_ptr(void* param, const eshkol_tagged_value_t* value);
void eshkol_parameter_set_ptr(void* param, const eshkol_tagged_value_t* value);
void eshkol_parameter_set_converter_ptr(void* param,
                                        const eshkol_tagged_value_t* converter);
void eshkol_parameter_ref_ptr(void* param, eshkol_tagged_value_t* result);
void eshkol_parameter_converter_ref_ptr(void* param,
                                        eshkol_tagged_value_t* result);

// ===== END R7RS DYNAMIC PARAMETERS =====

/**
 * @brief Initialize process/thread stack sizing for deep recursion support.
 *
 * Should be called early in program startup (before deep recursive Scheme
 * code runs) to raise the OS thread/process stack limit so that
 * non-tail-recursive Scheme programs have adequate headroom before
 * overflowing the native stack.
 */
void eshkol_init_stack_size(void);

/**
 * @brief Per-call native-stack headroom check emitted at user function entry.
 *
 * ESH-0101 / SW-81. Plain (non-tail) user recursion used to run the native
 * stack into its guard page and die with a bare SIGILL/SIGSEGV and no
 * message: the frame-counting guard eshkol_check_recursion_depth() covers
 * only the paths codegen wraps, and no mechanism at all watched the real
 * resource — the bytes left on this thread's stack.
 *
 * This is that mechanism. It is stateless (no push/pop pairing, so it does
 * not interfere with tail-call optimization): it compares the current stack
 * pointer against a per-thread floor computed once, lazily, from the
 * thread's real stack bounds, and if the frame about to run would sit below
 * that floor it prints a stack-overflow diagnostic naming ESHKOL_STACK_SIZE
 * and terminates with ESHKOL_EXIT_LIMIT_STACK (121).
 *
 * The floor keeps a reserve (see kEshkolStackGuardMargin in
 * lib/core/runtime_stack_hosted.cpp) below it, so the diagnostic itself has
 * room to run. If the thread's bounds cannot be determined the guard
 * disables itself for that thread and the fatal-signal handler installed by
 * eshkol_runtime_init_signals() remains the backstop.
 */
void eshkol_stack_guard_check(void);

/**
 * @brief Usable stack bytes remaining for the calling thread, or 0 if the
 *        thread's stack bounds could not be determined.
 *
 * Diagnostic accessor for tests and tooling; also forces the lazy
 * per-thread initialization that eshkol_stack_guard_check() performs.
 */
uint64_t eshkol_stack_guard_headroom(void);

/**
 * @brief Test whether a POSIX fault address lies in this thread's stack guard.
 *
 * Signal-handler-only backstop for SIGSEGV/SIGBUS. The implementation reads
 * latched thread-local bounds and performs no allocation, locking, or I/O.
 */
bool eshkol_stack_guard_fault_in_region(const void* fault_address);

// ===== LAMBDA REGISTRY FOR HOMOICONICITY =====
// Runtime table mapping function pointers to their S-expression representations
// This enables full homoiconicity: (display (list double)) shows the lambda source

/**
 * @brief One entry mapping a compiled function pointer to its source form.
 */
typedef struct eshkol_lambda_entry {
    uint64_t func_ptr;      // Function pointer as uint64
    uint64_t sexpr_ptr;     // Pointer to S-expression cons cell (0 if none)
    const char* name;       // Function name for debugging (may be NULL)
} eshkol_lambda_entry_t;

/**
 * @brief Growable table of eshkol_lambda_entry_t used for homoiconicity.
 */
typedef struct eshkol_lambda_registry {
    eshkol_lambda_entry_t* entries;
    size_t count;
    size_t capacity;
} eshkol_lambda_registry_t;

// Global lambda registry (defined in arena_memory.cpp)
extern eshkol_lambda_registry_t* g_lambda_registry;

// Lambda registry API
/**
 * @brief Initialize the global lambda registry (allocate backing storage).
 *
 * Must be called once during runtime startup before any
 * eshkol_lambda_registry_add() calls.
 */
void eshkol_lambda_registry_init(void);
/**
 * @brief Free the global lambda registry's backing storage.
 */
void eshkol_lambda_registry_destroy(void);
/**
 * @brief Register a compiled function pointer's S-expression source and name.
 * @param func_ptr Compiled function pointer, as a uint64.
 * @param sexpr_ptr Pointer to the cons-cell S-expression representation (0 if none).
 * @param name Function name for debugging/display (may be NULL for anonymous lambdas).
 */
void eshkol_lambda_registry_add(uint64_t func_ptr, uint64_t sexpr_ptr, const char* name);
/**
 * @brief Look up the S-expression pointer registered for a function pointer.
 * @param func_ptr Compiled function pointer to look up.
 * @return The registered sexpr_ptr, or 0 if @p func_ptr is not registered.
 */
uint64_t eshkol_lambda_registry_lookup(uint64_t func_ptr);

// ===== END LAMBDA REGISTRY =====

// ===== UNIFIED DISPLAY SYSTEM =====
// Single source of truth for displaying all Eshkol values

// Forward declaration for tagged cons cell
struct arena_tagged_cons_cell;

/**
 * @brief Options controlling how eshkol_display_value_opts() renders a value.
 */
typedef struct eshkol_display_opts {
    int max_depth;          // Explicit elision depth; 0 (the default) prints
                            // a value as deep as it goes. Nesting is carried
                            // on the printer's own work stack, so depth costs
                            // memory rather than native stack.
    int current_depth;      // Unused: the printer carries each item's depth
                            // on its own work stack (kept for layout)
    uint8_t quote_strings;  // Quote strings with "" (true for 'write', false for 'display')
    uint8_t show_types;     // Debug: show type tags
    void* output;           // Output stream (FILE*, default: stdout)
} eshkol_display_opts_t;

/**
 * @brief Construct the default eshkol_display_opts_t (display semantics, stdout).
 * @return Options with no elision depth, unquoted strings, no type tags, output=stdout.
 */
static inline eshkol_display_opts_t eshkol_display_default_opts(void) {
    eshkol_display_opts_t opts;
    opts.max_depth = 0;
    opts.current_depth = 0;
    opts.quote_strings = 0;
    opts.show_types = 0;
    opts.output = 0;  // NULL means stdout
    return opts;
}

// R7RS flonum external representation (+inf.0 / -inf.0 / +nan.0). Single
// source of truth shared by display/write/number->string/logic printing.
// Defined in runtime_display_hosted.cpp.
/**
 * @brief Format a double using Eshkol's R7RS flonum external representation.
 * @param buf Destination buffer.
 * @param n Size of @p buf in bytes.
 * @param v Value to format.
 * @return Number of characters that would be written (as with snprintf),
 *         not counting the terminating NUL; truncated to fit @p n.
 */
int  eshkol_format_double(char* buf, size_t n, double v);
/**
 * @brief Print a double to a FILE* using Eshkol's flonum external representation.
 * @param file Destination stream, as a `FILE*` cast to `void*`.
 * @param v Value to print.
 */
void eshkol_fprint_double(void* file, double v);

// Main display functions (implemented in arena_memory.cpp)
/**
 * @brief Display a tagged value to stdout using default options ('display' semantics).
 * @param value Value to display.
 */
void eshkol_display_value(const eshkol_tagged_value_t* value);
/**
 * @brief Display a tagged value to stdout with caller-specified options.
 * @param value Value to display.
 * @param opts Display options (depth limit, quoting, type-tag debug output, output stream).
 */
void eshkol_display_value_opts(const eshkol_tagged_value_t* value, eshkol_display_opts_t* opts);
void eshkol_write_value(const eshkol_tagged_value_t* value);  // Scheme 'write' semantics
/**
 * @brief Write a tagged value (R7RS `write` semantics: strings/chars quoted) to a port.
 * @param value Value to write.
 * @param port Destination port, as a runtime port pointer cast to `void*`.
 */
void eshkol_write_value_to_port(const eshkol_tagged_value_t* value, void* port);
/**
 * @brief Display a tagged value (R7RS `display` semantics: strings/chars unquoted) to a port.
 * @param value Value to display.
 * @param port Destination port, as a runtime port pointer cast to `void*`.
 */
void eshkol_display_value_to_port(const eshkol_tagged_value_t* value, void* port);

// ─── R7RS current-{input,output,error}-port parameter cells ───────────────
// `display`/`write`/`newline` (no explicit port arg) and the codegen for
// `(current-output-port)` consult these. `(parameterize ((current-output-port
// p)) …)` invokes the setters via the Scheme-level closure that wraps the
// FILE* extracted from the port tagged value.
/** @brief Get the current-output-port's underlying `FILE*` (as `void*`). */
void* eshkol_runtime_current_output_fp(void);
/** @brief Get the current-input-port's underlying `FILE*` (as `void*`). */
void* eshkol_runtime_current_input_fp(void);
/** @brief Get the current-error-port's underlying `FILE*` (as `void*`). */
void* eshkol_runtime_current_error_fp(void);
/**
 * @brief Set the current-output-port's underlying `FILE*`.
 * @param fp New `FILE*`, as `void*`; invoked by `parameterize` on `current-output-port`.
 */
void  eshkol_runtime_set_current_output_fp(void* fp);
/**
 * @brief Set the current-input-port's underlying `FILE*`.
 * @param fp New `FILE*`, as `void*`; invoked by `parameterize` on `current-input-port`.
 */
void  eshkol_runtime_set_current_input_fp(void* fp);
/**
 * @brief Set the current-error-port's underlying `FILE*`.
 * @param fp New `FILE*`, as `void*`; invoked by `parameterize` on `current-error-port`.
 */
void  eshkol_runtime_set_current_error_fp(void* fp);

/** Copy a NUL-terminated C buffer into a header-tagged, arena-owned string. */
void* eshkol_runtime_copy_string(void* arena, const char* source);

// Hosted FILE* port lifecycle registry. Generated code registers every file
// port when it is opened and closes it through this API, allowing the R7RS
// string-port?/input-port-open?/output-port-open? predicates to report actual
// runtime state instead of guessing from the immutable tagged-value bits.
void* eshkol_runtime_register_port(void* fp, uint8_t type_tag, int is_string);
int   eshkol_runtime_port_is_open(void* fp, uint8_t direction_flag);
int   eshkol_runtime_port_is_string(void* fp);
int   eshkol_runtime_close_port(void* fp);

// Process-global runtime helpers emitted by codegen/JIT modules.
/**
 * @brief Look up a compiled function or global's address by interned symbol name.
 * @param name Symbol name to resolve.
 * @return Address of the resolved symbol, or NULL if not found.
 */
void* eshkol_intern_symbol_lookup(const char* name);
void eshkol_string_to_symbol_cstr_out(const char* str_value, eshkol_tagged_value_t* out);
/**
 * @brief Resolve a forward-declared function reference at first call.
 *
 * Emitted by codegen at call sites of functions that may not yet be defined
 * (e.g. mutual recursion in the REPL/JIT). If @p loaded_fn_ptr is non-NULL
 * it is used directly; otherwise the runtime attempts to resolve @p name
 * and reports an error referencing it if resolution fails.
 * @param loaded_fn_ptr Already-resolved function pointer, or NULL if not yet loaded.
 * @param unresolved_stub_ptr Stub pointer to compare against/replace once resolved.
 * @param name Function name, for lookup and diagnostics.
 * @return The resolved function pointer to call.
 */
void* eshkol_check_forward_ref(void* loaded_fn_ptr,
                               void* unresolved_stub_ptr,
                               const char* name);
/**
 * @brief Raise a runtime "not a pair" error for an operation requiring a pair.
 * @param op_name Name of the operation being performed (e.g. "car", "cdr"), used in the error message.
 */
void  eshkol_raise_not_pair(const char* op_name);

/**
 * @brief Display a list (cons cell chain) as its printed representation.
 * @param cons_ptr Pointer to the head cons cell, as a uint64.
 * @param opts Display options.
 */
void eshkol_display_list(uint64_t cons_ptr, eshkol_display_opts_t* opts);

/**
 * @brief Display a raw lambda by looking up its S-expression in the lambda registry.
 * @param func_ptr Compiled function pointer, as a uint64.
 * @param opts Display options.
 */
void eshkol_display_lambda(uint64_t func_ptr, eshkol_display_opts_t* opts);

/**
 * @brief Display a closure by extracting and printing its embedded S-expression.
 * @param closure_ptr Pointer to an eshkol_closure_t, as a uint64.
 * @param opts Display options.
 */
void eshkol_display_closure(uint64_t closure_ptr, eshkol_display_opts_t* opts);

// ===== END UNIFIED DISPLAY SYSTEM =====

// ===== END COMPUTATIONAL GRAPH TYPES =====

// ===== HoTT TYPE SYSTEM =====
// Homotopy Type Theory inspired type expressions for static type checking

/**
 * @brief Kind discriminator for hott_type_expr_t.
 *
 * Selects which member of hott_type_expr_t's union is active: none for the
 * primitive types, `var_name` for HOTT_TYPE_VAR, `arrow`/`forall`/
 * `container`/`pair`/`sum`/`universe` for the corresponding compound kinds,
 * `refine` for HOTT_TYPE_REFINE, `dependent` for the dependent function
 * (HOTT_TYPE_DEPENDENT) and pair (HOTT_TYPE_SIGMA) telescopes, `app` for a
 * type-family application (HOTT_TYPE_APP) and an index operator
 * (HOTT_TYPE_INDEX_OP), and `index_value` for an integer index literal
 * (HOTT_TYPE_INDEX_LIT). HOTT_TYPE_PATH is the identity type. New kinds are
 * appended after the existing ones so the numbering of every earlier kind is
 * unchanged.
 */
typedef enum {
    HOTT_TYPE_INVALID,
    // Primitive types
    HOTT_TYPE_INTEGER,      // integer
    HOTT_TYPE_REAL,         // real (double)
    HOTT_TYPE_NUMBER,       // number (supertype of integer and real)
    HOTT_TYPE_BOOLEAN,      // boolean
    HOTT_TYPE_STRING,       // string
    HOTT_TYPE_CHAR,         // char
    HOTT_TYPE_SYMBOL,       // symbol
    HOTT_TYPE_NULL,         // null (empty list)
    HOTT_TYPE_ANY,          // any (top type)
    HOTT_TYPE_NOTHING,      // nothing (bottom type)
    // Compound types
    HOTT_TYPE_ARROW,        // (-> a b) function type
    HOTT_TYPE_PRODUCT,      // (* a b) product type
    HOTT_TYPE_SUM,          // (+ a b) sum type (either)
    HOTT_TYPE_LIST,         // (list a) list type
    HOTT_TYPE_VECTOR,       // (vector a) vector type
    HOTT_TYPE_TENSOR,       // (tensor a) tensor type (multi-dimensional array)
    HOTT_TYPE_POINTER,      // (ptr a) raw pointer type
    HOTT_TYPE_PAIR,         // (pair a b) cons pair type
    // Polymorphic types
    HOTT_TYPE_VAR,          // type variable (e.g., 'a in forall)
    HOTT_TYPE_FORALL,       // (forall (a b ...) type) universal quantification
    // Advanced types (future)
    HOTT_TYPE_DEPENDENT,    // (Pi ((x : A) ...) B) dependent function type
    HOTT_TYPE_PATH,         // path type (identity type)
    HOTT_TYPE_UNIVERSE,     // (universe n) universe level
    HOTT_TYPE_REFINE,       // (Refine base [binder] predicate): {binder : base | predicate} (ADR-0044)
    // Dependent type language (ADR-0042)
    HOTT_TYPE_SIGMA,        // (Sigma ((x : A) ...) B) dependent pair type
    HOTT_TYPE_APP,          // (F arg ...) type-family application; args are types or index terms
    HOTT_TYPE_INDEX_LIT,    // integer literal in an index position, e.g. the 3 of (vector real 3)
    HOTT_TYPE_INDEX_OP      // (+ m n), (- m n), (* m n) index arithmetic
} hott_type_kind_t;

// Forward declarations
struct hott_type_expr;
struct eshkol_ast;

/**
 * @brief Homotopy-Type-Theory-inspired static type expression.
 *
 * Represents the type of an Eshkol expression for the optional static type
 * checker: `kind` selects the active union member. Primitive kinds (e.g.
 * HOTT_TYPE_INTEGER) carry no payload; compound kinds recursively reference
 * child hott_type_expr_t nodes (arrow/forall/container/pair/sum), and
 * HOTT_TYPE_VAR carries a type-variable name. See the hott_make_*()
 * constructor functions below for the supported ways to build one.
 */
typedef struct hott_type_expr {
    hott_type_kind_t kind;
    union {
        // For type variables: the variable name
        char* var_name;

        // For arrow types: domain -> codomain
        struct {
            struct hott_type_expr** param_types;  // Array of parameter types
            uint64_t num_params;
            struct hott_type_expr* return_type;
        } arrow;

        // For forall types: quantified variables and body
        struct {
            char** type_vars;           // Array of type variable names
            uint64_t num_vars;
            struct hott_type_expr* body;
        } forall;

        // For compound single-parameter types: list, vector, tensor, ptr
        struct {
            struct hott_type_expr* element_type;
        } container;

        // For pair/product types
        struct {
            struct hott_type_expr* left;
            struct hott_type_expr* right;
        } pair;

        // For sum types
        struct {
            struct hott_type_expr* left;
            struct hott_type_expr* right;
        } sum;

        // For universe types
        struct {
            uint32_t level;  // Universe level (U0, U1, U2, ...)
        } universe;

        // For refinement types {binder : base | predicate} (ADR-0044). The
        // runtime representation is base's; the predicate is a compile-time
        // proposition discharged by the refinement checker. A NULL binder is
        // resolved by the checker (docs/reference/language/refinement-types.md).
        struct {
            struct hott_type_expr* base;
            char* binder;
            struct eshkol_ast* predicate;
        } refine;

        // For dependent function (Pi) and dependent pair (Sigma) types: a
        // telescope of named binders, each type able to mention the earlier
        // names, and a body that may mention all of them.
        struct {
            char** binder_names;                 // Binder names, num_binders entries
            struct hott_type_expr** binder_types; // Binder types (domains), num_binders entries
            uint64_t num_binders;
            struct hott_type_expr* body;         // Codomain (Pi) or second component (Sigma)
        } dependent;

        // For type-family application (HOTT_TYPE_APP) and index operators
        // (HOTT_TYPE_INDEX_OP): the family or operator name and its arguments.
        struct {
            char* head;                          // Family name ("vector", a define-type name) or operator
            struct hott_type_expr** args;        // Arguments, num_args entries
            uint64_t num_args;
        } app;

        // For HOTT_TYPE_INDEX_LIT: the literal value.
        int64_t index_value;
    };
} hott_type_expr_t;

// Helper macros for type construction
/**
 * @brief Construct a primitive hott_type_expr_t value with no payload.
 * @param kind One of the primitive hott_type_kind_t values (e.g. HOTT_TYPE_INTEGER).
 * @return A compound literal hott_type_expr_t with `kind` set and the union left zero-initialized.
 */
#define HOTT_MAKE_PRIMITIVE(kind) ((hott_type_expr_t){.kind = (kind)})

// ===== END HoTT TYPE SYSTEM =====

// ===== PATTERN MATCHING SYSTEM =====

/**
 * @brief Kind discriminator for eshkol_pattern_t, one per `match` pattern form.
 */
typedef enum {
    PATTERN_INVALID,
    PATTERN_LITERAL,      // Literal value: 42, "hello", #t
    PATTERN_VARIABLE,     // Variable binding: x, y, z
    PATTERN_WILDCARD,     // Wildcard: _
    PATTERN_CONS,         // Cons pattern: (cons car cdr)
    PATTERN_LIST,         // List pattern: (list x y z ...)
    PATTERN_PREDICATE,    // Predicate: (? pred)
    PATTERN_OR,           // Or pattern: (or p1 p2)
    PATTERN_VECTOR        // Vector pattern: #(p1 p2 ...) or (vector p1 p2 ...)
} pattern_type_t;

// Forward declarations
struct eshkol_pattern;
struct eshkol_ast;

/**
 * @brief One pattern node in a `match` expression's pattern tree.
 *
 * `type` selects the active union member, mirroring pattern_type_t's forms:
 * literals, variable bindings, wildcards, cons/list destructuring,
 * predicate guards (with optional binding), and alternation (`or`).
 */
typedef struct eshkol_pattern {
    pattern_type_t type;
    union {
        // PATTERN_LITERAL: stores the literal value
        struct {
            struct eshkol_ast *value;
            bool compare_string_contents;
        } literal;

        // PATTERN_VARIABLE: variable name to bind
        struct {
            char *name;
        } variable;

        // PATTERN_CONS: (cons car_pat cdr_pat)
        struct {
            struct eshkol_pattern *car_pattern;
            struct eshkol_pattern *cdr_pattern;
        } cons;

        // Ordered children of PATTERN_LIST and PATTERN_VECTOR
        struct {
            struct eshkol_pattern **patterns;
            uint64_t num_patterns;
        } list;

        // PATTERN_PREDICATE: (? pred-expr) or (? pred-expr name)
        // If `name` is non-null, the matched value is bound to that
        // variable in the clause body (Racket-style guard-with-binding).
        struct {
            struct eshkol_ast *predicate;
            char *binding_name;  // optional; null = no binding
        } predicate;

        // PATTERN_OR: (or pat1 pat2 ...)
        struct {
            struct eshkol_pattern **patterns;
            uint64_t num_patterns;
        } or_pat;
    };
} eshkol_pattern_t;

/**
 * @brief One `(pattern [when guard] body)` clause of a `match` expression.
 */
typedef struct eshkol_match_clause {
    eshkol_pattern_t *pattern;      // Pattern to match
    struct eshkol_ast *guard;       // Optional (when ...) guard expression
    struct eshkol_ast *body;        // Body expression
} eshkol_match_clause_t;

// ===== END PATTERN MATCHING SYSTEM =====

// ═══════════════════════════════════════════════════════════════════════════
// MACRO SYSTEM (syntax-rules)
// Implements hygienic macros via pattern matching and template substitution.
// Pattern: ((macro-name args...) template)
// Supports: literals, pattern variables, ellipsis (...), nested patterns
// ═══════════════════════════════════════════════════════════════════════════

/**
 * @brief Kind discriminator for eshkol_macro_pattern_t elements.
 */
typedef enum {
    MACRO_PAT_LITERAL,      // Literal identifier that must match exactly
    MACRO_PAT_VARIABLE,     // Pattern variable to capture value
    MACRO_PAT_ELLIPSIS,     // Ellipsis marker for repetition (...)
    MACRO_PAT_LIST,         // Nested list pattern
    MACRO_PAT_IMPROPER      // Improper list pattern (x . rest)
} macro_pattern_type_t;

// Forward declaration
struct eshkol_macro_pattern;

/**
 * @brief One element of a `syntax-rules` macro pattern.
 *
 * `type` selects the active union member: `identifier` for a literal or
 * pattern-variable name, or `list` for a nested (possibly improper)
 * sub-pattern. `followed_by_ellipsis` marks elements matched repeatedly
 * via a following `...`.
 */
typedef struct eshkol_macro_pattern {
    macro_pattern_type_t type;
    union {
        // MACRO_PAT_LITERAL / MACRO_PAT_VARIABLE
        char *identifier;

        // MACRO_PAT_LIST / MACRO_PAT_IMPROPER
        struct {
            struct eshkol_macro_pattern **elements;
            uint64_t num_elements;
            struct eshkol_macro_pattern *rest;  // For improper lists only
        } list;
    };
    uint8_t followed_by_ellipsis;  // True if this element is followed by ...
} eshkol_macro_pattern_t;

/**
 * @brief Kind discriminator for eshkol_macro_template_t elements.
 */
typedef enum {
    MACRO_TPL_LITERAL,      // Literal value (copied as-is)
    MACRO_TPL_VARIABLE,     // Pattern variable reference
    MACRO_TPL_LIST,         // List constructor
    MACRO_TPL_ELLIPSIS      // Repetition of preceding element
} macro_template_type_t;

// Forward declaration
struct eshkol_macro_template;

/**
 * @brief One element of a `syntax-rules` macro expansion template.
 *
 * `type` selects the active union member: a literal AST subtree copied
 * as-is, a reference to a captured pattern variable, or a nested list
 * constructor. `followed_by_ellipsis` marks elements expanded once per
 * capture of a preceding ellipsis pattern variable.
 */
typedef struct eshkol_macro_template {
    macro_template_type_t type;
    union {
        // MACRO_TPL_LITERAL
        struct eshkol_ast *literal;

        // MACRO_TPL_VARIABLE
        char *variable_name;

        // MACRO_TPL_LIST
        struct {
            struct eshkol_macro_template **elements;
            uint64_t num_elements;
        } list;
    };
    uint8_t followed_by_ellipsis;  // True if template element followed by ...
} eshkol_macro_template_t;

/**
 * @brief One `(pattern template)` rewrite rule of a `syntax-rules` macro.
 */
typedef struct eshkol_macro_rule {
    eshkol_macro_pattern_t *pattern;    // Pattern to match (including macro name)
    eshkol_macro_template_t *template_; // Template for expansion
} eshkol_macro_rule_t;

/**
 * @brief Full macro definition: `(define-syntax name (syntax-rules (literals...) rules...))`.
 */
typedef struct eshkol_macro_def {
    char *name;                         // Macro name
    char **literals;                    // Literal identifiers that must match exactly
    uint64_t num_literals;
    eshkol_macro_rule_t *rules;         // Array of rules
    uint64_t num_rules;
} eshkol_macro_def_t;

// ===== END MACRO SYSTEM =====

/**
 * @brief Operation/special-form tag for eshkol_ast_t's `operation` union member.
 *
 * Selects which member of eshkol_operations_t's union holds the operands
 * for a given AST node: core language forms (if/define/let/lambda/...),
 * R7RS special forms (guard, call/cc, dynamic-wind, case-lambda, ...),
 * OALR memory-management forms (with-region/owned/move/borrow/shared/
 * weak-ref), automatic-differentiation operators (derivative/gradient/
 * jacobian/hessian/taylor/...), the HoTT type-annotation forms, and the
 * neuro-symbolic consciousness-engine and differentiable-memory (DNC/SDNC)
 * primitives. New members are appended at the end of relevant groups to
 * preserve on-disk/ABI ordering where noted.
 */
typedef enum {
    ESHKOL_INVALID_OP,
    ESHKOL_COMPOSE_OP,
    ESHKOL_IF_OP,
    ESHKOL_ADD_OP,
    ESHKOL_SUB_OP,
    ESHKOL_MUL_OP,
    ESHKOL_DIV_OP,
    ESHKOL_CALL_OP,
    ESHKOL_DEFINE_OP,
    ESHKOL_SEQUENCE_OP,
    ESHKOL_EXTERN_OP,
    ESHKOL_EXTERN_VAR_OP,
    ESHKOL_LAMBDA_OP,
    ESHKOL_LET_OP,
    ESHKOL_LET_STAR_OP,  // let* - sequential bindings
    ESHKOL_LETREC_OP,    // letrec - recursive bindings (all bindings visible to all values)
    ESHKOL_LETREC_STAR_OP, // letrec* - sequential recursive bindings (R7RS: left-to-right evaluation)
    ESHKOL_AND_OP,       // short-circuit and
    ESHKOL_OR_OP,        // short-circuit or
    ESHKOL_COND_OP,      // multi-branch conditional
    ESHKOL_CASE_OP,      // case expression (switch on value)
    ESHKOL_MATCH_OP,     // pattern matching (match expr (pattern body) ...)
    ESHKOL_DO_OP,        // do loop (iteration construct)
    ESHKOL_WHEN_OP,      // when - one-armed if (execute when true)
    ESHKOL_UNLESS_OP,    // unless - negated when (execute when false)
    ESHKOL_QUOTE_OP,     // quote - literal data
    ESHKOL_QUASIQUOTE_OP,        // quasiquote (`) - template with unquotes
    ESHKOL_UNQUOTE_OP,           // unquote (,) - escape from quasiquote
    ESHKOL_UNQUOTE_SPLICING_OP,  // unquote-splicing (,@) - splice list into quasiquote
    ESHKOL_SET_OP,       // set! - variable mutation
    ESHKOL_DEFINE_TYPE_OP, // define-type - type alias definition
    ESHKOL_IMPORT_OP,    // import - load another Eshkol file (legacy string path)
    ESHKOL_REQUIRE_OP,   // require - import module by symbolic name (new module system)
    ESHKOL_PROVIDE_OP,   // provide - export symbols from module
    // Memory management operators (OALR - Ownership-Aware Lexical Regions)
    ESHKOL_WITH_REGION_OP,  // with-region - lexical region for batch allocation/free
    ESHKOL_OWNED_OP,        // owned - linear type for resources
    ESHKOL_MOVE_OP,         // move - transfer ownership
    ESHKOL_BORROW_OP,       // borrow - temporary read-only access
    ESHKOL_SHARED_OP,       // shared - reference-counted allocation
    ESHKOL_WEAK_REF_OP,     // weak-ref - weak reference (doesn't prevent cleanup)
    ESHKOL_TENSOR_OP,
    ESHKOL_DIFF_OP,
    // Automatic differentiation operators
    ESHKOL_DERIVATIVE_OP,
    ESHKOL_GRADIENT_OP,
    ESHKOL_JACOBIAN_OP,
    ESHKOL_HESSIAN_OP,
    ESHKOL_DIVERGENCE_OP,
    ESHKOL_CURL_OP,
    ESHKOL_LAPLACIAN_OP,
    ESHKOL_DIRECTIONAL_DERIV_OP,
    ESHKOL_TAYLOR_OP,           // (taylor f x k) - K+1 Taylor coefficients (ESH-0186)
    ESHKOL_DERIVATIVE_N_OP,     // (derivative-n f x k) - arbitrary-order n-th derivative (ESH-0186)
    // HoTT Type System operators
    ESHKOL_TYPE_ANNOTATION_OP,  // (: name type) - standalone type declaration
    ESHKOL_FORALL_OP,           // (forall (a b) type) - polymorphic type
    // Exception handling operators
    ESHKOL_GUARD_OP,            // (guard (var clause ...) body ...) - exception handler
    ESHKOL_RAISE_OP,            // (raise exception) - raise exception
    // Multiple return values operators
    ESHKOL_LET_VALUES_OP,       // (let-values (((vars ...) producer) ...) body)
    ESHKOL_LET_STAR_VALUES_OP,  // (let*-values (((vars ...) producer) ...) body) - sequential
    ESHKOL_VALUES_OP,           // (values v1 v2 ...) - return multiple values
    ESHKOL_CALL_WITH_VALUES_OP, // (call-with-values producer consumer)
    // Macro system operators
    ESHKOL_DEFINE_SYNTAX_OP,    // (define-syntax name (syntax-rules ...))
    ESHKOL_LET_SYNTAX_OP,      // (let-syntax ((name (syntax-rules ...)) ...) body ...)
    ESHKOL_LETREC_SYNTAX_OP,   // (letrec-syntax ((name (syntax-rules ...)) ...) body ...)
    // First-class continuations
    ESHKOL_CALL_CC_OP,         // (call/cc proc) or (call-with-current-continuation proc)
    ESHKOL_DYNAMIC_WIND_OP,    // (dynamic-wind before thunk after)
    // Neuro-symbolic consciousness engine operations
    ESHKOL_LOGIC_VAR_OP,              // ?x - create/reference logic variable
    ESHKOL_UNIFY_OP,                  // (unify t1 t2 subst) -> subst|#f
    ESHKOL_MAKE_SUBST_OP,             // (make-substitution) -> empty subst
    ESHKOL_WALK_OP,                   // (walk term subst) -> resolved term
    ESHKOL_MAKE_FACT_OP,              // (make-fact 'pred arg...) -> fact
    ESHKOL_MAKE_KB_OP,                // (make-kb) -> empty KB
    ESHKOL_KB_ASSERT_OP,              // (kb-assert! kb fact) -> void
    ESHKOL_KB_QUERY_OP,               // (kb-query kb pattern) -> list of substs
    ESHKOL_MAKE_FACTOR_GRAPH_OP,      // (make-factor-graph n-vars dims) -> fg
    ESHKOL_FG_ADD_FACTOR_OP,          // (fg-add-factor! fg vars cpt) -> void
    ESHKOL_FG_INFER_OP,               // (fg-infer! fg iterations) -> beliefs
    ESHKOL_FREE_ENERGY_OP,            // (free-energy beliefs log-joint) -> scalar
    ESHKOL_EXPECTED_FREE_ENERGY_OP,   // (efe model action-var action-state) -> scalar
    ESHKOL_MAKE_WORKSPACE_OP,         // (make-workspace dim max-modules) -> ws
    ESHKOL_WS_REGISTER_OP,            // (ws-register! ws name module) -> void
    ESHKOL_WS_STEP_OP,                // (ws-step! ws) -> broadcast-content
    ESHKOL_FG_UPDATE_CPT_OP,          // (fg-update-cpt! fg factor-idx new-cpt) -> fg
    ESHKOL_FG_OBSERVE_OP,             // (fg-observe! fg var-id observed-state) -> bool
    ESHKOL_LOGIC_VAR_PRED_OP,         // (logic-var? x) -> bool
    ESHKOL_SUBSTITUTION_PRED_OP,      // (substitution? x) -> bool
    ESHKOL_KB_PRED_OP,                // (kb? x) -> bool
    ESHKOL_FACT_PRED_OP,              // (fact? x) -> bool
    ESHKOL_FACTOR_GRAPH_PRED_OP,      // (factor-graph? x) -> bool
    ESHKOL_WORKSPACE_PRED_OP,         // (workspace? x) -> bool
    // ===== R7RS WAVE 3 SPECIAL FORMS =====
    ESHKOL_CASE_LAMBDA_OP,           // (case-lambda ((formals) body ...) ...) - transformed at parse time
    ESHKOL_DEFINE_RECORD_TYPE_OP,    // (define-record-type name ctor pred field ...) - transformed at parse time
    ESHKOL_PARAMETERIZE_OP,          // (parameterize ((param val) ...) body ...) - transformed at parse time
    ESHKOL_MAKE_PARAMETER_OP,        // (make-parameter init) - transformed at parse time
    ESHKOL_COND_EXPAND_OP,           // (cond-expand (feature body ...) ...) - transformed at parse time
    ESHKOL_INCLUDE_OP,               // (include "file" ...) - transformed at parse time
    ESHKOL_SYNTAX_ERROR_OP,          // (syntax-error "msg" datum ...) - handled at parse time
    ESHKOL_KB_QUERY_PREFIX_OP,       // (kb-query-prefix kb pattern) -> list of substs (pattern arity ≤ fact arity)
    // ===== Differentiable external memory (core.dnc) — appended to preserve ABI =====
    ESHKOL_DNC_MAKE_OP,              // (make-dnc-memory N W) -> mem opaque handle
    ESHKOL_DNC_CONTENT_ADDR_OP,     // (dnc-content-address mem key beta) -> length-N wvec
    ESHKOL_DNC_LOC_ADDR_OP,         // (dnc-loc-address addr beta N) -> length-N wvec
    ESHKOL_DNC_READ_OP,             // (dnc-read mem wvec) -> length-W row
    ESHKOL_DNC_WRITE_OP,            // (dnc-write! mem wvec erase add) -> mem
    ESHKOL_DNC_ALLOC_WEIGHTS_OP,    // (dnc-alloc-weights mem beta) -> length-N wvec
    ESHKOL_DNC_READ_GRAD_OP,        // (dnc-read-grad mem key target beta) -> (dkey . dmem)
    ESHKOL_DNC_PRED_OP,             // (dnc-memory? x) -> bool
    // ===== SDNC weight-program θ (core.sdnc) — appended to preserve ABI =====
    ESHKOL_SDNC_PROGRAM_OP,         // (sdnc-program name) -> θ opaque handle
    ESHKOL_SDNC_RUN_OP,             // (sdnc-run θ input) -> output vector
    ESHKOL_SDNC_WEIGHT_GRAD_OP,     // (sdnc-weight-grad θ input target) -> flat ∂L/∂weights
    ESHKOL_SDNC_PARAMS_OP,          // (sdnc-params θ) -> vector of flattened trainable weights
    ESHKOL_SDNC_SET_PARAMS_OP,      // (sdnc-set-params! θ vec) -> θ
    ESHKOL_SDNC_IMPROVE_OP,         // (sdnc-improve! θ data steps lr) -> θ
    ESHKOL_SDNC_PRED_OP,            // (sdnc? x) -> bool
    // Expression-level type ascription (checked cast). Appended at the end to
    // preserve the numeric value of every existing operator.
    ESHKOL_THE_OP,                  // (the type expr) - check the runtime type and return the evaluated expression
    // HoTT kernel forms (ADR-0043): (hott decl...) declares in the cubical
    // kernel; (hott-eval term) is replaced by the normal form of term, as a
    // quoted datum, before code generation. The reader datum is kept in the
    // syntax side table under the node's id (inc/eshkol/frontend/syntax_datum.h).
    ESHKOL_HOTT_OP,
} eshkol_op_t;

struct eshkol_ast;
struct eshkol_operation;

/**
 * @brief Tagged union of operands for every special form/operator kind.
 *
 * `op` (eshkol_op_t) selects which anonymous struct in the union is active;
 * each sub-struct holds the AST subtrees and scalar parameters specific to
 * that form (e.g. `if_op` holds true/false branches, `lambda_op` holds
 * parameters/body/captures, `derivative_op` holds the function/point/mode
 * for automatic differentiation). This is the payload referenced by
 * eshkol_ast_t::operation for AST nodes representing operations rather
 * than literals or variable references.
 */
typedef struct eshkol_operation {
    eshkol_op_t op;
    union {
        struct {
            struct eshkol_ast *base;
            struct eshkol_ast *ptr;
        } assign_op;
        struct {
            struct eshkol_ast *func_a;
            struct eshkol_ast *func_b;
        } compose_op;
        struct {
            struct eshkol_operation *if_true;
            struct eshkol_operation *if_false;
        } if_op;
        struct {
            struct eshkol_ast *func;
            struct eshkol_ast *variables;
            uint64_t num_vars;
        } call_op;
        struct {
            char *name;
            struct eshkol_ast *value;
            uint8_t is_function;
            struct eshkol_ast *parameters;
            uint64_t num_params;
            uint8_t is_variadic;      // True if function accepts variable arguments
            char *rest_param;         // Name of rest parameter (for variadic functions)
            uint8_t is_external;      // True if function is external (body from linked .o)
            // HoTT type annotations
            hott_type_expr_t *return_type;    // Return type annotation (NULL if not annotated)
            hott_type_expr_t **param_types;   // Array of parameter type annotations (NULL entries for unannotated)
            char *link_section;       // Optional section name for top-level symbols
            uint64_t alignment;       // Optional ABI alignment
            uint8_t has_alignment;    // True if alignment was explicitly set
            uint8_t is_used;          // Force retention through llvm.used
            uint8_t is_weak;          // Emit weak linkage
            uint8_t export_symbol;    // Force public/exported linkage for the definition
            char *export_name;        // Optional emitted symbol name
            uint8_t is_no_return;     // Function never returns normally
            uint8_t is_naked;         // Emit LLVM naked attribute (no prologue/epilogue)
            uint8_t is_interrupt;     // Interrupt service routine entry point
            uint8_t is_arch_hal;      // Quarantined HAL function permitted to emit unsafe-asm
            uint8_t is_no_alloc;      // Statically enforced zero-allocation function
            uint8_t is_fpu_safe;      // Explicit opt-in allowing FP instructions in ISR/kernel
        } define_op;
        struct {
            struct eshkol_ast *expressions;
            uint64_t num_expressions;
        } sequence_op;
        struct {
            char *name;
            char *real_name;
            char *return_type;
            struct eshkol_ast *parameters;
            uint64_t num_params;
            uint8_t is_weak;          // Imported function may be absent at link/load time
            uint8_t is_no_return;     // Imported function never returns normally
            uint8_t is_no_alloc;      // Imported function is statically declared NoAlloc/InterruptSafe
        } extern_op;
        struct {
            char *name;
            char *type;
            char *real_name;
        } extern_var_op;
	struct {
	           struct eshkol_ast *parameters;
	           uint64_t num_params;
	           struct eshkol_ast *body;
	           struct eshkol_ast *captured_vars;
	           uint64_t num_captured;
	           uint8_t is_variadic;       // True if lambda accepts variable arguments
	           char *rest_param;          // Name of rest parameter (for variadic lambdas)
	           // HoTT type annotations
	           hott_type_expr_t *return_type;    // Return type annotation (NULL if not annotated)
	           hott_type_expr_t **param_types;   // Array of parameter type annotations (NULL entries for unannotated)
	       } lambda_op;
	       struct {
	           struct eshkol_ast *bindings;      // Array of (variable value) pairs
	           uint64_t num_bindings;
	           struct eshkol_ast *body;
	           char *name;                       // Named let: loop name (NULL for regular let)
	           // HoTT type annotations for bindings
	           hott_type_expr_t **binding_types; // Array of type annotations (NULL entries for unannotated)
	       } let_op;
	       struct {
	           char *name;                       // Variable name to mutate
	           struct eshkol_ast *value;         // New value
	       } set_op;
	       struct {
	           char *name;                       // Type alias name
	           hott_type_expr_t *type_expr;      // The type expression this aliases
	           char **type_params;               // Type parameter names (for parameterized types)
	           uint64_t num_type_params;         // Number of type parameters
	           hott_type_expr_t **type_param_kinds; // Declared sort per parameter, (m : integer) or
	                                             // (a : (universe 0)); NULL array or NULL entry = undeclared
	       } define_type_op;
	       struct {
	           char *path;                       // Path to file to import
	       } import_op;
	       struct {
	           char **module_names;              // Array of symbolic module names (e.g., "data.json")
	           uint64_t num_modules;             // Number of modules to require
	           char **import_prefixes;           // Optional R7RS bare-prefix aliases per module
	           char ***import_except_names;       // Optional R7RS except lists per module
	           uint64_t *num_import_except_names; // Lengths for import_except_names entries
	           uint8_t is_load;                  // True for inline `(load ...)`, not module import
	           char ***import_only_names;         // Optional R7RS only lists per module
	           uint64_t *num_import_only_names;   // Lengths for import_only_names entries
	           char ***import_rename_from;        // Optional R7RS rename source names
	           char ***import_rename_to;          // Optional R7RS rename target names
	           uint64_t *num_import_renames;      // Lengths for rename arrays
	       } require_op;
	       struct {
	           char **export_names;              // Array of exported symbol names
	           uint64_t num_exports;             // Number of symbols to export
	           /* Non-NULL only on the marker node a lowered R7RS `define-library`
	            * appends to its body: the dotted library name (e.g. "my.math")
	            * this compilation unit establishes. A plain `(provide ...)`
	            * leaves it NULL. The frontend library registry
	            * (lib/frontend/library_registry.h) reads it so a subsequent
	            * `import` of that name resolves from the unit instead of the
	            * filesystem search path (R7RS-small 5.6.1). */
	           char *library_name;
	       } provide_op;
	       // ===== MEMORY MANAGEMENT OPERATIONS (OALR) =====
	       struct {
	           char *name;                       // Optional region name (NULL for anonymous)
	           uint64_t size_hint;               // Optional size hint in bytes (0 for default)
	           struct eshkol_ast *body;          // Body expressions to execute in region
	           uint64_t num_body_exprs;          // Number of body expressions
	       } with_region_op;
	       struct {
	           struct eshkol_ast *value;         // Value to mark as owned
	       } owned_op;
	       struct {
	           struct eshkol_ast *value;         // Value to transfer ownership of
	       } move_op;
	       struct {
	           struct eshkol_ast *value;         // Value to borrow
	           struct eshkol_ast *body;          // Body expressions during borrow
	           uint64_t num_body_exprs;          // Number of body expressions
	       } borrow_op;
	       struct {
	           struct eshkol_ast *value;         // Value to make shared (ref-counted)
	       } shared_op;
	       struct {
	           struct eshkol_ast *value;         // Shared value to create weak ref from
	       } weak_ref_op;
	       // ===== END MEMORY MANAGEMENT OPERATIONS =====
	       struct {
            struct eshkol_ast *elements;
            uint64_t *dimensions;
            uint64_t num_dimensions;
            uint64_t total_elements;
        } tensor_op;
        struct {
            struct eshkol_ast *expression;  // Expression to differentiate
            char *variable;                 // Variable to differentiate with respect to
        } diff_op;
        struct {
            struct eshkol_ast *function;    // Function to differentiate (lambda or function reference)
            struct eshkol_ast *point;       // Point to evaluate derivative at
            uint8_t mode;                   // 0=forward, 1=reverse, 2=auto (for future use)
        } derivative_op;
        struct {
            struct eshkol_ast *function;    // Function to differentiate (univariate)
            struct eshkol_ast *point;       // Point x0 to evaluate at
            struct eshkol_ast *order;       // Requested order k (may be a runtime value)
        } taylor_op;                        // shared by ESHKOL_TAYLOR_OP / ESHKOL_DERIVATIVE_N_OP
        struct {
            struct eshkol_ast *function;    // Scalar field function: ℝⁿ → ℝ
            struct eshkol_ast *point;       // Point to evaluate gradient at
        } gradient_op;
        struct {
            struct eshkol_ast *function;    // Vector field function: ℝⁿ → ℝᵐ
            struct eshkol_ast *point;       // Point to evaluate jacobian at
        } jacobian_op;
        struct {
            struct eshkol_ast *function;    // Scalar field function: ℝⁿ → ℝ
            struct eshkol_ast *point;       // Point to evaluate hessian at
        } hessian_op;
        struct {
            struct eshkol_ast *function;    // Vector field function: ℝⁿ → ℝⁿ
            struct eshkol_ast *point;       // Point to evaluate divergence at
        } divergence_op;
        struct {
            struct eshkol_ast *function;    // Vector field function: ℝ³ → ℝ³
            struct eshkol_ast *point;       // Point to evaluate curl at
        } curl_op;
        struct {
            struct eshkol_ast *function;    // Scalar field function: ℝⁿ → ℝ
            struct eshkol_ast *point;       // Point to evaluate laplacian at
        } laplacian_op;
        struct {
            struct eshkol_ast *function;    // Scalar field function: ℝⁿ → ℝ
            struct eshkol_ast *point;       // Point to evaluate directional derivative at
            struct eshkol_ast *direction;   // Direction vector
        } directional_deriv_op;
        // ===== HoTT Type System Operations =====
        struct {
            char *name;                     // Name being annotated
            hott_type_expr_t *type_expr;    // The type expression
        } type_annotation_op;
        struct {
            hott_type_expr_t *type_expr;    // Ascribed type
            struct eshkol_ast *expr;        // Operand evaluated once before its runtime type check
        } the_op;                           // (the type expr) - expression-level checked cast
        struct {
            uint8_t is_eval;                // 1: (hott-eval term); 0: (hott decl...)
        } hott_op;                          // operands: the reader datum under the node id
        struct {
            char **type_vars;               // Quantified type variable names
            uint64_t num_vars;
            hott_type_expr_t *body;         // Body type expression
        } forall_op;
        // ===== EXCEPTION HANDLING OPERATIONS =====
        struct {
            char *var_name;                 // Exception variable name (bound in clauses)
            struct eshkol_ast *clauses;     // Array of guard clauses: ((test expr ...) ...)
            uint64_t num_clauses;           // Number of clauses
            struct eshkol_ast *body;        // Body expressions to evaluate
            uint64_t num_body_exprs;        // Number of body expressions
        } guard_op;
        struct {
            struct eshkol_ast *exception;   // Exception value to raise
        } raise_op;
        // ===== END EXCEPTION HANDLING OPERATIONS =====
        // ===== MULTIPLE RETURN VALUES OPERATIONS =====
        struct {
            struct eshkol_ast *expressions; // Array of expressions to return
            uint64_t num_values;            // Number of values to return
        } values_op;
        struct {
            struct eshkol_ast *producer;    // Thunk that produces multiple values
            struct eshkol_ast *consumer;    // Function that consumes multiple values
        } call_with_values_op;
        struct {
            // Each binding is: ((var1 var2 ...) producer)
            // Stored as array of structs containing var names and producer
            char ***binding_vars;           // Array of arrays of variable names
            uint64_t *binding_var_counts;   // Count of vars per binding
            struct eshkol_ast *producers;   // Array of producer expressions
            uint64_t num_bindings;          // Number of bindings
            struct eshkol_ast *body;        // Body expression
        } let_values_op;
        // ===== END MULTIPLE RETURN VALUES OPERATIONS =====
        // ===== PATTERN MATCHING OPERATIONS =====
        struct {
            struct eshkol_ast *expr;             // Expression to match against
            eshkol_match_clause_t *clauses;      // Array of match clauses
            uint64_t num_clauses;                // Number of clauses
        } match_op;
        // ===== END PATTERN MATCHING OPERATIONS =====

        // ===== MACRO OPERATIONS =====
        struct {
            eshkol_macro_def_t *macro;           // Macro definition
        } define_syntax_op;
        struct {
            eshkol_macro_def_t **macros;         // Array of macro definitions
            uint64_t num_macros;                 // Number of macro bindings
            struct eshkol_ast *body;             // Body expression
        } let_syntax_op;
        // ===== END MACRO OPERATIONS =====
        // ===== CONTINUATION OPERATIONS =====
        struct {
            struct eshkol_ast *proc;             // Procedure to call with continuation
        } call_cc_op;
        struct {
            struct eshkol_ast *before;           // Before thunk
            struct eshkol_ast *thunk;            // Body thunk
            struct eshkol_ast *after;            // After thunk
        } dynamic_wind_op;
        // ===== END CONTINUATION OPERATIONS =====
        // ===== NEURO-SYMBOLIC CONSCIOUSNESS ENGINE OPERATIONS =====
        struct {
            uint64_t var_id;                     // Logic variable ID (global registry)
            const char *name;                    // Logic variable name (e.g., "?x")
        } logic_var_op;
        // ===== R7RS WAVE 3 OPERATIONS =====
        struct {
            // Each clause: (formals body ...)
            // formals stored as lambda_op sub-ASTs
            struct eshkol_ast *clauses;          // Array of lambda ASTs (one per clause)
            uint64_t num_clauses;                // Number of arity clauses
        } case_lambda_op;
        struct {
            // (parameterize ((param1 val1) (param2 val2) ...) body ...)
            struct eshkol_ast *params;           // Array of parameter expressions
            struct eshkol_ast *values;           // Array of value expressions
            uint64_t num_bindings;               // Number of parameter bindings
            struct eshkol_ast *body;             // Body expression
        } parameterize_op;
        // ===== END R7RS WAVE 3 OPERATIONS =====
    };
} eshkol_operations_t;

#ifdef __cplusplus
} /* extern "C" */

/**
 * @brief Birth location for AST nodes built in C++.
 *
 * Every eshkol_ast_t constructed in C++ -- a local, `new eshkol_ast_t`,
 * `new eshkol_ast_t[n]`, value-initialisation, or eshkol_ast_construct_array()
 * over raw arena memory -- starts with `line`/`column` copied from this
 * thread-local location, and with `source_file_id`/`node_id` set to 0.
 *
 * The parser, the macro expander and codegen each open an
 * EshkolAstBirthLocationScope for the form they are processing, so a node
 * synthesised while handling that form (internal-define letrec*, body
 * sequences, named-let and `do` lowering, record-type expansion, nodes built
 * by hand in codegen, ...) inherits the location of the form it was
 * generated from. A node's own stamp still overrides its birth location.
 * Outside any scope the birth location is 0/0, which means "no originating
 * form" (for example an AST rebuilt from a runtime S-expression).
 *
 * Before this, such nodes kept whatever bytes were on the stack or heap, so
 * language-coverage records and diagnostics carried nondeterministic columns.
 * Putting the rule in construction means a new construction site cannot
 * reintroduce that.
 */
struct eshkol_ast_birth_location_t {
    uint32_t line;
    uint32_t column;
};

inline thread_local eshkol_ast_birth_location_t eshkol_ast_birth_location = {0, 0};

/** RAII: nodes born while this scope is innermost inherit (line, column).
 *  A scope with line 0 keeps the enclosing birth location. Scopes nest
 *  strictly, including across the parser and codegen coroutines, which
 *  complete (and run this destructor) before resuming their awaiter. */
class EshkolAstBirthLocationScope {
public:
    EshkolAstBirthLocationScope(uint32_t line, uint32_t column) noexcept
        : saved_(eshkol_ast_birth_location) {
        if (line > 0) eshkol_ast_birth_location = {line, column};
    }
    ~EshkolAstBirthLocationScope() { eshkol_ast_birth_location = saved_; }
    EshkolAstBirthLocationScope(const EshkolAstBirthLocationScope&) = delete;
    EshkolAstBirthLocationScope& operator=(const EshkolAstBirthLocationScope&) = delete;

private:
    eshkol_ast_birth_location_t saved_;
};

#define ESHKOL_AST_BORN_AT(field) = eshkol_ast_birth_location.field
#define ESHKOL_AST_BORN_ZERO = 0

extern "C" {
#else
#define ESHKOL_AST_BORN_AT(field)
#define ESHKOL_AST_BORN_ZERO
#endif

/**
 * @brief Frontend abstract-syntax-tree node.
 *
 * The single node type used throughout parsing, macro expansion, type
 * checking, and codegen. `type` (eshkol_type_t) selects the active union
 * member: scalar literal fields (`int64_val`, `double_val`, ...), string
 * literal storage (`str_val`), a function/lambda definition
 * (`eshkol_func`), a variable reference (`variable`), a cons cell
 * (`cons_cell`), a tensor literal (`tensor_val`), or a compound operation
 * (`operation`, an eshkol_operations_t tagged by its own `op` field).
 * `inferred_hott_type` caches the type checker's result (0 = not yet
 * checked); `line`/`column` give 1-based source location for diagnostics
 * (0 = unknown). `node_id` uses the parser allocator's `eshkol_node_id_t`
 * key type, a `uint32_t` alias, so semantic side tables use the same key
 * without changing the public field width or layout.
 */
typedef struct eshkol_ast {
    eshkol_type_t type;
    union {
        void *untyped_data;
        uint8_t uint8_val;
        uint16_t uint16_val;
        uint32_t uint32_val;
        uint64_t uint64_val;
        int8_t int8_val;
        int16_t int16_val;
        int32_t int32_val;
        int64_t int64_val;
        double double_val;
        struct {
            char *ptr;
            uint64_t size;
        } str_val;
        struct {
            char *id;
            uint8_t is_lambda;
            eshkol_operations_t *func_commands;
            struct eshkol_ast *variables;
            uint64_t num_variables;
            uint64_t size;
            uint8_t is_variadic;      // True if function accepts variable arguments
            char *rest_param;         // Name of rest parameter (for variadic functions)
            // HoTT type annotations (for inline annotations like (x : int))
            hott_type_expr_t **param_types;   // Array of parameter type annotations
            hott_type_expr_t *return_type;    // Return type annotation (optional)
        } eshkol_func;
        struct {
            char *id;
            struct eshkol_ast *data;
        } variable;
        struct {
            struct eshkol_ast *car;
            struct eshkol_ast *cdr;
        } cons_cell;
        struct {
            struct eshkol_ast *elements;
            uint64_t *dimensions;
            uint64_t num_dimensions;
            uint64_t total_elements;
        } tensor_val;
        eshkol_operations_t operation;
    };
    // HoTT type system: inferred type from type checker
    // Packed format: bits 0-15 = TypeId.id, bits 16-23 = universe level, bits 24-31 = flags
    // Value 0 means "not yet type-checked"
    uint32_t inferred_hott_type;

    // Source location for error reporting
    // Initialised at construction from the birth location (see
    // EshkolAstBirthLocationScope above) in C++.
    uint32_t line ESHKOL_AST_BORN_AT(line);      // 1-based line number (0 = unknown)
    uint32_t column ESHKOL_AST_BORN_AT(column);  // 1-based column number (0 = unknown)
    /* Originating source FILE, as an id into the parser's interned table
     * (0 = unknown). See eshkol_intern_source_file/eshkol_source_file_name.
     *
     * `line`/`column` alone are not a location: the AOT driver inlines every
     * `(require …)`d module's forms into ONE flat AST array compiled as one
     * unit, so a diagnostic rendered from the ambient source context printed the
     * ENTRY file's name beside a MODULE's line number — a location that points
     * at real but unrelated source. Only top-level forms are stamped; inner
     * nodes are 0 and inherit their enclosing form's file, which is exactly
     * right because a form cannot span two files.
     *
     * Deliberately an ID and not a `const char*`: C++ construction zeroes it,
     * but a node assembled in C or over unconstructed memory may not. A
     * garbage id simply falls outside the table and reads as "unknown"; a
     * garbage pointer would be dereferenced by the diagnostic printer. */
    uint32_t source_file_id ESHKOL_AST_BORN_ZERO;

    /* Stable identity of this node in the frontend node-identity substrate
     * (ADR-0000 Stage 1; see inc/eshkol/frontend/node_identity.h).
     *
     * This is the KEY only. The payload — today a SourceSpan, and by
     * ADR-0000's end state also a BindingId (ADR-0006) and a TypedExprInfo
     * (ADR-0004) — lives in side tables keyed on this value, because
     * ADR-0008 §4.2 settles that the columns must not be fields on this
     * struct during the v1.x migration, and because the whole point of the
     * substrate is that five consumers share one table rather than each
     * growing its own field.
     *
     * ESHKOL_NODE_ID_NONE (0) means "no identity", which is what a node
     * synthesized outside the parser reads as. Like `source_file_id` this is
     * deliberately an id and not a pointer: C++ construction zeroes it, but a
     * node assembled over unconstructed memory could hold garbage, and a garbage
     * NodeId is rejected by its tag and its bound and reads as unknown —
     * never as a confident wrong location. The field uses the allocator's
     * eshkol_node_id_t alias (uint32_t), preserving the public field width
     * while keeping parser and semantic-query keys type-identical. */
    eshkol_node_id_t node_id ESHKOL_AST_BORN_ZERO;
} eshkol_ast_t;

#ifdef __cplusplus
} /* extern "C" */

/** Construct @p count value-initialised nodes in raw storage (for example an
 *  arena block) so they receive the same birth location as any other C++
 *  construction. Returns @p storage as a node pointer; null stays null. */
inline eshkol_ast_t* eshkol_ast_construct_array(void* storage, size_t count) {
    eshkol_ast_t* nodes = static_cast<eshkol_ast_t*>(storage);
    if (!nodes) return nodes;
    for (size_t i = 0; i < count; i++) {
        new (static_cast<void*>(&nodes[i])) eshkol_ast_t{};
    }
    return nodes;
}

extern "C" {
#endif

// ===== Unified AST Literal Builders =====
// These set both the AST type fields AND inferred_hott_type for consistent type tracking.
// Packed HoTT TypeId format: bits 0-15 = id, bits 16-23 = universe, bits 24-31 = flags

/**
 * @brief In-place literal-node builders for eshkol_ast_t.
 *
 * Each `eshkol_ast_make_*` function sets both the AST node's `type` tag and
 * value union member AND its `inferred_hott_type` (to the corresponding
 * BuiltinTypes constant) in one step, so literal nodes are always
 * consistently type-tagged without a separate type-checking pass. @p node
 * must already be allocated; these functions only populate its fields.
 */
static inline void eshkol_ast_make_int64(eshkol_ast_t* node, int64_t val) {
    node->type = ESHKOL_INT64;
    node->int64_val = val;
    node->inferred_hott_type = 13; // BuiltinTypes::Int64
}

static inline void eshkol_ast_make_double(eshkol_ast_t* node, double val) {
    node->type = ESHKOL_DOUBLE;
    node->double_val = val;
    node->inferred_hott_type = 16; // BuiltinTypes::Float64
}

static inline void eshkol_ast_make_bool(eshkol_ast_t* node, bool val) {
    node->type = ESHKOL_BOOL;
    node->int64_val = val ? 1 : 0;
    node->inferred_hott_type = 25; // BuiltinTypes::Boolean
}

static inline void eshkol_ast_make_char(eshkol_ast_t* node, int64_t val) {
    node->type = ESHKOL_CHAR;
    node->int64_val = val;
    node->inferred_hott_type = 22; // BuiltinTypes::Char
}

static inline void eshkol_ast_make_null(eshkol_ast_t* node) {
    node->type = ESHKOL_NULL;
    node->int64_val = 0;
    node->inferred_hott_type = 26; // BuiltinTypes::Null
}

static inline void eshkol_ast_make_string(eshkol_ast_t* node, const char* ptr, uint64_t size) {
    node->type = ESHKOL_STRING;
    node->str_val.ptr = (char*)ptr;
    node->str_val.size = size;
    node->inferred_hott_type = 21; // BuiltinTypes::String
}

static inline void eshkol_ast_make_symbol(eshkol_ast_t* node, const char* ptr, uint64_t size) {
    node->type = ESHKOL_SYMBOL;
    node->str_val.ptr = (char*)ptr;
    node->str_val.size = size;
    node->inferred_hott_type = 27; // BuiltinTypes::Symbol
}

/**
 * @brief Recursively release resources owned by an AST node (not the node itself).
 * @param ast Node to clean up; may be modified in place.
 */
void eshkol_ast_clean(eshkol_ast_t *ast);
/**
 * @brief Print a human-readable, indented dump of an AST subtree (debugging aid).
 * @param ast Root of the subtree to print.
 * @param indent Current indentation level (spaces per nesting level), 0 for the top call.
 */
void eshkol_ast_pretty_print(const eshkol_ast_t *ast, int indent);

// Symbolic differentiation AST helpers
/**
 * @brief Allocate a zero-initialized eshkol_ast_t for use in symbolic-differentiation construction.
 * @return Newly allocated AST node.
 */
eshkol_ast_t* eshkol_alloc_symbolic_ast(void);
/**
 * @brief Build a variable-reference AST node.
 * @param name Variable name.
 * @return Newly allocated AST node referencing @p name.
 */
eshkol_ast_t* eshkol_make_var_ast(const char* name);
/**
 * @brief Build an integer literal AST node.
 * @param value Integer value.
 * @return Newly allocated AST node.
 */
eshkol_ast_t* eshkol_make_int_ast(int64_t value);
/**
 * @brief Build a double literal AST node.
 * @param value Double value.
 * @return Newly allocated AST node.
 */
eshkol_ast_t* eshkol_make_double_ast(double value);
/**
 * @brief Build a binary operator call AST node, e.g. for symbolic differentiation results.
 * @param op Operator name (e.g. "+", "*").
 * @param left Left operand subtree.
 * @param right Right operand subtree.
 * @return Newly allocated AST node representing `(op left right)`.
 */
eshkol_ast_t* eshkol_make_binary_op_ast(const char* op, eshkol_ast_t* left, eshkol_ast_t* right);
/**
 * @brief Build a unary function call AST node, e.g. for symbolic differentiation results.
 * @param func Function name (e.g. "sin", "exp").
 * @param arg Argument subtree.
 * @return Newly allocated AST node representing `(func arg)`.
 */
eshkol_ast_t* eshkol_make_unary_call_ast(const char* func, eshkol_ast_t* arg);
/**
 * @brief Deep-copy an AST subtree.
 * @param ast Subtree to copy.
 * @return Newly allocated, independent copy of @p ast.
 */
eshkol_ast_t* eshkol_copy_ast(const eshkol_ast_t* ast);

// REPL display helper
/**
 * @brief Wrap a top-level expression so the REPL displays its resulting value.
 * @param expr Expression to wrap.
 * @return A new AST node that evaluates @p expr and displays its result.
 */
eshkol_ast_t* eshkol_wrap_with_display(eshkol_ast_t* expr);

// ===== HoTT Type Expression Helpers =====
// Create primitive type expressions
/**
 * @brief Constructors for the primitive (payload-free) hott_type_expr_t kinds.
 *
 * Each returns a newly allocated hott_type_expr_t with `kind` set to the
 * corresponding HOTT_TYPE_* constant (integer, real, boolean, string,
 * char, symbol, null, the `any` top type, and the `nothing` bottom type).
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_integer_type(void);
hott_type_expr_t* hott_make_real_type(void);
hott_type_expr_t* hott_make_boolean_type(void);
hott_type_expr_t* hott_make_string_type(void);
hott_type_expr_t* hott_make_char_type(void);
hott_type_expr_t* hott_make_symbol_type(void);
hott_type_expr_t* hott_make_null_type(void);
hott_type_expr_t* hott_make_any_type(void);
hott_type_expr_t* hott_make_nothing_type(void);

/**
 * @brief Construct a payload-free hott_type_expr_t of an arbitrary primitive @p kind.
 *
 * The kind-generic form of the constructors above, for callers that carry a
 * hott_type_kind_t rather than naming one at the call site — notably the
 * parser, which drives bare type-name spellings from the type system's
 * canonical registry (eshkol::hott::builtinTypeSpellings()).
 *
 * @param kind A primitive (payload-free) HOTT_TYPE_* constant.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_primitive_type(hott_type_kind_t kind);

// Create type variables
/**
 * @brief Construct a HOTT_TYPE_VAR type expression (a type variable, e.g. 'a in forall).
 * @param name Type variable name.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_type_var(const char* name);

// Create compound types
/**
 * @brief Construct a HOTT_TYPE_ARROW function type `(-> param_types... return_type)`.
 * @param param_types Array of parameter type expressions.
 * @param num_params Number of entries in @p param_types.
 * @param return_type Return type expression.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_arrow_type(hott_type_expr_t** param_types, uint64_t num_params, hott_type_expr_t* return_type);
/**
 * @brief Construct a HOTT_TYPE_LIST type expression `(list element_type)`.
 * @param element_type Element type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_list_type(hott_type_expr_t* element_type);
/**
 * @brief Construct a HOTT_TYPE_VECTOR type expression `(vector element_type)`.
 * @param element_type Element type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_vector_type(hott_type_expr_t* element_type);
/**
 * @brief Construct a HOTT_TYPE_TENSOR type expression `(tensor element_type)`.
 * @param element_type Element type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_tensor_type(hott_type_expr_t* element_type);
/**
 * @brief Construct a HOTT_TYPE_POINTER type expression `(ptr element_type)`.
 * @param element_type Pointee type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_pointer_type(hott_type_expr_t* element_type);
/**
 * @brief Construct a HOTT_TYPE_PAIR type expression `(pair left right)` (cons cell type).
 * @param left Car type.
 * @param right Cdr type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_pair_type(hott_type_expr_t* left, hott_type_expr_t* right);
/**
 * @brief Construct a HOTT_TYPE_PRODUCT type expression `(* left right)`.
 * @param left Left component type.
 * @param right Right component type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_product_type(hott_type_expr_t* left, hott_type_expr_t* right);
/**
 * @brief Construct a HOTT_TYPE_SUM type expression `(+ left right)` (either type).
 * @param left Left alternative type.
 * @param right Right alternative type.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_sum_type(hott_type_expr_t* left, hott_type_expr_t* right);
/**
 * @brief Construct a HOTT_TYPE_FORALL type expression `(forall (type_vars...) body)`.
 * @param type_vars Array of quantified type-variable names.
 * @param num_vars Number of entries in @p type_vars.
 * @param body Body type expression under the quantifier.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_forall_type(char** type_vars, uint64_t num_vars, hott_type_expr_t* body);
/**
 * @brief Construct a dependent telescope type: HOTT_TYPE_DEPENDENT `(Pi ((x : A) ...) B)`
 *        or HOTT_TYPE_SIGMA `(Sigma ((x : A) ...) B)`.
 * @param kind HOTT_TYPE_DEPENDENT or HOTT_TYPE_SIGMA.
 * @param names Binder names (copied).
 * @param types Binder types (deep-copied).
 * @param num_binders Number of binders.
 * @param body Codomain or second component (deep-copied).
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_dependent_type(hott_type_kind_t kind, char** names,
                                           hott_type_expr_t** types, uint64_t num_binders,
                                           hott_type_expr_t* body);
/**
 * @brief Construct HOTT_TYPE_APP `(head arg ...)` or HOTT_TYPE_INDEX_OP `(op arg ...)`.
 * @param kind HOTT_TYPE_APP or HOTT_TYPE_INDEX_OP.
 * @param head Family or operator name (copied).
 * @param args Arguments (deep-copied).
 * @param num_args Number of arguments.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_app_type(hott_type_kind_t kind, const char* head,
                                     hott_type_expr_t** args, uint64_t num_args);
/**
 * @brief Construct HOTT_TYPE_INDEX_LIT, an integer literal in an index position.
 * @param value The literal.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_index_literal(int64_t value);
/**
 * @brief Construct HOTT_TYPE_UNIVERSE `(universe level)`.
 * @param level Universe level.
 * @return Newly allocated type expression.
 */
hott_type_expr_t* hott_make_universe_type(uint32_t level);

// Copy and free type expressions
/**
 * @brief Deep-copy a type expression.
 * @param type Type expression to copy.
 * @return Newly allocated, independent copy.
 */
hott_type_expr_t* hott_copy_type_expr(const hott_type_expr_t* type);

/**
 * @brief Construct a HOTT_TYPE_REFINE type expression `(Refine base [binder] predicate)`.
 *
 * Takes ownership of @p base and @p predicate (both arena-owned trees);
 * copies @p binder, which may be NULL.
 */
hott_type_expr_t* hott_make_refine_type(hott_type_expr_t* base, const char* binder,
                                        struct eshkol_ast* predicate);
/**
 * @brief Recursively free a type expression and its owned children.
 * @param type Type expression to free (may be NULL, a no-op).
 */
void hott_free_type_expr(hott_type_expr_t* type);

// Type expression to string (for display/error messages)
/**
 * @brief Render a type expression as a human-readable string, for display/error messages.
 * @param type Type expression to render.
 * @return Newly allocated, NUL-terminated string; caller owns and must free it.
 */
char* hott_type_to_string(const hott_type_expr_t* type);

// ===== Inferred HoTT Type Helpers =====
// Pack/unpack TypeId to/from uint32_t for AST storage
// Format: bits 0-15 = id, bits 16-23 = universe, bits 24-31 = flags

/**
 * @brief Pack a TypeId into the uint32_t format stored in eshkol_ast_t::inferred_hott_type.
 * @param id Type identifier (bits 0-15).
 * @param universe Universe level (bits 16-23).
 * @param flags Type flags (bits 24-31).
 * @return The packed uint32_t value.
 */
static inline uint32_t hott_pack_type_id(uint16_t id, uint8_t universe, uint8_t flags) {
    return (uint32_t)id | ((uint32_t)universe << 16) | ((uint32_t)flags << 24);
}

/**
 * @brief Extract the type identifier from a packed HoTT TypeId.
 * @param packed Value produced by hott_pack_type_id() (or eshkol_ast_t::inferred_hott_type).
 * @return The id component (bits 0-15).
 */
static inline uint16_t hott_unpack_type_id(uint32_t packed) {
    return (uint16_t)(packed & 0xFFFF);
}

/**
 * @brief Extract the universe level from a packed HoTT TypeId.
 * @param packed Value produced by hott_pack_type_id().
 * @return The universe component (bits 16-23).
 */
static inline uint8_t hott_unpack_universe(uint32_t packed) {
    return (uint8_t)((packed >> 16) & 0xFF);
}

/**
 * @brief Extract the flags byte from a packed HoTT TypeId.
 * @param packed Value produced by hott_pack_type_id().
 * @return The flags component (bits 24-31).
 */
static inline uint8_t hott_unpack_flags(uint32_t packed) {
    return (uint8_t)((packed >> 24) & 0xFF);
}

/**
 * @brief Check whether a packed HoTT TypeId represents "already type-checked".
 * @param packed Value to test (e.g. eshkol_ast_t::inferred_hott_type).
 * @return Nonzero if @p packed is non-zero (a type has been assigned), zero if unset.
 */
static inline int hott_type_is_set(uint32_t packed) {
    return packed != 0;
}

#ifdef __cplusplus
};

/**
 * @brief Parse the next top-level S-expression from an open file stream.
 * @param in_file Input file stream positioned at the next form to parse.
 * @return The parsed AST node (type ESHKOL_INVALID or similar sentinel at end of input,
 *         per the parser's end-of-stream convention).
 */
eshkol_ast_t eshkol_parse_next_ast(std::ifstream &in_file);

/**
 * @brief Parse the next top-level S-expression from any input stream.
 *
 * Generalizes eshkol_parse_next_ast() to any std::istream (e.g.
 * std::istringstream), which the stdlib loader uses to parse
 * in-memory/embedded source text.
 * @param in_stream Input stream positioned at the next form to parse.
 * @return The parsed AST node.
 */
eshkol_ast_t eshkol_parse_next_ast_from_stream(std::istream &in_stream);

// Reset cumulative file line/column counter — call before parsing a new file
// so the next eshkol_parse_next_ast call starts at file line 1, column 1.
/**
 * @brief Reset the parser's cumulative line/column counter to line 1, column 1.
 *
 * Call before parsing a new file so that source-location tracking in
 * subsequent eshkol_parse_next_ast() calls starts fresh instead of
 * continuing to accumulate from a previously parsed file/stream.
 */
extern "C" void eshkol_reset_parse_line_counter(void);
/** Set/query the diagnostic and coverage source name for the current parser thread. */
extern "C" void eshkol_set_parse_source_context(const char* source_name);
extern "C" const char* eshkol_get_parse_source_context(void);

/**
 * @brief Intern a source file path, returning its stable id (never 0).
 *
 * The table lives for the process and its entries are never reallocated away,
 * so an id is safe to store in an AST node and resolve much later — after the
 * loader's own path strings have gone out of scope.
 *
 * Each entry keeps two spellings (ADR-0021): the DISPLAY path, normalized by
 * inc/eshkol/frontend/source_paths.h and used by everything that records or
 * embeds a location, and the HOST path as given, used only to read the file.
 * @param path File path to intern; NULL or empty returns 0 ("unknown").
 * @return A nonzero id, or 0 when @p path is NULL/empty.
 */
extern "C" uint32_t eshkol_intern_source_file(const char* path);

/**
 * @brief Resolve an interned source-file id to its DISPLAY path.
 *
 * This is the spelling that may be printed in a diagnostic or embedded in a
 * generated object: repository-relative, module-relative, or a bare file name
 * — never an absolute host path.
 * @param id Id previously returned by eshkol_intern_source_file().
 * @return The display path, or NULL when @p id is 0 or not a live id (which is
 *         how an unset/garbage eshkol_ast_t::source_file_id reads as unknown).
 */
extern "C" const char* eshkol_source_file_name(uint32_t id);

/**
 * @brief Resolve an interned source-file id to the HOST path it was read from.
 *
 * For opening the file (the caret line under a diagnostic). Never record or
 * embed this: it names the build machine's directory layout.
 * @param id Id previously returned by eshkol_intern_source_file().
 * @return The host path, or NULL when @p id is 0 or not a live id.
 */
extern "C" const char* eshkol_source_file_host_path(uint32_t id);
/** Reset/query the current thread's cumulative parser error state. */
extern "C" void eshkol_reset_parse_errors(void);
extern "C" int eshkol_parse_had_error(void);

#endif

#endif
