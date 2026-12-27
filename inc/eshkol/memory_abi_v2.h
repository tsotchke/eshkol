/**
 * @file memory_abi_v2.h
 * @brief OALR object/layout ABI v2 — type definitions and layout pinning (ADR-0001 §3).
 *
 * ADR-0000 Stage 4 / ADR-0012 Stage 6 (v1.4.1-ABI) lands the OALR memory-ABI
 * break: the 8-byte ::eshkol_object_header_t grows to a 32-byte header that
 * carries an exact layout descriptor id, a stable object identity, and the
 * object's residence (home).
 *
 * This header:
 *  - *defines* the v2 header and the layout-descriptor record exactly as
 *    ADR-0001 §3 specifies them;
 *  - *pins both* layouts with static assertions (v1 = 8 bytes, v2 = 32
 *    bytes with the field offsets the deep-walk evacuators depend on), so a
 *    later migration cannot silently move a field;
 *  - exposes which ABI the current build actually uses
 *    (::ESHKOL_MEMORY_ABI_ACTIVE / ::eshkol_memory_abi_active()).
 *
 * Selecting v2 is **ON by default** (`-DESHKOL_MEMORY_ABI_V2=ON` at configure
 * time defines `ESHKOL_MEMORY_ABI_V2_ENABLED=1`). Pass
 * `-DESHKOL_MEMORY_ABI_V2=OFF` for the ADR-0012 rollback build (8-byte v1
 * header). See docs/design/adr/0012-object-abi-staged-migration.md.
 *
 * Naming: `ESHKOL_MEMORY_ABI_V2` is the ABI *version number* (value 2), as
 * written in ADR-0001. `ESHKOL_MEMORY_ABI_V2_ENABLED` is the build switch.
 * They are deliberately different spellings so that testing for the switch
 * can never be confused with testing for the version constant.
 */
#ifndef ESHKOL_MEMORY_ABI_V2_H
#define ESHKOL_MEMORY_ABI_V2_H

#include <stdint.h>
#include <stddef.h>

/* Not standalone: this header pins the ABI v1 layout next to the v2 one, so it
 * needs eshkol_object_header_t and ESHKOL_STATIC_ASSERT to already be in scope.
 * eshkol/eshkol.h includes it at exactly the right point. */
#ifndef ESHKOL_STATIC_ASSERT
#error "include <eshkol/eshkol.h> instead of <eshkol/memory_abi_v2.h> directly"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ─────────────────────────────────────────────────────────────────────────
 * ABI version constants
 * ───────────────────────────────────────────────────────────────────────── */

/** Object ABI v1: the shipped 8-byte ::eshkol_object_header_t. */
#define ESHKOL_MEMORY_ABI_V1 1u

/** Object ABI v2: the 32-byte ::eshkol_object_header_v2_t (ADR-0001 §3). */
#define ESHKOL_MEMORY_ABI_V2 2u

#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
/** ABI version this translation unit was compiled against. */
#define ESHKOL_MEMORY_ABI_ACTIVE ESHKOL_MEMORY_ABI_V2
#else
#define ESHKOL_MEMORY_ABI_ACTIVE ESHKOL_MEMORY_ABI_V1
#endif

/* `alignas` is a keyword in C++ and (since C11) a macro in <stdalign.h>. */
#ifdef __cplusplus
#define ESHKOL_ABI_ALIGNAS(n) alignas(n)
#else
#define ESHKOL_ABI_ALIGNAS(n) _Alignas(n)
#endif

/* ─────────────────────────────────────────────────────────────────────────
 * Residence (opaque in Phase A)
 * ───────────────────────────────────────────────────────────────────────── */

/**
 * @brief The reclaimable memory domain an object lives in (ADR-0001 §2).
 *
 * Opaque here: Phase A only needs the header to be able to *name* a home, so
 * that `eq?` identity and cross-thread residence queries become O(1) instead
 * of a scan of one thread's arena block lists. The concrete definition
 * (epoch, state, owner thread, retired-epoch ring) lands with the memctx work
 * in Phase B.
 */
typedef struct eshkol_residence eshkol_residence_t;

/* ─────────────────────────────────────────────────────────────────────────
 * Object header, ABI v2
 * ───────────────────────────────────────────────────────────────────────── */

/**
 * @brief 32-byte object header (ADR-0001 §3), payload 16-byte aligned.
 *
 * Field-by-field rationale, versus the v1 header:
 *  - `payload_size` — unchanged in meaning from v1 `size` (bytes, excluding
 *    the header).
 *  - `layout_id`    — NEW. Index into the layout-descriptor registry. This is
 *    the field the deep-walk evacuator needs: "unknown means leaf" is
 *    forbidden under v2, so every pointer-bearing allocation names an exact
 *    tracer/finalizer instead of being guessed at by the
 *    integer-looks-like-an-arena-address heuristic in runtime_regions.cpp.
 *  - `subtype`,`flags` — unchanged in meaning from v1.
 *  - `object_id`    — NEW. Stable identity across evacuation/resident copies,
 *    so `eq?` survives a region exit that moved the object. Never reused
 *    while an object is live. Pointer address stays the fast path when the
 *    two objects' `home` and epoch match.
 *  - `home`         — NEW. O(1), cross-thread-safe residence query.
 *  - `aux`          — reserved; MUST be zero in ABI v2.
 *
 * v1's `ref_count` has no v2 counterpart: refcounting is subsumed by
 * residence ownership plus the transfer-capsule protocol (ADR-0001 §5).
 */
typedef struct eshkol_object_header_v2 {
    /* The alignment sits on the first member rather than on the struct tag:
     * `_Alignas` is a declaration specifier in C and may not appear after
     * `struct`, so the C++-only `struct alignas(16) X {}` spelling in ADR-0001
     * does not compile in the C translation units that include this header.
     * Raising the first member's alignment raises the struct's, which is what
     * the ADR's `alignas(16)` means. */
    ESHKOL_ABI_ALIGNAS(16)
    uint32_t           payload_size;  /**< Payload bytes, excluding this header. */
    uint16_t           layout_id;     /**< Exact tracer/finalizer descriptor id. */
    uint8_t            subtype;       /**< Same subtype space as ABI v1. */
    uint8_t            flags;         /**< Same object flag bits as ABI v1. */
    uint64_t           object_id;     /**< Stable identity; never reused while live. */
    eshkol_residence_t *home;         /**< Owning residence; O(1) residence query. */
    uint64_t           aux;           /**< Reserved; zero in ABI v2. */
} eshkol_object_header_v2_t;

/* ─────────────────────────────────────────────────────────────────────────
 * Layout descriptors
 * ───────────────────────────────────────────────────────────────────────── */

/** @brief Callback invoked once per traced tagged slot of an object. */
typedef void (*eshkol_visit_slot_fn)(struct eshkol_tagged_value *slot, void *ctx);

/** @brief Exact tracer for one layout: visits every pointer-bearing slot. */
typedef int (*eshkol_trace_fn)(void *payload, eshkol_visit_slot_fn visit, void *ctx);

/** @brief Optional finalizer for one layout (external resources only). */
typedef void (*eshkol_finalize_fn)(void *payload);

/** @brief Layout descriptor flag bits (ADR-0001 §3). */
typedef enum {
    ESHKOL_LAYOUT_FLAG_NONE     = 0u,
    ESHKOL_LAYOUT_FLAG_LEAF     = 1u << 0, /**< Carries no traceable pointers. */
    ESHKOL_LAYOUT_FLAG_MUTABLE  = 1u << 1, /**< Slots may be stored into after creation. */
    ESHKOL_LAYOUT_FLAG_EXTERNAL = 1u << 2, /**< Wraps an OS/foreign resource handle. */
    ESHKOL_LAYOUT_FLAG_PINNED   = 1u << 3  /**< Must not be moved by evacuation. */
} eshkol_layout_flag_t;

/**
 * @brief One registered object layout.
 *
 * ADR-0001 §3: "every pointer-bearing layout registers a descriptor or
 * startup fails". Conses, vectors/records, multiple values,
 * closures/environments, hash backing arrays, exceptions, tensors, promises,
 * substitutions, knowledge bases, factor graphs, workspaces, DNC/SDNC, Taylor
 * values, parameters and continuations each get one.
 */
typedef struct eshkol_layout_desc {
    uint16_t           layout_id;  /**< Matches eshkol_object_header_v2::layout_id. */
    uint16_t           flags;      /**< Bitwise OR of ::eshkol_layout_flag_t. */
    uint32_t           min_size;   /**< Smallest legal payload for this layout. */
    eshkol_trace_fn    trace;      /**< Exact tracer; NULL only when LEAF. */
    eshkol_finalize_fn finalize;   /**< Finalizer, or NULL. */
} eshkol_layout_desc_t;

/** @brief Reserved layout id meaning "not yet assigned" — never registrable. */
#define ESHKOL_LAYOUT_ID_INVALID ((uint16_t)0)

/* ─────────────────────────────────────────────────────────────────────────
 * Layout pinning
 *
 * Both ABIs are pinned unconditionally, in every build, whichever one is
 * selected. A migration PR that moves a field or changes a size fails to
 * compile rather than silently producing objects the other half of the
 * toolchain (stdlib bitcode, JIT modules, AOT objects) cannot read.
 * ───────────────────────────────────────────────────────────────────────── */

ESHKOL_STATIC_ASSERT(sizeof(eshkol_object_header_t) == 8,
                     "ABI v1 object header must remain 8 bytes");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_t, subtype) == 0,
                     "ABI v1: subtype must stay at offset 0");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_t, flags) == 1,
                     "ABI v1: flags must stay at offset 1");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_t, size) == 4,
                     "ABI v1: size must stay at offset 4");

ESHKOL_STATIC_ASSERT(sizeof(eshkol_object_header_v2_t) == 32,
                     "ABI v2 object header must be exactly 32 bytes (ADR-0001 SS3)");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, payload_size) == 0,
                     "ABI v2: payload_size at offset 0");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, layout_id) == 4,
                     "ABI v2: layout_id at offset 4");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, subtype) == 6,
                     "ABI v2: subtype at offset 6");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, flags) == 7,
                     "ABI v2: flags at offset 7");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, object_id) == 8,
                     "ABI v2: object_id at offset 8");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, home) == 16,
                     "ABI v2: home at offset 16");
ESHKOL_STATIC_ASSERT(offsetof(eshkol_object_header_v2_t, aux) == 24,
                     "ABI v2: aux at offset 24");
/* The payload begins immediately after the header, so a 32-byte header whose
 * own alignment is 16 keeps every payload 16-byte aligned — which is what the
 * 16-byte eshkol_tagged_value_t ABI requires of every slot it lands in. */
ESHKOL_STATIC_ASSERT(sizeof(eshkol_object_header_v2_t) % 16 == 0,
                     "ABI v2 header size must keep the payload 16-byte aligned");

/* ─────────────────────────────────────────────────────────────────────────
 * Active-ABI selection
 * ───────────────────────────────────────────────────────────────────────── */

#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
/** @brief The object header layout this build actually allocates. */
typedef eshkol_object_header_v2_t eshkol_object_header_active_t;
#else
typedef eshkol_object_header_t eshkol_object_header_active_t;
#endif

/** @brief Size in bytes of the header prefix this build actually allocates. */
#define ESHKOL_OBJECT_HEADER_SIZE (sizeof(eshkol_object_header_active_t))

/** @brief Payload alignment this build's allocator must guarantee. */
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
#define ESHKOL_OBJECT_PAYLOAD_ALIGN ((size_t)16)
#else
#define ESHKOL_OBJECT_PAYLOAD_ALIGN ((size_t)8)
#endif

/**
 * @brief Report the object ABI version the *runtime library* was built with.
 *
 * The compile-time ::ESHKOL_MEMORY_ABI_ACTIVE describes the translation unit
 * asking the question; this function describes the runtime it is linked
 * against. AOT objects, JIT modules, precompiled stdlib bitcode and the
 * runtime must all agree, so the migration's first job in Phase B is to make
 * a mismatch a hard startup error rather than a silent miscompile. Phase A
 * only makes the two observable so a test can compare them.
 *
 * @return ::ESHKOL_MEMORY_ABI_V1 or ::ESHKOL_MEMORY_ABI_V2.
 */
uint32_t eshkol_memory_abi_active(void);

/* ─────────────────────────────────────────────────────────────────────────
 * Layout-descriptor registry (ADR-0001 §3, ADR-0012 Stage 6)
 * ───────────────────────────────────────────────────────────────────────── */

/** Maximum number of registered layout descriptors (ids 1..ESHKOL_LAYOUT_MAX-1). */
#define ESHKOL_LAYOUT_MAX 256u

/** Canonical builtin layout IDs covering every ADR-0001 §3 heap/callable kind. */
typedef enum {
    ESHKOL_LAYOUT_CONS           = 1u,
    ESHKOL_LAYOUT_STRING         = 2u,
    ESHKOL_LAYOUT_VECTOR         = 3u,
    ESHKOL_LAYOUT_TENSOR         = 4u,
    ESHKOL_LAYOUT_MULTI_VALUE    = 5u,
    ESHKOL_LAYOUT_HASH           = 6u,
    ESHKOL_LAYOUT_EXCEPTION      = 7u,
    ESHKOL_LAYOUT_RECORD         = 8u,
    ESHKOL_LAYOUT_BYTEVECTOR     = 9u,
    ESHKOL_LAYOUT_PORT           = 10u,
    ESHKOL_LAYOUT_SYMBOL         = 11u,
    ESHKOL_LAYOUT_BIGNUM         = 12u,
    ESHKOL_LAYOUT_SUBSTITUTION   = 13u,
    ESHKOL_LAYOUT_FACT           = 14u,
    ESHKOL_LAYOUT_RULE           = 15u,
    ESHKOL_LAYOUT_KNOWLEDGE_BASE = 16u,
    ESHKOL_LAYOUT_FACTOR_GRAPH   = 17u,
    ESHKOL_LAYOUT_WORKSPACE      = 18u,
    ESHKOL_LAYOUT_PROMISE        = 19u,
    ESHKOL_LAYOUT_RATIONAL       = 20u,
    ESHKOL_LAYOUT_TAYLOR         = 21u,
    ESHKOL_LAYOUT_CLOSURE        = 22u,
    ESHKOL_LAYOUT_PARAMETER      = 23u,
    ESHKOL_LAYOUT_CONTINUATION   = 24u,
    ESHKOL_LAYOUT_PRNG           = 25u,
    ESHKOL_LAYOUT_DNC            = 26u,
    ESHKOL_LAYOUT_SDNC           = 27u,
    ESHKOL_LAYOUT_I128           = 28u,
    ESHKOL_LAYOUT_BUILTIN_COUNT  = 28u
} eshkol_builtin_layout_id_t;

/**
 * @brief Register one layout descriptor.
 *
 * Rejects ESHKOL_LAYOUT_ID_INVALID (0), out-of-range ids, duplicate
 * registration with conflicting descriptors, and non-LEAF layouts with a NULL
 * trace callback ("unknown means leaf" is forbidden under ABI v2).
 *
 * @return 0 on success, non-zero error code on refusal.
 */
int eshkol_layout_register(const eshkol_layout_desc_t *desc);

/** @brief Look up a registered descriptor by layout_id, or NULL if absent. */
const eshkol_layout_desc_t *eshkol_layout_lookup(uint16_t layout_id);

/** @brief Map a legacy heap_subtype_t to its canonical builtin layout_id (0 if unknown). */
uint16_t eshkol_layout_id_for_heap_subtype(uint8_t heap_subtype);

/** @brief Map a callable_subtype_t to its canonical builtin layout_id (0 if unknown). */
uint16_t eshkol_layout_id_for_callable_subtype(uint8_t callable_subtype);

/** @brief Inline constant-foldable heap_subtype_t -> layout_id lookup (B-3). */
static inline uint16_t eshkol_layout_id_for_heap_subtype_inline(uint8_t heap_subtype) {
    static const uint16_t kHeapLayoutTable[26] = {
        ESHKOL_LAYOUT_CONS,           /*  0: HEAP_SUBTYPE_CONS */
        ESHKOL_LAYOUT_STRING,         /*  1: HEAP_SUBTYPE_STRING */
        ESHKOL_LAYOUT_VECTOR,         /*  2: HEAP_SUBTYPE_VECTOR */
        ESHKOL_LAYOUT_TENSOR,         /*  3: HEAP_SUBTYPE_TENSOR */
        ESHKOL_LAYOUT_MULTI_VALUE,    /*  4: HEAP_SUBTYPE_MULTI_VALUE */
        ESHKOL_LAYOUT_HASH,           /*  5: HEAP_SUBTYPE_HASH */
        ESHKOL_LAYOUT_EXCEPTION,      /*  6: HEAP_SUBTYPE_EXCEPTION */
        ESHKOL_LAYOUT_RECORD,         /*  7: HEAP_SUBTYPE_RECORD */
        ESHKOL_LAYOUT_BYTEVECTOR,     /*  8: HEAP_SUBTYPE_BYTEVECTOR */
        ESHKOL_LAYOUT_PORT,           /*  9: HEAP_SUBTYPE_PORT */
        ESHKOL_LAYOUT_SYMBOL,         /* 10: HEAP_SUBTYPE_SYMBOL */
        ESHKOL_LAYOUT_BIGNUM,         /* 11: HEAP_SUBTYPE_BIGNUM */
        ESHKOL_LAYOUT_SUBSTITUTION,   /* 12: HEAP_SUBTYPE_SUBSTITUTION */
        ESHKOL_LAYOUT_FACT,           /* 13: HEAP_SUBTYPE_FACT */
        ESHKOL_LAYOUT_RULE,           /* 14: HEAP_SUBTYPE_RULE */
        ESHKOL_LAYOUT_KNOWLEDGE_BASE, /* 15: HEAP_SUBTYPE_KNOWLEDGE_BASE */
        ESHKOL_LAYOUT_FACTOR_GRAPH,   /* 16: HEAP_SUBTYPE_FACTOR_GRAPH */
        ESHKOL_LAYOUT_WORKSPACE,      /* 17: HEAP_SUBTYPE_WORKSPACE */
        ESHKOL_LAYOUT_PROMISE,        /* 18: HEAP_SUBTYPE_PROMISE */
        ESHKOL_LAYOUT_RATIONAL,       /* 19: HEAP_SUBTYPE_RATIONAL */
        ESHKOL_LAYOUT_PRNG,           /* 20: HEAP_SUBTYPE_PRNG */
        ESHKOL_LAYOUT_DNC,            /* 21: HEAP_SUBTYPE_DNC */
        ESHKOL_LAYOUT_SDNC,           /* 22: HEAP_SUBTYPE_SDNC */
        ESHKOL_LAYOUT_TAYLOR,         /* 23: HEAP_SUBTYPE_TAYLOR */
        ESHKOL_LAYOUT_PARAMETER,      /* 24: HEAP_SUBTYPE_PARAMETER */
        ESHKOL_LAYOUT_I128            /* 25: HEAP_SUBTYPE_I128 */
    };
    return (heap_subtype < 26u) ? kHeapLayoutTable[heap_subtype] : ESHKOL_LAYOUT_ID_INVALID;
}

/** @brief Inline constant-foldable callable_subtype_t -> layout_id lookup (A4/B-3). */
static inline uint16_t eshkol_layout_id_for_callable_subtype_inline(uint8_t callable_subtype) {
    static const uint16_t kCallableLayoutTable[5] = {
        ESHKOL_LAYOUT_CLOSURE,      /* 0: CALLABLE_SUBTYPE_CLOSURE */
        ESHKOL_LAYOUT_CLOSURE,      /* 1: CALLABLE_SUBTYPE_LAMBDA_SEXPR */
        ESHKOL_LAYOUT_ID_INVALID,   /* 2: CALLABLE_SUBTYPE_AD_NODE */
        ESHKOL_LAYOUT_ID_INVALID,   /* 3: CALLABLE_SUBTYPE_PRIMITIVE */
        ESHKOL_LAYOUT_CONTINUATION  /* 4: CALLABLE_SUBTYPE_CONTINUATION */
    };
    return (callable_subtype < 5u) ? kCallableLayoutTable[callable_subtype] : ESHKOL_LAYOUT_ID_INVALID;
}

/** @brief Idempotently register all canonical ADR-0001 §3 builtin layouts. */
int eshkol_layout_init_builtins(void);

/**
 * @brief Startup completeness gate: returns 0 iff every builtin layout
 *        (1..ESHKOL_LAYOUT_BUILTIN_COUNT) is registered and valid.
 */
int eshkol_layout_verify_startup(void);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_MEMORY_ABI_V2_H */
