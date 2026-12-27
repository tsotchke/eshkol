/*
 * layout_registry.c — OALR ABI v2 layout-descriptor registry (ADR-0001 §3,
 * ADR-0012 Stage 6).
 *
 * Registers every canonical builtin layout descriptor (ids 1..28), enforces
 * that no non-LEAF layout has a NULL trace callback ("unknown means leaf" is
 * forbidden), and verifies complete heap_subtype_t -> layout_id coverage at
 * runtime startup (eshkol_layout_verify_startup).
 *
 * Exact slot-visiting tracers are implemented for cons cells and vector-like
 * containers (bounded against the v2 object header's payload size); composite
 * runtime structures (tensors, hash tables, closures, rationals, parameters,
 * continuations, neuro-symbolic objects) are marked non-LEAF with
 * trace_runtime_managed so ABI v2 evacuation dispatches them to their
 * dedicated exhaustive runtime evacuators in runtime_regions_evacuation.cpp.
 *
 * Pure C11 with atomic one-time initialization, zero heap allocation, safe
 * for both hosted and freestanding builds.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <windows.h>
#define ESHKOL_ATOMIC_INT volatile long
#define ESHKOL_ATOMIC_U8 volatile char
#define ESHKOL_LOAD_ACQ(p) InterlockedCompareExchange((volatile long*)(p), 0, 0)
#define ESHKOL_LOAD_ACQ_U8(p) (*(volatile const uint8_t*)(p))
#define ESHKOL_STORE_REL(p, v) InterlockedExchange((volatile long*)(p), (long)(v))
#define ESHKOL_STORE_REL_U8(p, v) do { MemoryBarrier(); *(volatile uint8_t*)(p) = (uint8_t)(v); } while (0)
#define ESHKOL_CAS_INT(p, exp, des) (InterlockedCompareExchange((volatile long*)(p), (long)(des), (long)(exp)) == (long)(exp))
#else
#include <stdatomic.h>
#define ESHKOL_ATOMIC_INT _Atomic int
#define ESHKOL_ATOMIC_U8 _Atomic uint8_t
#define ESHKOL_LOAD_ACQ(p) atomic_load_explicit((p), memory_order_acquire)
#define ESHKOL_LOAD_ACQ_U8(p) atomic_load_explicit((p), memory_order_acquire)
#define ESHKOL_STORE_REL(p, v) atomic_store_explicit((p), (v), memory_order_release)
#define ESHKOL_STORE_REL_U8(p, v) atomic_store_explicit((p), (uint8_t)(v), memory_order_release)
#define ESHKOL_CAS_INT(p, exp, des) \
    ({ int _e = (exp); atomic_compare_exchange_strong_explicit((p), &_e, (des), memory_order_acq_rel, memory_order_acquire); })
#endif

static eshkol_layout_desc_t g_layouts[ESHKOL_LAYOUT_MAX];
static ESHKOL_ATOMIC_U8 g_layout_present[ESHKOL_LAYOUT_MAX];
/* 0 = uninitialized, 1 = initializing, 2 = initialized */
static ESHKOL_ATOMIC_INT g_builtins_state = 0;

/* ── Bounded tracers for pointer-bearing builtin layouts ────────────────── */

static int trace_cons(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    if (!payload || !visit) return -1;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    const eshkol_object_header_active_t *hdr = ESHKOL_GET_HEADER(payload);
    if (hdr && hdr->payload_size != 0u && hdr->payload_size < 2u * sizeof(eshkol_tagged_value_t)) {
        return -2;
    }
#endif
    eshkol_tagged_value_t *slots = (eshkol_tagged_value_t *)payload;
    visit(&slots[0], ctx); /* car */
    visit(&slots[1], ctx); /* cdr */
    return 0;
}

static int trace_vector_like(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    if (!payload || !visit) return -1;
    uint64_t count = *(const uint64_t *)payload;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    const eshkol_object_header_active_t *hdr = ESHKOL_GET_HEADER(payload);
    if (hdr && hdr->payload_size != 0u) {
        if (hdr->payload_size < sizeof(uint64_t)) return -2;
        uint64_t max_elems = (hdr->payload_size - sizeof(uint64_t)) / sizeof(eshkol_tagged_value_t);
        if (count > max_elems) return -2;
    }
#endif
    eshkol_tagged_value_t *elems =
        (eshkol_tagged_value_t *)((uint8_t *)payload + sizeof(uint64_t));
    for (uint64_t i = 0; i < count; i++) {
        visit(&elems[i], ctx);
    }
    return 0;
}

static int trace_runtime_managed(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    /* Non-LEAF sentinel for composite runtime structures whose internal slots
     * (e.g. bignum pointers, hash buckets, closure capture arrays, dynamic
     * parameter stacks) are traced by the exhaustive subtype evacuator in
     * lib/core/runtime_regions_evacuation.cpp. */
    (void)payload;
    (void)visit;
    (void)ctx;
    return 0;
}

int eshkol_layout_register(const eshkol_layout_desc_t *desc) {
    if (!desc) return -1;
    if (desc->layout_id == ESHKOL_LAYOUT_ID_INVALID ||
        desc->layout_id >= ESHKOL_LAYOUT_MAX) {
        return -2;
    }
    const int is_leaf = (desc->flags & ESHKOL_LAYOUT_FLAG_LEAF) != 0u;
    if (!is_leaf && desc->trace == NULL) {
        /* ADR-0001 §3: every non-leaf layout must supply a non-NULL tracer. */
        return -3;
    }
    if (ESHKOL_LOAD_ACQ_U8(&g_layout_present[desc->layout_id])) {
        const eshkol_layout_desc_t *cur = &g_layouts[desc->layout_id];
        if (cur->flags == desc->flags &&
            cur->min_size == desc->min_size &&
            cur->trace == desc->trace &&
            cur->finalize == desc->finalize) {
            return 0; /* idempotent re-registration */
        }
        return -4; /* conflicting duplicate */
    }
    g_layouts[desc->layout_id] = *desc;
    ESHKOL_STORE_REL_U8(&g_layout_present[desc->layout_id], 1u);
    return 0;
}

const eshkol_layout_desc_t *eshkol_layout_lookup(uint16_t layout_id) {
    if (ESHKOL_LOAD_ACQ(&g_builtins_state) != 2) {
        (void)eshkol_layout_init_builtins();
    }
    if (layout_id == ESHKOL_LAYOUT_ID_INVALID || layout_id >= ESHKOL_LAYOUT_MAX) {
        return NULL;
    }
    return ESHKOL_LOAD_ACQ_U8(&g_layout_present[layout_id]) ? &g_layouts[layout_id] : NULL;
}

uint16_t eshkol_layout_id_for_heap_subtype(uint8_t heap_subtype) {
    return eshkol_layout_id_for_heap_subtype_inline(heap_subtype);
}

uint16_t eshkol_layout_id_for_callable_subtype(uint8_t callable_subtype) {
    return eshkol_layout_id_for_callable_subtype_inline(callable_subtype);
}

int eshkol_layout_init_builtins(void) {
    int state = ESHKOL_LOAD_ACQ(&g_builtins_state);
    if (state == 2) return 0;

    if (!ESHKOL_CAS_INT(&g_builtins_state, 0, 1)) {
        /* Another thread is initializing; spin until state == 2. */
        while (ESHKOL_LOAD_ACQ(&g_builtins_state) == 1) {
        }
        return (ESHKOL_LOAD_ACQ(&g_builtins_state) == 2) ? 0 : -1;
    }

    static const eshkol_layout_desc_t kBuiltins[] = {
        { ESHKOL_LAYOUT_CONS,           ESHKOL_LAYOUT_FLAG_MUTABLE,  32u, trace_cons,            NULL },
        { ESHKOL_LAYOUT_STRING,         ESHKOL_LAYOUT_FLAG_LEAF,      1u, NULL,                  NULL },
        { ESHKOL_LAYOUT_VECTOR,         ESHKOL_LAYOUT_FLAG_MUTABLE,   8u, trace_vector_like,     NULL },
        { ESHKOL_LAYOUT_TENSOR,         ESHKOL_LAYOUT_FLAG_MUTABLE,  32u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_MULTI_VALUE,    ESHKOL_LAYOUT_FLAG_NONE,      8u, trace_vector_like,     NULL },
        { ESHKOL_LAYOUT_HASH,           ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_EXCEPTION,      ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_RECORD,         ESHKOL_LAYOUT_FLAG_MUTABLE,   8u, trace_vector_like,     NULL },
        { ESHKOL_LAYOUT_BYTEVECTOR,     ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_MUTABLE, 8u, NULL, NULL },
        { ESHKOL_LAYOUT_PORT,           ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_EXTERNAL | ESHKOL_LAYOUT_FLAG_PINNED, 8u, NULL, NULL },
        { ESHKOL_LAYOUT_SYMBOL,         ESHKOL_LAYOUT_FLAG_LEAF,      1u, NULL,                  NULL },
        { ESHKOL_LAYOUT_BIGNUM,         ESHKOL_LAYOUT_FLAG_LEAF,      8u, NULL,                  NULL },
        { ESHKOL_LAYOUT_SUBSTITUTION,   ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_FACT,           ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_RULE,           ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_KNOWLEDGE_BASE, ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_FACTOR_GRAPH,   ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_WORKSPACE,      ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_PROMISE,        ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        /* RATIONAL carries raw eshkol_bignum_t* (big_num / big_den) when
         * is_big == 1, so it MUST NOT be marked LEAF — otherwise ABI v2
         * evacuation short-circuits EVAC_RATIONAL and leaves big_num/big_den
         * dangling across loop/region scopes. */
        { ESHKOL_LAYOUT_RATIONAL,       ESHKOL_LAYOUT_FLAG_NONE,     32u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_TAYLOR,         ESHKOL_LAYOUT_FLAG_NONE,     32u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_CLOSURE,        ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_PARAMETER,      ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_CONTINUATION,   ESHKOL_LAYOUT_FLAG_PINNED,   16u, trace_runtime_managed, NULL },
        { ESHKOL_LAYOUT_PRNG,           ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_MUTABLE, 16u, NULL, NULL },
        { ESHKOL_LAYOUT_DNC,            ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_MUTABLE | ESHKOL_LAYOUT_FLAG_EXTERNAL, 16u, NULL, NULL },
        { ESHKOL_LAYOUT_SDNC,           ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_MUTABLE | ESHKOL_LAYOUT_FLAG_EXTERNAL, 16u, NULL, NULL },
        { ESHKOL_LAYOUT_I128,           ESHKOL_LAYOUT_FLAG_LEAF,     16u, NULL,                  NULL },
    };

    for (size_t i = 0; i < sizeof(kBuiltins) / sizeof(kBuiltins[0]); i++) {
        int rc = eshkol_layout_register(&kBuiltins[i]);
        if (rc != 0) {
            ESHKOL_STORE_REL(&g_builtins_state, 0);
            return rc;
        }
    }
    ESHKOL_STORE_REL(&g_builtins_state, 2);
    return 0;
}

int eshkol_layout_verify_startup(void) {
    if (eshkol_layout_init_builtins() != 0) return -1;
    for (uint16_t id = 1u; id <= (uint16_t)ESHKOL_LAYOUT_BUILTIN_COUNT; id++) {
        const eshkol_layout_desc_t *d = eshkol_layout_lookup(id);
        if (!d) return -(int)id;
        if (!(d->flags & ESHKOL_LAYOUT_FLAG_LEAF) && d->trace == NULL) {
            return -(int)(1000 + id);
        }
    }
    /* Verify every declared heap_subtype_t maps to a registered layout_id. */
    for (uint16_t st = 0u; st <= 255u; st++) {
        if (eshkol_heap_subtype_is_declared((uint8_t)st)) {
            uint16_t lid = eshkol_layout_id_for_heap_subtype((uint8_t)st);
            if (lid == ESHKOL_LAYOUT_ID_INVALID || !eshkol_layout_lookup(lid)) {
                return -(int)(2000 + st);
            }
        }
    }
    return 0;
}
