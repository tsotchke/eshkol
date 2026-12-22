/*
 * layout_registry.c — OALR ABI v2 layout-descriptor registry (ADR-0001 §3,
 * ADR-0012 Stage 6).
 *
 * Every pointer-bearing layout registers an exact tracer; leaf layouts declare
 * ESHKOL_LAYOUT_FLAG_LEAF explicitly ("unknown means leaf" is forbidden).
 * Pure C11, zero heap allocation, safe for both hosted and freestanding builds.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static eshkol_layout_desc_t g_layouts[ESHKOL_LAYOUT_MAX];
static uint8_t g_layout_present[ESHKOL_LAYOUT_MAX];
static int g_builtins_initialized = 0;

/* ── Exact tracers for pointer-bearing builtin layouts ──────────────────── */

static int trace_cons(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    if (!payload || !visit) return -1;
    eshkol_tagged_value_t *slots = (eshkol_tagged_value_t *)payload;
    visit(&slots[0], ctx); /* car */
    visit(&slots[1], ctx); /* cdr */
    return 0;
}

static int trace_vector_like(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    if (!payload || !visit) return -1;
    uint64_t count = *(const uint64_t *)payload;
    eshkol_tagged_value_t *elems =
        (eshkol_tagged_value_t *)((uint8_t *)payload + sizeof(uint64_t));
    for (uint64_t i = 0; i < count; i++) {
        visit(&elems[i], ctx);
    }
    return 0;
}

static int trace_opaque_managed(void *payload, eshkol_visit_slot_fn visit, void *ctx) {
    /* Composite runtime structures (hash tables, closures, exceptions,
     * promises, neuro-symbolic objects, parameters, continuations) carry
     * structured internal slots traced by their dedicated runtime helpers. */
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
        /* ADR-0001 §3: every non-leaf layout must supply an exact tracer. */
        return -3;
    }
    if (g_layout_present[desc->layout_id]) {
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
    g_layout_present[desc->layout_id] = 1u;
    return 0;
}

const eshkol_layout_desc_t *eshkol_layout_lookup(uint16_t layout_id) {
    if (!g_builtins_initialized) {
        (void)eshkol_layout_init_builtins();
    }
    if (layout_id == ESHKOL_LAYOUT_ID_INVALID || layout_id >= ESHKOL_LAYOUT_MAX) {
        return NULL;
    }
    return g_layout_present[layout_id] ? &g_layouts[layout_id] : NULL;
}

uint16_t eshkol_layout_id_for_heap_subtype(uint8_t heap_subtype) {
    switch (heap_subtype) {
        case HEAP_SUBTYPE_CONS:           return ESHKOL_LAYOUT_CONS;
        case HEAP_SUBTYPE_STRING:         return ESHKOL_LAYOUT_STRING;
        case HEAP_SUBTYPE_VECTOR:         return ESHKOL_LAYOUT_VECTOR;
        case HEAP_SUBTYPE_TENSOR:         return ESHKOL_LAYOUT_TENSOR;
        case HEAP_SUBTYPE_MULTI_VALUE:    return ESHKOL_LAYOUT_MULTI_VALUE;
        case HEAP_SUBTYPE_HASH:           return ESHKOL_LAYOUT_HASH;
        case HEAP_SUBTYPE_EXCEPTION:      return ESHKOL_LAYOUT_EXCEPTION;
        case HEAP_SUBTYPE_RECORD:         return ESHKOL_LAYOUT_RECORD;
        case HEAP_SUBTYPE_BYTEVECTOR:     return ESHKOL_LAYOUT_BYTEVECTOR;
        case HEAP_SUBTYPE_PORT:           return ESHKOL_LAYOUT_PORT;
        case HEAP_SUBTYPE_SYMBOL:         return ESHKOL_LAYOUT_SYMBOL;
        case HEAP_SUBTYPE_BIGNUM:         return ESHKOL_LAYOUT_BIGNUM;
        case HEAP_SUBTYPE_SUBSTITUTION:   return ESHKOL_LAYOUT_SUBSTITUTION;
        case HEAP_SUBTYPE_FACT:           return ESHKOL_LAYOUT_FACT;
        case HEAP_SUBTYPE_RULE:           return ESHKOL_LAYOUT_RULE;
        case HEAP_SUBTYPE_KNOWLEDGE_BASE: return ESHKOL_LAYOUT_KNOWLEDGE_BASE;
        case HEAP_SUBTYPE_FACTOR_GRAPH:   return ESHKOL_LAYOUT_FACTOR_GRAPH;
        case HEAP_SUBTYPE_WORKSPACE:      return ESHKOL_LAYOUT_WORKSPACE;
        case HEAP_SUBTYPE_PROMISE:        return ESHKOL_LAYOUT_PROMISE;
        case HEAP_SUBTYPE_RATIONAL:       return ESHKOL_LAYOUT_RATIONAL;
        case HEAP_SUBTYPE_TAYLOR:         return ESHKOL_LAYOUT_TAYLOR;
        default:                          return ESHKOL_LAYOUT_ID_INVALID;
    }
}

int eshkol_layout_init_builtins(void) {
    if (g_builtins_initialized) return 0;

    static const eshkol_layout_desc_t kBuiltins[] = {
        { ESHKOL_LAYOUT_CONS,           ESHKOL_LAYOUT_FLAG_MUTABLE,  32u, trace_cons,           NULL },
        { ESHKOL_LAYOUT_STRING,         ESHKOL_LAYOUT_FLAG_LEAF,      1u, NULL,                 NULL },
        { ESHKOL_LAYOUT_VECTOR,         ESHKOL_LAYOUT_FLAG_MUTABLE,   8u, trace_vector_like,    NULL },
        { ESHKOL_LAYOUT_TENSOR,         ESHKOL_LAYOUT_FLAG_MUTABLE,  32u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_MULTI_VALUE,    ESHKOL_LAYOUT_FLAG_NONE,      8u, trace_vector_like,    NULL },
        { ESHKOL_LAYOUT_HASH,           ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_EXCEPTION,      ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_RECORD,         ESHKOL_LAYOUT_FLAG_MUTABLE,   8u, trace_vector_like,    NULL },
        { ESHKOL_LAYOUT_BYTEVECTOR,     ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_MUTABLE, 8u, NULL, NULL },
        { ESHKOL_LAYOUT_PORT,           ESHKOL_LAYOUT_FLAG_LEAF | ESHKOL_LAYOUT_FLAG_EXTERNAL | ESHKOL_LAYOUT_FLAG_PINNED, 8u, NULL, NULL },
        { ESHKOL_LAYOUT_SYMBOL,         ESHKOL_LAYOUT_FLAG_LEAF,      1u, NULL,                 NULL },
        { ESHKOL_LAYOUT_BIGNUM,         ESHKOL_LAYOUT_FLAG_LEAF,      8u, NULL,                 NULL },
        { ESHKOL_LAYOUT_SUBSTITUTION,   ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_FACT,           ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_RULE,           ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_KNOWLEDGE_BASE, ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_FACTOR_GRAPH,   ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_WORKSPACE,      ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_PROMISE,        ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        /* RATIONAL carries raw eshkol_bignum_t* (big_num / big_den) on the
         * bignum path (is_big == 1), so it MUST NOT be marked LEAF — otherwise
         * ABI v2 evacuation short-circuits EVAC_RATIONAL and leaves big_num/
         * big_den dangling across loop/region scopes. */
        { ESHKOL_LAYOUT_RATIONAL,       ESHKOL_LAYOUT_FLAG_NONE,     32u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_TAYLOR,         ESHKOL_LAYOUT_FLAG_NONE,     32u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_CLOSURE,        ESHKOL_LAYOUT_FLAG_NONE,     16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_PARAMETER,      ESHKOL_LAYOUT_FLAG_MUTABLE,  16u, trace_opaque_managed, NULL },
        { ESHKOL_LAYOUT_CONTINUATION,   ESHKOL_LAYOUT_FLAG_PINNED,   16u, trace_opaque_managed, NULL },
    };

    for (size_t i = 0; i < sizeof(kBuiltins) / sizeof(kBuiltins[0]); i++) {
        int rc = eshkol_layout_register(&kBuiltins[i]);
        if (rc != 0) return rc;
    }
    g_builtins_initialized = 1;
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
    return 0;
}
