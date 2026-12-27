/*
 * residence.c — Concrete OALR ABI v2 Residence & Per-Thread MemCtx
 * (ADR-0001 §2, §3; Phase B).
 *
 * Pure C11, zero global mutable state, safe for concurrent per-thread arenas.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/residence.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
static volatile long long g_eshkol_global_object_id = 1;
uint64_t eshkol_alloc_object_id_block(uint64_t count) {
    if (count == 0u) count = 1u;
    uint64_t base = (uint64_t)_InterlockedExchangeAdd64(
        &g_eshkol_global_object_id, (long long)count);
    if (base == 0u) {
        base = (uint64_t)_InterlockedExchangeAdd64(
            &g_eshkol_global_object_id, (long long)count);
    }
    return base;
}
#else
#include <stdatomic.h>
static _Atomic uint64_t g_eshkol_global_object_id = 1u;
uint64_t eshkol_alloc_object_id_block(uint64_t count) {
    if (count == 0u) count = 1u;
    uint64_t base = atomic_fetch_add_explicit(&g_eshkol_global_object_id, count,
                                              memory_order_relaxed);
    if (base == 0u) {
        base = atomic_fetch_add_explicit(&g_eshkol_global_object_id, count,
                                         memory_order_relaxed);
    }
    return base;
}
#endif

uint64_t eshkol_alloc_object_id(void) {
    return eshkol_alloc_object_id_block(1u);
}

int eshkol_residence_init(eshkol_residence_t *res,
                          uint64_t residence_id,
                          uint64_t owner_thread_id,
                          size_t ledger_max_capacity) {
    if (!res || residence_id == 0u) return -1;
    memset(res, 0, sizeof(*res));
    res->residence_id = residence_id;
    res->owner_thread_id = owner_thread_id;
    res->current_epoch = 1u;
    res->state = ESHKOL_RESIDENCE_LIVE;
    return eshkol_escape_ledger_init(&res->escape_ledger,
                                     res->current_epoch,
                                     16u,
                                     ledger_max_capacity);
}

void eshkol_residence_destroy(eshkol_residence_t *res) {
    if (!res) return;
    res->state = ESHKOL_RESIDENCE_RETIRED;
    eshkol_escape_ledger_destroy(&res->escape_ledger);
}

uint32_t eshkol_residence_advance_epoch(eshkol_residence_t *res) {
    if (!res) return 0u;
    uint32_t retired = res->current_epoch;
    res->retired_epochs[res->retired_head] = retired;
    res->retired_head = (res->retired_head + 1u) % ESHKOL_RETIRED_EPOCH_RING_CAP;
    if (res->retired_count < ESHKOL_RETIRED_EPOCH_RING_CAP) {
        res->retired_count++;
    }
    res->current_epoch++;
    if (res->current_epoch == 0u) res->current_epoch = 1u;
    res->escape_ledger.region_epoch = res->current_epoch;
    return res->current_epoch;
}

int eshkol_residence_epoch_is_retired(const eshkol_residence_t *res, uint32_t epoch) {
    if (!res || epoch == 0u) return 0;
    for (uint32_t i = 0; i < res->retired_count; ++i) {
        if (res->retired_epochs[i] == epoch) return 1;
    }
    return 0;
}

int eshkol_residence_ctx_init(eshkol_residence_ctx_t *ctx, uint64_t owner_thread_id) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->owner_thread_id = owner_thread_id;
    ctx->next_object_id = 1u;
    return 0;
}

int eshkol_residence_ctx_push(eshkol_residence_ctx_t *ctx, eshkol_residence_t *res) {
    if (!ctx || !res || ctx->depth >= ESHKOL_MEMCTX_MAX_DEPTH) return -1;
    ctx->stack[ctx->depth++] = res;
    return 0;
}

eshkol_residence_t *eshkol_residence_ctx_pop(eshkol_residence_ctx_t *ctx) {
    if (!ctx || ctx->depth == 0u) return NULL;
    eshkol_residence_t *top = ctx->stack[--ctx->depth];
    ctx->stack[ctx->depth] = NULL;
    return top;
}

eshkol_residence_t *eshkol_residence_ctx_current(const eshkol_residence_ctx_t *ctx) {
    if (!ctx || ctx->depth == 0u) return NULL;
    return ctx->stack[ctx->depth - 1u];
}

uint64_t eshkol_residence_ctx_alloc_object_id(eshkol_residence_ctx_t *ctx) {
    if (!ctx) return 0u;
    uint64_t id = eshkol_alloc_object_id();
    ctx->next_object_id = id + 1u;
    return id;
}

void eshkol_residence_ctx_stamp_header(eshkol_residence_ctx_t *ctx,
                                void *mem,
                                uint8_t subtype,
                                uint8_t flags,
                                uint32_t payload_size) {
    eshkol_stamp_object_header(mem, subtype, flags, payload_size);
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    if (ctx) {
        eshkol_object_header_v2_t *hdr = (eshkol_object_header_v2_t *)mem;
        hdr->object_id = eshkol_residence_ctx_alloc_object_id(ctx);
        hdr->home = eshkol_residence_ctx_current(ctx);
    }
#else
    (void)ctx;
#endif
}

eshkol_residence_t *eshkol_object_residence(const void *data_ptr) {
    if (!data_ptr) return NULL;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    const eshkol_object_header_v2_t *hdr = ESHKOL_GET_HEADER_ACTIVE(data_ptr);
    return hdr->home;
#else
    return NULL;
#endif
}

int eshkol_object_eq(const void *a_data_ptr, const void *b_data_ptr) {
    if (a_data_ptr == b_data_ptr) return 1;
    if (!a_data_ptr || !b_data_ptr) return 0;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    const eshkol_object_header_v2_t *ha = ESHKOL_GET_HEADER_ACTIVE(a_data_ptr);
    const eshkol_object_header_v2_t *hb = ESHKOL_GET_HEADER_ACTIVE(b_data_ptr);
    return ha->object_id != 0u && ha->object_id == hb->object_id;
#else
    return 0;
#endif
}
