/*
 * residence.h — Concrete OALR ABI v2 Residence & Per-Thread MemCtx
 * (ADR-0001 §2, §3; Phase B).
 *
 * Defines `struct eshkol_residence` (forward-declared in memory_abi_v2.h) with
 * epoch tracking, retired-epoch ring, owner thread id, embedded escape ledger,
 * and O(1) cross-thread-safe residence / `eq?` identity queries.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_CORE_RESIDENCE_H
#define ESHKOL_CORE_RESIDENCE_H

#include <eshkol/eshkol.h>
#include <eshkol/core/escape_ledger.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_RETIRED_EPOCH_RING_CAP 16u
#define ESHKOL_MEMCTX_MAX_DEPTH       64u

typedef enum eshkol_residence_state {
    ESHKOL_RESIDENCE_LIVE     = 0u,
    ESHKOL_RESIDENCE_DRAINING = 1u,
    ESHKOL_RESIDENCE_RETIRED  = 2u
} eshkol_residence_state_t;

struct eshkol_residence {
    uint64_t                 residence_id;
    uint64_t                 owner_thread_id;
    uint32_t                 current_epoch;
    uint32_t                 state;
    uint32_t                 retired_epochs[ESHKOL_RETIRED_EPOCH_RING_CAP];
    uint32_t                 retired_head;
    uint32_t                 retired_count;
    eshkol_escape_ledger_t   escape_ledger;
};

typedef struct eshkol_residence_ctx {
    uint64_t             owner_thread_id;
    eshkol_residence_t  *stack[ESHKOL_MEMCTX_MAX_DEPTH];
    size_t               depth;
    uint64_t             next_object_id;
} eshkol_residence_ctx_t;

int  eshkol_residence_init(eshkol_residence_t *res,
                           uint64_t residence_id,
                           uint64_t owner_thread_id,
                           size_t ledger_max_capacity);
void eshkol_residence_destroy(eshkol_residence_t *res);

uint32_t eshkol_residence_advance_epoch(eshkol_residence_t *res);
int      eshkol_residence_epoch_is_retired(const eshkol_residence_t *res, uint32_t epoch);

int  eshkol_residence_ctx_init(eshkol_residence_ctx_t *ctx, uint64_t owner_thread_id);
int  eshkol_residence_ctx_push(eshkol_residence_ctx_t *ctx, eshkol_residence_t *res);
eshkol_residence_t *eshkol_residence_ctx_pop(eshkol_residence_ctx_t *ctx);
eshkol_residence_t *eshkol_residence_ctx_current(const eshkol_residence_ctx_t *ctx);
uint64_t            eshkol_residence_ctx_alloc_object_id(eshkol_residence_ctx_t *ctx);

/* Stamp an object header bound to `ctx`'s active residence and unique object_id. */
void eshkol_residence_ctx_stamp_header(eshkol_residence_ctx_t *ctx,
                                void *mem,
                                uint8_t subtype,
                                uint8_t flags,
                                uint32_t payload_size);

/* O(1) residence query (returns NULL under ABI v1). */
eshkol_residence_t *eshkol_object_residence(const void *data_ptr);

/* O(1) `eq?` identity preserving object_id across ABI v2 evacuation. */
int eshkol_object_eq(const void *a_data_ptr, const void *b_data_ptr);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_CORE_RESIDENCE_H */
