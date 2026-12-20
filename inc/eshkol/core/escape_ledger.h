/*
 * escape_ledger.h — OALR ABI v2 Phase B Escape Ledgers & Transfer Capsules
 * (ADR-0001 §3, §5; ROADMAP.md v1.4.1).
 *
 * Provides:
 *   1. Per-region escape ledgers recording cross-region slot writes with
 *      exact layout descriptors, deduplication, and deterministic flush.
 *   2. Linear transfer capsules for cross-residence / cross-thread ownership
 *      transfer with ABI-version pinning, IEEE CRC-32 integrity verification,
 *      and single-consumption enforcement.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_CORE_ESCAPE_LEDGER_H
#define ESHKOL_CORE_ESCAPE_LEDGER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESHKOL_TRANSFER_CAPSULE_MAGIC 0x45534350u /* "ESCP" */

typedef enum eshkol_transfer_capsule_status {
    ESHKOL_TRANSFER_CAPSULE_OK = 0,
    ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG = -1,
    ESHKOL_TRANSFER_CAPSULE_ERR_BAD_MAGIC = -2,
    ESHKOL_TRANSFER_CAPSULE_ERR_ABI_MISMATCH = -3,
    ESHKOL_TRANSFER_CAPSULE_ERR_CHECKSUM = -4,
    ESHKOL_TRANSFER_CAPSULE_ERR_ALREADY_CONSUMED = -5,
    ESHKOL_TRANSFER_CAPSULE_ERR_RESIDENCE = -6,
    ESHKOL_TRANSFER_CAPSULE_ERR_OOM = -7,
    ESHKOL_TRANSFER_CAPSULE_ERR_CAPACITY = -8
} eshkol_transfer_capsule_status_t;

typedef struct eshkol_escape_entry {
    void    *slot_addr;
    void    *target_obj;
    uint64_t target_object_id;
    uint32_t source_epoch;
    uint32_t target_epoch;
    uint16_t layout_id;
    uint16_t flags;
} eshkol_escape_entry_t;

typedef struct eshkol_escape_ledger {
    eshkol_escape_entry_t *entries;
    size_t                 count;
    size_t                 capacity;
    size_t                 max_capacity;
    uint32_t               region_epoch;
    uint64_t               dedup_hits;
    uint64_t               flushes;
} eshkol_escape_ledger_t;

typedef int (*eshkol_escape_flush_fn)(const eshkol_escape_entry_t *entry, void *ctx);

int  eshkol_escape_ledger_init(eshkol_escape_ledger_t *ledger,
                               uint32_t region_epoch,
                               size_t initial_capacity,
                               size_t max_capacity);
void eshkol_escape_ledger_destroy(eshkol_escape_ledger_t *ledger);
int  eshkol_escape_ledger_record(eshkol_escape_ledger_t *ledger,
                                 const eshkol_escape_entry_t *entry);
int  eshkol_escape_ledger_flush(eshkol_escape_ledger_t *ledger,
                                eshkol_escape_flush_fn fn,
                                void *ctx);

/* ── Transfer Capsules (ADR-0001 §5) ─────────────────────────────────────── */

typedef struct eshkol_transfer_capsule {
    uint32_t magic;
    uint32_t abi_version;
    uint64_t source_residence_id;
    uint64_t target_residence_id;
    uint64_t object_id;
    uint16_t layout_id;
    uint16_t flags;
    uint32_t crc32;
    size_t   payload_size;
    uint8_t *payload;
    uint8_t  consumed;
} eshkol_transfer_capsule_t;

uint32_t eshkol_capsule_crc32(const uint8_t *data, size_t len);

int eshkol_transfer_capsule_seal(eshkol_transfer_capsule_t *capsule,
                                 uint32_t abi_version,
                                 uint64_t source_residence_id,
                                 uint64_t target_residence_id,
                                 uint64_t object_id,
                                 uint16_t layout_id,
                                 const void *payload,
                                 size_t payload_size);

int eshkol_transfer_capsule_consume(eshkol_transfer_capsule_t *capsule,
                                    uint32_t expected_abi_version,
                                    uint64_t receiver_residence_id,
                                    void *out_payload,
                                    size_t out_capacity,
                                    size_t *out_size);

void eshkol_transfer_capsule_destroy(eshkol_transfer_capsule_t *capsule);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_CORE_ESCAPE_LEDGER_H */
