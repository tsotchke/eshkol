/*
 * escape_ledger.c — OALR ABI v2 Phase B Escape Ledgers & Transfer Capsules.
 *
 * Pure C11, zero hidden globals, deterministic capacity and integrity checks.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/escape_ledger.h>
#include <stdlib.h>
#include <string.h>

uint32_t eshkol_capsule_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    if (!data && len > 0) return 0u;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

int eshkol_escape_ledger_init(eshkol_escape_ledger_t *ledger,
                              uint32_t region_epoch,
                              size_t initial_capacity,
                              size_t max_capacity) {
    if (!ledger) return ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG;
    memset(ledger, 0, sizeof(*ledger));
    if (max_capacity > 0 && initial_capacity > max_capacity) {
        initial_capacity = max_capacity;
    }
    if (initial_capacity > 0) {
        ledger->entries = (eshkol_escape_entry_t *)calloc(
            initial_capacity, sizeof(eshkol_escape_entry_t));
        if (!ledger->entries) return ESHKOL_TRANSFER_CAPSULE_ERR_OOM;
        ledger->capacity = initial_capacity;
    }
    ledger->max_capacity = max_capacity;
    ledger->region_epoch = region_epoch;
    return ESHKOL_TRANSFER_CAPSULE_OK;
}

void eshkol_escape_ledger_destroy(eshkol_escape_ledger_t *ledger) {
    if (!ledger) return;
    free(ledger->entries);
    memset(ledger, 0, sizeof(*ledger));
}

int eshkol_escape_ledger_record(eshkol_escape_ledger_t *ledger,
                                const eshkol_escape_entry_t *entry) {
    if (!ledger || !entry || !entry->slot_addr || !entry->target_obj) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG;
    }
    /* Deduplicate by slot_addr: latest store to the same older container slot
     * supersedes the prior pending evacuation entry. */
    for (size_t i = 0; i < ledger->count; ++i) {
        if (ledger->entries[i].slot_addr == entry->slot_addr) {
            ledger->entries[i] = *entry;
            ledger->dedup_hits++;
            return ESHKOL_TRANSFER_CAPSULE_OK;
        }
    }
    if (ledger->count == ledger->capacity) {
        size_t next_cap = ledger->capacity ? ledger->capacity * 2u : 16u;
        if (ledger->max_capacity > 0 && next_cap > ledger->max_capacity) {
            next_cap = ledger->max_capacity;
        }
        if (next_cap <= ledger->capacity) {
            return ESHKOL_TRANSFER_CAPSULE_ERR_CAPACITY;
        }
        eshkol_escape_entry_t *grown = (eshkol_escape_entry_t *)realloc(
            ledger->entries, next_cap * sizeof(eshkol_escape_entry_t));
        if (!grown) return ESHKOL_TRANSFER_CAPSULE_ERR_OOM;
        ledger->entries = grown;
        ledger->capacity = next_cap;
    }
    ledger->entries[ledger->count++] = *entry;
    return ESHKOL_TRANSFER_CAPSULE_OK;
}

int eshkol_escape_ledger_flush(eshkol_escape_ledger_t *ledger,
                               eshkol_escape_flush_fn fn,
                               void *ctx) {
    if (!ledger || !fn) return ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG;
    for (size_t i = 0; i < ledger->count; ++i) {
        int rc = fn(&ledger->entries[i], ctx);
        if (rc != 0) return rc;
    }
    ledger->count = 0;
    ledger->flushes++;
    return ESHKOL_TRANSFER_CAPSULE_OK;
}

int eshkol_transfer_capsule_seal(eshkol_transfer_capsule_t *capsule,
                                 uint32_t abi_version,
                                 uint64_t source_residence_id,
                                 uint64_t target_residence_id,
                                 uint64_t object_id,
                                 uint16_t layout_id,
                                 const void *payload,
                                 size_t payload_size) {
    if (!capsule || (payload_size > 0 && !payload) || layout_id == 0u) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG;
    }
    memset(capsule, 0, sizeof(*capsule));
    uint8_t *copy = NULL;
    if (payload_size > 0) {
        copy = (uint8_t *)malloc(payload_size);
        if (!copy) return ESHKOL_TRANSFER_CAPSULE_ERR_OOM;
        memcpy(copy, payload, payload_size);
    }
    capsule->magic = ESHKOL_TRANSFER_CAPSULE_MAGIC;
    capsule->abi_version = abi_version;
    capsule->source_residence_id = source_residence_id;
    capsule->target_residence_id = target_residence_id;
    capsule->object_id = object_id;
    capsule->layout_id = layout_id;
    capsule->flags = 0u;
    capsule->payload_size = payload_size;
    capsule->payload = copy;
    capsule->crc32 = eshkol_capsule_crc32(copy, payload_size);
    capsule->consumed = 0u;
    return ESHKOL_TRANSFER_CAPSULE_OK;
}

int eshkol_transfer_capsule_consume(eshkol_transfer_capsule_t *capsule,
                                    uint32_t expected_abi_version,
                                    uint64_t receiver_residence_id,
                                    void *out_payload,
                                    size_t out_capacity,
                                    size_t *out_size) {
    if (!capsule) return ESHKOL_TRANSFER_CAPSULE_ERR_INVALID_ARG;
    if (capsule->magic != ESHKOL_TRANSFER_CAPSULE_MAGIC) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_BAD_MAGIC;
    }
    if (capsule->consumed) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_ALREADY_CONSUMED;
    }
    if (capsule->abi_version != expected_abi_version) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_ABI_MISMATCH;
    }
    if (capsule->target_residence_id != 0u &&
        capsule->target_residence_id != receiver_residence_id) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_RESIDENCE;
    }
    uint32_t actual_crc = eshkol_capsule_crc32(capsule->payload, capsule->payload_size);
    if (actual_crc != capsule->crc32) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_CHECKSUM;
    }
    if (capsule->payload_size > out_capacity || (capsule->payload_size > 0 && !out_payload)) {
        return ESHKOL_TRANSFER_CAPSULE_ERR_CAPACITY;
    }
    if (capsule->payload_size > 0) {
        memcpy(out_payload, capsule->payload, capsule->payload_size);
    }
    if (out_size) *out_size = capsule->payload_size;
    capsule->consumed = 1u;
    return ESHKOL_TRANSFER_CAPSULE_OK;
}

void eshkol_transfer_capsule_destroy(eshkol_transfer_capsule_t *capsule) {
    if (!capsule) return;
    free(capsule->payload);
    memset(capsule, 0, sizeof(*capsule));
}
