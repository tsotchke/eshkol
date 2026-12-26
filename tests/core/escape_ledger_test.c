/*
 * escape_ledger_test.c — Unit tests for OALR ABI v2 Phase B escape ledgers
 * and linear transfer capsules.
 */

#include <eshkol/core/escape_ledger.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

static void check(const char *name, int cond) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", name);
    }
}

typedef struct flush_acc {
    size_t   seen;
    uint64_t id_sum;
} flush_acc_t;

static int count_flush(const eshkol_escape_entry_t *entry, void *ctx) {
    flush_acc_t *acc = (flush_acc_t *)ctx;
    acc->seen++;
    acc->id_sum += entry->target_object_id;
    return 0;
}

int main(void) {
    /* 1. Escape ledger record, dedup, capacity bound, and deterministic flush */
    eshkol_escape_ledger_t ledger;
    check("ledger-init", eshkol_escape_ledger_init(&ledger, 7u, 2u, 3u) == ESHKOL_TRANSFER_CAPSULE_OK);

    int slot_a = 0, slot_b = 0, slot_c = 0, slot_d = 0;
    int obj1 = 1, obj2 = 2, obj3 = 3, obj4 = 4;

    eshkol_escape_entry_t e1 = { &slot_a, &obj1, 100u, 7u, 1u, 1u, 0u };
    eshkol_escape_entry_t e1_upd = { &slot_a, &obj2, 200u, 7u, 1u, 1u, 0u };
    eshkol_escape_entry_t e2 = { &slot_b, &obj3, 300u, 7u, 1u, 3u, 0u };
    eshkol_escape_entry_t e3 = { &slot_c, &obj4, 400u, 7u, 1u, 3u, 0u };
    eshkol_escape_entry_t e4 = { &slot_d, &obj4, 500u, 7u, 1u, 3u, 0u };

    check("record-1", eshkol_escape_ledger_record(&ledger, &e1) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("record-dedup", eshkol_escape_ledger_record(&ledger, &e1_upd) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("dedup-count", ledger.count == 1u && ledger.dedup_hits == 1u);
    check("record-2", eshkol_escape_ledger_record(&ledger, &e2) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("record-3-at-max", eshkol_escape_ledger_record(&ledger, &e3) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("record-4-refused-at-cap",
          eshkol_escape_ledger_record(&ledger, &e4) == ESHKOL_TRANSFER_CAPSULE_ERR_CAPACITY);

    flush_acc_t acc = { 0u, 0u };
    check("ledger-flush", eshkol_escape_ledger_flush(&ledger, count_flush, &acc) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("flush-seen-3", acc.seen == 3u && acc.id_sum == 900u);
    check("ledger-empty-after-flush", ledger.count == 0u && ledger.flushes == 1u);
    eshkol_escape_ledger_destroy(&ledger);

    /* 2. Transfer capsule seal, consume, linear single-use, ABI & tamper refusal */
    const char msg[] = "eshkol-oalr-abi-v2-capsule";
    eshkol_transfer_capsule_t cap;
    check("capsule-seal",
          eshkol_transfer_capsule_seal(&cap, 2u, 10u, 20u, 9001u, 2u, msg, sizeof(msg)) == ESHKOL_TRANSFER_CAPSULE_OK);

    char out[64];
    size_t out_len = 0u;
    check("capsule-refuse-wrong-abi",
          eshkol_transfer_capsule_consume(&cap, 1u, 20u, out, sizeof(out), &out_len) == ESHKOL_TRANSFER_CAPSULE_ERR_ABI_MISMATCH);
    check("capsule-refuse-wrong-residence",
          eshkol_transfer_capsule_consume(&cap, 2u, 99u, out, sizeof(out), &out_len) == ESHKOL_TRANSFER_CAPSULE_ERR_RESIDENCE);

    /* Flip one bit in payload -> CRC32 tamper detection */
    cap.payload[0] ^= 0x01u;
    check("capsule-refuse-tamper",
          eshkol_transfer_capsule_consume(&cap, 2u, 20u, out, sizeof(out), &out_len) == ESHKOL_TRANSFER_CAPSULE_ERR_CHECKSUM);
    cap.payload[0] ^= 0x01u;

    /* Valid consume succeeds once, second consume is refused (linear ownership) */
    check("capsule-consume-ok",
          eshkol_transfer_capsule_consume(&cap, 2u, 20u, out, sizeof(out), &out_len) == ESHKOL_TRANSFER_CAPSULE_OK);
    check("capsule-payload-exact", out_len == sizeof(msg) && memcmp(out, msg, sizeof(msg)) == 0);
    check("capsule-refuse-double-consume",
          eshkol_transfer_capsule_consume(&cap, 2u, 20u, out, sizeof(out), &out_len) == ESHKOL_TRANSFER_CAPSULE_ERR_ALREADY_CONSUMED);
    eshkol_transfer_capsule_destroy(&cap);

    printf("PASS: escape_ledger_test (passed=%d failed=%d)\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
