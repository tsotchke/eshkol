#include <eshkol/eshkol.h>
#include <stdio.h>
#include <string.h>

static int g_visited = 0;
static void count_slot(eshkol_tagged_value_t *slot, void *ctx) {
    (void)slot;
    int *n = (int *)ctx;
    (*n)++;
    g_visited++;
}

int main(void) {
    /* 1. Startup completeness check registers and validates all 24 builtin layouts */
    if (eshkol_layout_verify_startup() != 0) {
        fprintf(stderr, "FAIL: eshkol_layout_verify_startup failed\n");
        return 1;
    }

    /* 2. Reject invalid layout_id == 0 */
    eshkol_layout_desc_t bad_zero = { ESHKOL_LAYOUT_ID_INVALID, ESHKOL_LAYOUT_FLAG_LEAF, 8u, NULL, NULL };
    if (eshkol_layout_register(&bad_zero) == 0) {
        fprintf(stderr, "FAIL: accepted ESHKOL_LAYOUT_ID_INVALID\n");
        return 1;
    }

    /* 3. Reject non-leaf layout with NULL trace callback (ADR-0001 §3) */
    eshkol_layout_desc_t bad_nonleaf = { 200u, ESHKOL_LAYOUT_FLAG_MUTABLE, 16u, NULL, NULL };
    if (eshkol_layout_register(&bad_nonleaf) == 0) {
        fprintf(stderr, "FAIL: accepted non-leaf layout without tracer\n");
        return 1;
    }

    /* 4. Exact cons tracer visits both car and cdr slots */
    const eshkol_layout_desc_t *cons_desc = eshkol_layout_lookup(ESHKOL_LAYOUT_CONS);
    if (!cons_desc || !cons_desc->trace) {
        fprintf(stderr, "FAIL: missing cons layout descriptor\n");
        return 1;
    }
    eshkol_tagged_value_t cons_payload[2];
    memset(cons_payload, 0, sizeof(cons_payload));
    int count = 0;
    if (cons_desc->trace(cons_payload, count_slot, &count) != 0 || count != 2) {
        fprintf(stderr, "FAIL: cons tracer visited %d slots (expected 2)\n", count);
        return 1;
    }

    /* 5. Heap-subtype mapping covers core subtypes */
    if (eshkol_layout_id_for_heap_subtype(HEAP_SUBTYPE_STRING) != ESHKOL_LAYOUT_STRING ||
        eshkol_layout_id_for_heap_subtype(HEAP_SUBTYPE_VECTOR) != ESHKOL_LAYOUT_VECTOR ||
        eshkol_layout_id_for_heap_subtype(HEAP_SUBTYPE_TENSOR) != ESHKOL_LAYOUT_TENSOR) {
        fprintf(stderr, "FAIL: heap subtype -> layout_id mapping mismatch\n");
        return 1;
    }

    printf("PASS: layout_registry_test (abi=v%u, visited=%d)\n",
           (unsigned)ESHKOL_MEMORY_ABI_ACTIVE, g_visited);
    return 0;
}
