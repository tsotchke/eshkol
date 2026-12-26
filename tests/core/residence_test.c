/*
 * residence_test.c — Dual ABI v1 & v2 tests for concrete OALR residences,
 * retired-epoch ring, per-thread memctx, and `eq?` survival across evacuation.
 */

#include <eshkol/core/residence.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

static void check(const char *name, int cond) {
    if (cond) g_pass++;
    else { g_fail++; fprintf(stderr, "FAIL: %s\n", name); }
}

int main(void) {
    eshkol_layout_init_builtins();

    eshkol_residence_ctx_t ctx;
    check("memctx-init", eshkol_residence_ctx_init(&ctx, 42u) == 0);

    eshkol_residence_t r_outer, r_inner;
    check("res-outer-init", eshkol_residence_init(&r_outer, 1u, 42u, 64u) == 0);
    check("res-inner-init", eshkol_residence_init(&r_inner, 2u, 42u, 64u) == 0);
    check("push-outer", eshkol_residence_ctx_push(&ctx, &r_outer) == 0);
    check("push-inner", eshkol_residence_ctx_push(&ctx, &r_inner) == 0);
    check("current-is-inner", eshkol_residence_ctx_current(&ctx) == &r_inner);

    /* Allocate two 16B-aligned object slots and stamp headers */
    _Alignas(16) uint8_t buf_a[128];
    _Alignas(16) uint8_t buf_b[128];
    memset(buf_a, 0, sizeof(buf_a));
    memset(buf_b, 0, sizeof(buf_b));

    eshkol_residence_ctx_stamp_header(&ctx, buf_a, HEAP_SUBTYPE_STRING, 0u, 16u);
    void *obj_a = buf_a + ESHKOL_OBJECT_HEADER_SIZE;
    check("subtype-exact", ESHKOL_GET_SUBTYPE(obj_a) == HEAP_SUBTYPE_STRING);
    check("size-exact", ESHKOL_GET_OBJ_SIZE(obj_a) == 16u);
    check("eq-self", eshkol_object_eq(obj_a, obj_a) == 1);

    /* Simulate evacuation copy of header + payload to buf_b */
    memcpy(buf_b, buf_a, ESHKOL_OBJECT_HEADER_SIZE + 16u);
    void *obj_b = buf_b + ESHKOL_OBJECT_HEADER_SIZE;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    check("v2-home-is-inner", eshkol_object_residence(obj_a) == &r_inner);
    check("v2-eq-survives-evacuation", eshkol_object_eq(obj_a, obj_b) == 1);
#else
    check("v1-home-is-null", eshkol_object_residence(obj_a) == NULL);
    check("v1-distinct-ptrs-not-eq", eshkol_object_eq(obj_a, obj_b) == 0);
#endif

    /* Epoch retirement ring wraps cleanly across > 16 advances */
    uint32_t e1 = r_inner.current_epoch;
    for (int i = 0; i < 20; ++i) {
        eshkol_residence_advance_epoch(&r_inner);
    }
    check("epoch-advanced", r_inner.current_epoch == e1 + 20u);
    check("recent-epoch-retired", eshkol_residence_epoch_is_retired(&r_inner, e1 + 19u) == 1);
    check("old-wrapped-out", eshkol_residence_epoch_is_retired(&r_inner, e1) == 0);

    check("pop-inner", eshkol_residence_ctx_pop(&ctx) == &r_inner);
    check("current-is-outer", eshkol_residence_ctx_current(&ctx) == &r_outer);
    eshkol_residence_destroy(&r_inner);
    eshkol_residence_destroy(&r_outer);

    printf("PASS: residence_test (abi=v%u passed=%d failed=%d)\n",
           (unsigned)ESHKOL_MEMORY_ABI_ACTIVE, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
