/* Bytecode-VM with-region exit work, checked by count and never by time.
 *
 * A region allocates a kept list of RESULT pairs and GARBAGE further pairs and
 * leaves the kept list on the operand stack. Leaving the region must touch the
 * object table once per survivor, not once per object the region allocated:
 * the objects the mark visits, the survivors and the per-index operations are
 * the same at 0 and at 1.6M garbage pairs, and the freed indices come back in
 * one piece and are reused by the next region, as are its arena blocks
 * (through the region stack's bounded block pool). Nested regions, root-class
 * objects and the per-object path are checked as well: run with
 * ESHKOL_VM_REGION_VERIFY=1 the same program takes the per-object path, whose
 * work does scale with the garbage, and must give the same answers. */
#define ESHKOL_VM_LIBRARY_MODE 1
#include "../../lib/backend/eshkol_vm.c"

static int failures = 0;

static void check(int ok, const char* what) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) failures++;
}

static Value build_list(VM* vm, int64_t n, int64_t base) {
    Value acc = NIL_VAL;
    for (int64_t i = 0; i < n; i++) acc = vm_cons_value(vm, INT_VAL(base + i), acc);
    return acc;
}

static int64_t list_sum(VM* vm, Value v, int64_t* len) {
    int64_t s = 0, n = 0;
    while (v.type == VAL_PAIR && is_valid_heap_ptr(vm, v.as.ptr)) {
        HeapObject* o = vm->heap.objects[v.as.ptr];
        if (o->type != HEAP_CONS) break;
        s += o->cons.car.as.i;
        n++;
        v = o->cons.cdr;
    }
    if (len) *len = n;
    return s;
}

typedef struct {
    uint64_t marked, survivors, slot_ops, freed, cleared;
    int bulk;
    int32_t next_free;
} ExitCounts;

/* One region: RESULT kept pairs, GARBAGE dropped pairs; the kept list stays on
 * the stack across the exit, exactly as with-region's body result does. */
static ExitCounts one_region(VM* vm, int64_t result, int64_t garbage, int64_t* sum_out) {
    ExitCounts c = {0};
    if (!heap_region_push(&vm->heap, NULL, 0)) { failures++; return c; }
    Value kept = build_list(vm, result, 1);
    vm_push(vm, kept);
    (void)build_list(vm, garbage, 0);
    vm_region_evacuate_pop(vm);
    c.marked = vm->heap.last_exit_marked;
    c.survivors = vm->heap.last_exit_survivors;
    c.slot_ops = vm->heap.last_exit_slot_ops;
    c.freed = vm->heap.last_exit_freed;
    c.cleared = vm->heap.last_exit_cleared;
    c.bulk = vm->heap.last_exit_bulk;
    c.next_free = vm->heap.next_free;
    int64_t len = 0;
    *sum_out = list_sum(vm, vm->stack[vm->sp - 1], &len);
    if (len != result) *sum_out = -1;
    vm->sp--;
    return c;
}

int main(void) {
    VM* vm = vm_create();
    if (!vm) { puts("FAIL: vm_create"); return 1; }
    /* Verification switches the exit to the per-object path; the audit mode
     * keeps the bulk path but re-marks from the whole heap, so only its mark
     * counts differ from the shipping configuration. */
    const int per_object = vm_evac_verify();
    const int audit = vm_evac_audit_remembered_enabled();
    const int64_t R = 1000;
    const int64_t expect = R * (R + 1) / 2;

    /* Scaling: identical exit work at 0, 100k and 1.6M garbage pairs. */
    int64_t garbage[3] = {0, 100000, 1600000};
    ExitCounts c[3];
    for (int i = 0; i < 3; i++) {
        int64_t s = 0;
        c[i] = one_region(vm, R, garbage[i], &s);
        printf("garbage=%lld marked=%llu survivors=%llu slot_ops=%llu freed=%llu bulk=%d\n",
               (long long)garbage[i], (unsigned long long)c[i].marked,
               (unsigned long long)c[i].survivors, (unsigned long long)c[i].slot_ops,
               (unsigned long long)c[i].freed, c[i].bulk);
        check(s == expect, "kept list intact after exit");
        check(c[i].bulk == !per_object, "exit returns indices in bulk unless verifying");
        check(c[i].survivors == (uint64_t)R, "survivors equal the kept pairs");
        check(c[i].slot_ops == (uint64_t)(per_object ? R + garbage[i] : R),
              "per-index work equals the survivors (every index when verifying)");
        if (!per_object) {
            check(c[i].freed == (uint64_t)garbage[i], "every garbage index freed");
            /* What the shipping default actually does: the mark and the
             * per-index promotion work are flat in the garbage, and the one
             * remaining garbage-proportional step is the NULL store into each
             * freed object-table entry (ESHKOL_VM_REGION_CLEAR_FREED=0 drops
             * it, and then nothing scales with the garbage at all). */
            check(c[i].cleared == (uint64_t)(vm_evac_clear_freed() ? garbage[i] : 0),
                  "freed indices cleared exactly once each, or not at all when off");
        }
    }
    check(c[0].marked == c[1].marked && c[1].marked == c[2].marked,
          "objects marked on exit independent of garbage");

    /* Reuse: a second 1.6M region draws on the freed indices, so the table's
     * high-water mark does not move. */
    {
        int32_t before = vm->heap.next_free;
        uint64_t reused_before = vm->heap.regions.pool.reused;
        int64_t s = 0;
        ExitCounts again = one_region(vm, R, 1600000, &s);
        if (!vm_arena_poison_enabled())
            check(vm->heap.regions.pool.reused > reused_before,
                  "the next region grows from the blocks the last exit pooled");
        check(vm->heap.regions.pool.bytes <= VM_ARENA_POOL_BYTES,
              "pooled bytes stay within the bound");
        check(s == expect, "kept list intact on the reused indices");
        /* Only the 1000 kept pairs, promoted to the global heap, need new
         * indices; the 1.6M dropped pairs reuse the freed run. */
        check(again.next_free <= before + R, "freed indices reused by the next region");
    }

    /* Nested: the inner exit hands its survivors to the outer region, which
     * frees them in bulk once they are dropped. */
    {
        if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
        int64_t s = 0;
        ExitCounts inner = one_region(vm, R, 50000, &s);
        check(s == expect && inner.bulk == !per_object, "nested inner exit keeps the result");
        if (!per_object)
            check(vm->heap.region_slots[0].n_slots == R, "survivors inherited by the outer region");
        vm_region_evacuate_pop(vm);  /* result already dropped from the stack */
        check(vm->heap.last_exit_survivors == 0 &&
              (per_object || (vm->heap.last_exit_bulk && vm->heap.last_exit_freed == (uint64_t)R)),
              "outer exit frees the inherited pairs");
    }

    /* Root-class objects survive unreferenced and are found without walking
     * the region's membership list. */
    {
        if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
        int32_t port = heap_alloc(&vm->heap);
        vm->heap.objects[port]->type = HEAP_PORT;
        heap_note_object_type(&vm->heap, port, HEAP_PORT);
        vm->heap.objects[port]->opaque.ptr = vm_port_current_output();
        (void)build_list(vm, 100000, 0);
        vm_region_evacuate_pop(vm);
        check(vm->heap.objects[port] && vm->heap.objects[port]->type == HEAP_PORT,
              "unreferenced port survives its region");
        check(vm->heap.last_exit_survivors == 1 &&
              (per_object || vm->heap.last_exit_slot_ops == 1),
              "port found through the root list alone");
    }

    /* A freed index reads as an invalid heap pointer until it is handed out
     * again, so a reference the mark missed fails loudly in the default build. */
    {
        if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
        Value doomed = build_list(vm, 4, 1);
        int32_t idx = doomed.as.ptr;
        (void)build_list(vm, 1000, 0);
        vm_region_evacuate_pop(vm);           /* nothing keeps `doomed` */
        check(!is_valid_heap_ptr(vm, idx) || !vm_evac_clear_freed(),
              "an index the exit freed reads as an invalid heap pointer");
    }

    /* An escape the mark must see: a region list stored into a vector made
     * outside the region (the store vector-set! performs). */
    {
        Value vec = NIL_VAL;
        VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        memset(v, 0, sizeof(*v));
        v->items = (Value*)vm_alloc(&vm->heap.regions, 4 * sizeof(Value));
        v->len = 4;
        for (int i = 0; i < 4; i++) v->items[i] = NIL_VAL;
        int32_t vp = heap_alloc(&vm->heap);
        vm->heap.objects[vp]->type = HEAP_VECTOR;
        vm->heap.objects[vp]->opaque.ptr = v;
        vec = (Value){.type = VAL_VECTOR, .as.ptr = vp};
        vm_push(vm, vec);
        if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
        v->items[2] = build_list(vm, R, 1);
        heap_write_barrier(&vm->heap, vp, v->items[2]);   /* as vector-set! does */
        (void)build_list(vm, 200000, 0);
        vm_region_evacuate_pop(vm);
        check(vm->heap.last_exit_remembered && vm->heap.last_exit_survivors == (uint64_t)R,
              "outer-vector store found through the remembered set");
        /* Reuse every freed index before reading the escaped list back. */
        int64_t s2 = 0;
        (void)one_region(vm, 1, 300000, &s2);
        int64_t len = 0;
        check(list_sum(vm, v->items[2], &len) == expect && len == R,
              "list stored into an outer vector survives index reuse");
        vm->sp--;
    }

    /* Remembered set: with a large live heap outside the region, the exit
     * marks only what the region keeps, unless a mutation went past the write
     * barrier, in which case it marks the whole live heap. */
    {
        Value big = build_list(vm, 200000, 0);           /* global, live */
        vm_push(vm, big);
        int64_t s = 0;
        ExitCounts c1 = one_region(vm, R, 100000, &s);
        printf("live heap 200000: marked=%llu remembered=%d\n",
               (unsigned long long)c1.marked, vm->heap.last_exit_remembered);
        check(s == expect, "kept list intact beside a large live heap");
        /* Under verification the exit re-marks from the whole heap to audit
         * the remembered set, so only the mode is checked there. */
        check(vm->heap.last_exit_remembered == 1 &&
              (per_object || audit || c1.marked == (uint64_t)R),
              "objects marked equal the survivors, not the live heap");

        if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
        Value kept = build_list(vm, R, 1);
        vm_push(vm, kept);
        heap_note_unbarriered(&vm->heap);                /* e.g. an unaudited native */
        vm_region_evacuate_pop(vm);
        check(vm->heap.last_exit_remembered == 0 &&
              vm->heap.last_exit_marked >= (uint64_t)(200000 + R),
              "an unbarriered mutation falls back to the whole-heap mark");
        check(list_sum(vm, vm->stack[vm->sp - 1], NULL) == expect, "fallback keeps the result");
        vm->sp -= 2;
    }

    /* Nested: a store from an inner region into a global pair is handed from
     * the inner exit's remembered set to the outer region's. */
    {
        Value outer_pair = vm_cons_value(vm, NIL_VAL, NIL_VAL);   /* global */
        vm_push(vm, outer_pair);
        if (!heap_region_push(&vm->heap, NULL, 0) || !heap_region_push(&vm->heap, NULL, 0))
            return 1;
        Value inner = build_list(vm, R, 1);
        vm->heap.objects[outer_pair.as.ptr]->cons.car = inner;
        heap_write_barrier(&vm->heap, outer_pair.as.ptr, inner);   /* as set-car! does */
        (void)build_list(vm, 50000, 0);
        vm_region_evacuate_pop(vm);
        check(vm->heap.last_exit_remembered && vm->heap.region_slots[0].n_remembered == 1,
              "inner exit hands the remembered pair to the outer region");
        (void)build_list(vm, 50000, 0);
        vm_region_evacuate_pop(vm);
        int64_t s3 = 0;
        (void)one_region(vm, 1, 200000, &s3);                    /* reuse freed indices */
        int64_t len = 0;
        check(vm->heap.last_exit_remembered &&
              list_sum(vm, vm->heap.objects[outer_pair.as.ptr]->cons.car, &len) == expect &&
              len == R, "list stored from an inner region survives both exits");
        vm->sp--;
    }

    vm_free(vm);
    printf("RESULT: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
