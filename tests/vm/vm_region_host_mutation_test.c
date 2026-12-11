/* Host stores into heap objects while a region is open.
 *
 * A registered host native is arbitrary C holding a VM*: it can store a value
 * made inside a region into an older object without passing the VM's write
 * barrier. Dispatching any host native therefore counts as a mutation the
 * barrier did not see, and the next region exit recomputes reachability from
 * the whole heap. An embedder that writes heap objects without dispatching a
 * native says so with eshkol_vm_host_note_mutation(). Both routes are checked
 * here by storing a region list into a vector made before the region, exiting
 * the region, reusing every index it freed, and reading the list back. */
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

/* A vector in the global heap, made before any region is opened. */
static VmVector* g_outer_items = NULL;
static int32_t g_outer_index = -1;

static Value make_outer_vector(VM* vm, int len) {
    VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    memset(v, 0, sizeof(*v));
    v->items = (Value*)vm_alloc(&vm->heap.regions, (size_t)len * sizeof(Value));
    v->len = len;
    for (int i = 0; i < len; i++) v->items[i] = NIL_VAL;
    int32_t p = heap_alloc(&vm->heap);
    vm->heap.objects[p]->type = HEAP_VECTOR;
    vm->heap.objects[p]->opaque.ptr = v;
    g_outer_items = v;
    g_outer_index = p;
    return (Value){.type = VAL_VECTOR, .as.ptr = p};
}

/* The embedder's store: the top of the stack goes into the outer vector with
 * no barrier call at all, exactly as third-party C would write it. */
static int host_store_into_outer(VM* vm) {
    g_outer_items->items[0] = vm_peek(vm, 0);
    return 0;
}

int main(void) {
    VM* vm = vm_create();
    if (!vm) { puts("FAIL: vm_create"); return 1; }
    const int64_t R = 500;
    const int64_t expect = R * (R + 1) / 2;

    int slot = eshkol_vm_register_host_native("store-into-outer", host_store_into_outer);
    check(slot >= 0, "host native registered");
    if (slot < 0) { printf("RESULT: FAIL\n"); return 1; }

    Value outer = make_outer_vector(vm, 2);
    vm_push(vm, outer);

    /* 1. Through a registered host native: dispatch alone must force the
     *    fallback, with no cooperation from the callback. */
    if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
    Value kept = build_list(vm, R, 1);
    vm_push(vm, kept);
    vm_dispatch_native(vm, ESHKOL_VM_HOST_NATIVE_BASE + slot);
    vm->sp--;                                  /* drop the pushed list */
    (void)build_list(vm, 20000, 0);            /* region garbage */
    vm_region_evacuate_pop(vm);
    check(vm->heap.last_exit_remembered == 0,
          "a host-native dispatch forces the whole-heap mark");
    {
        int64_t len = 0, s = 0;
        for (int round = 0; round < 3; round++) {   /* reuse the freed indices */
            if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
            (void)build_list(vm, 20000, 0);
            vm_region_evacuate_pop(vm);
        }
        s = list_sum(vm, g_outer_items->items[0], &len);
        check(s == expect && len == R,
              "the host-stored list survives the exit and index reuse");
    }

    /* 2. Through a direct embedder store, declared with the host API. */
    if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
    Value second = build_list(vm, R, 1);
    g_outer_items->items[1] = second;          /* no VM opcode, no native */
    eshkol_vm_host_note_mutation(vm);
    (void)build_list(vm, 20000, 0);
    vm_region_evacuate_pop(vm);
    check(vm->heap.last_exit_remembered == 0,
          "a declared host store forces the whole-heap mark");
    {
        int64_t len = 0;
        for (int round = 0; round < 3; round++) {
            if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
            (void)build_list(vm, 20000, 0);
            vm_region_evacuate_pop(vm);
        }
        check(list_sum(vm, g_outer_items->items[1], &len) == expect && len == R,
              "the declared host store survives the exit and index reuse");
    }

    /* 3. A region exit with no host involvement still uses its remembered set,
     *    so the fallback above is the host's doing and not the default. */
    if (!heap_region_push(&vm->heap, NULL, 0)) return 1;
    Value third = build_list(vm, R, 1);
    vm_push(vm, third);
    (void)build_list(vm, 20000, 0);
    vm_region_evacuate_pop(vm);
    check(vm->heap.last_exit_remembered == 1 || vm_evac_verify(),
          "an exit after no host store keeps the remembered-set mark");
    vm->sp--;

    eshkol_vm_unregister_host_native(slot);
    vm_free(vm);
    printf("RESULT: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
