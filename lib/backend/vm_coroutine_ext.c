/* ADR-0030 coroutine control images. Included after vm_control.c.
 * Only VM stacks are switched: there is no second C stack. A switch never
 * reroots dynamic-wind. Images are reusable, owned by the registry, and freed
 * by release or vm_coroutine_destroy, including images abandoned at yield.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#ifndef HEAP_COROUTINE
#define HEAP_COROUTINE 35
#endif
#ifndef VAL_COROUTINE
#define VAL_COROUTINE 37
#endif

enum { VM_CO_SUSPENDED, VM_CO_RUNNING, VM_CO_NORMAL, VM_CO_DONE, VM_CO_FAILED };

typedef struct VmCoroutine {
    struct VmCoroutine *next, *resumer;
    void *image;
    size_t capacity;
    int64_t handle;
    int32_t thunk;
    int state, started, released;
    Value saved_effect_context;
} VmCoroutine;

typedef struct VmCoroutineRuntime {
    VmCoroutine *head, *current;
    VmCoroutine root;
    uint64_t created, live, peak_live, handles_open;
} VmCoroutineRuntime;

static VmCoroutine* vm_co_find(VmCoroutineRuntime* rt, int64_t handle) {
    if (rt) for (VmCoroutine* co = rt->head; co; co = co->next)
        if (co->handle == handle && !co->released) return co;
    return NULL;
}

static VmCoroutine* vm_co_create(VmCoroutineRuntime* rt, int32_t thunk) {
    if (rt->created >= INT64_MAX - 1) return NULL;
    VmCoroutine* co = (VmCoroutine*)calloc(1, sizeof(*co));
    if (!co) return NULL;
    co->handle = (int64_t)++rt->created;
    co->thunk = thunk;
    co->next = rt->head;
    rt->head = co;
    rt->handles_open++;
    return co;
}

static int vm_co_reserve(VmCoroutine* co, size_t bytes) {
    if (bytes <= co->capacity) return 1;
    if (bytes > SIZE_MAX / 2) return 0;
    size_t capacity = bytes * 2;
    void* image = realloc(co->image, capacity);
    if (!image) return 0;
    co->image = image;
    co->capacity = capacity;
    return 1;
}

static void vm_co_enter(VmCoroutineRuntime* rt, VmCoroutine* co) {
    co->resumer = rt->current;
    if (rt->current) rt->current->state = VM_CO_NORMAL;
    rt->current = co;
    co->state = VM_CO_RUNNING;
    if (!co->started) {
        co->started = 1;
        if (++rt->live > rt->peak_live) rt->peak_live = rt->live;
    }
}

static void vm_co_leave(VmCoroutineRuntime* rt, int state) {
    VmCoroutine* co = rt->current;
    co->state = state;
    rt->current = co->resumer;
    if (rt->current) rt->current->state = VM_CO_RUNNING;
    if (state == VM_CO_DONE || state == VM_CO_FAILED) {
        rt->live--;
        free(co->image);
        co->image = NULL;
        co->capacity = 0;
    }
}

/* -1 denotes a live extent, 0 an already retired handle, 1 a release. */
static int vm_co_release(VmCoroutineRuntime* rt, VmCoroutine* co) {
    if (!co || co->released) return 0;
    if (co->state == VM_CO_RUNNING || co->state == VM_CO_NORMAL ||
        (co->started && co->state == VM_CO_SUSPENDED)) return -1;
    free(co->image);
    co->image = NULL;
    co->capacity = 0;
    co->released = 1;
    rt->handles_open--;
    return 1;
}

static void vm_co_dispose(VmCoroutineRuntime* rt) {
    for (VmCoroutine* co = rt->head; co;) {
        VmCoroutine* next = co->next;
        free(co->image);
        free(co);
        co = next;
    }
    free(rt->root.image);
    memset(rt, 0, sizeof(*rt));
}

#ifndef VM_COROUTINE_ENGINE_ONLY

static VmCoroutineRuntime* vm_coroutine_runtime(VM* vm) {
    if (!vm->coroutines) {
        vm->coroutines = (VmCoroutineRuntime*)calloc(1, sizeof(VmCoroutineRuntime));
        if (!vm->coroutines) vm->error = 1;
    }
    return vm->coroutines;
}

static void vm_coroutine_destroy(VM* vm) {
    if (!vm->coroutines) return;
    vm_co_dispose(vm->coroutines);
    free(vm->coroutines);
    vm->coroutines = NULL;
}

static VmCoroutine* vm_coroutine_current(VM* vm) {
    return vm->coroutines ? vm->coroutines->current : NULL;
}

static Value vm_coroutine_symbol(VM* vm, const char* name) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = vm_string_from_cstr(&vm->heap.regions, name);
    return (Value){.type = VAL_SYMBOL, .as.ptr = ptr};
}

static void vm_coroutine_error(VM* vm, const char* who, const char* message) {
    char text[256];
    snprintf(text, sizeof(text), "%s: %s", who, message);
    vm_raise_error_msg(vm, text);
}

/* Region images can retain any heap value, so the existing conservative
 * promotion route is used. Brackets retain their logical nesting, with -1
 * denoting an already promoted arena. No wind callback runs here. */
static int vm_coroutine_promote(VM* vm) {
    int brackets = vm->n_region_brackets;
    if (!heap_region_pin_all(&vm->heap, "coroutine control image")) return 0;
    if (!vm_region_bracket_unwind_pinned(vm, 0)) return 0;
    vm->n_region_brackets = brackets;
    for (int i = 0; i < brackets; ++i) vm->region_bracket_marks[i] = -1;
    return 1;
}

static Value vm_co_get_effect_context(VM* vm) {
    if (!vm || vm->effect_context_slot_plus1 <= 0) return NIL_VAL;
    int slot = vm->effect_context_slot_plus1 - 1;
    if (slot >= vm->sp) return NIL_VAL;
    Value v = vm->stack[slot];
    if (v.type == VAL_VECTOR && v.as.ptr >= 0 && v.as.ptr < vm->heap.next_free) {
        HeapObject* obj = vm->heap.objects[v.as.ptr];
        if (obj && obj->type == HEAP_VECTOR && obj->opaque.ptr) {
            VmVector* vec = (VmVector*)obj->opaque.ptr;
            if (vec->len == 1 && vec->items) return vec->items[0];
        }
    }
    return v;
}

static void vm_co_set_effect_context(VM* vm, Value val) {
    if (!vm || vm->effect_context_slot_plus1 <= 0) return;
    int slot = vm->effect_context_slot_plus1 - 1;
    if (slot >= vm->sp) return;
    Value v = vm->stack[slot];
    if (v.type == VAL_VECTOR && v.as.ptr >= 0 && v.as.ptr < vm->heap.next_free) {
        HeapObject* obj = vm->heap.objects[v.as.ptr];
        if (obj && obj->type == HEAP_VECTOR && obj->opaque.ptr) {
            VmVector* vec = (VmVector*)obj->opaque.ptr;
            if (vec->len == 1 && vec->items) {
                vec->items[0] = val;
                return;
            }
        }
    }
    vm->stack[slot] = val;
}

static int vm_coroutine_save(VM* vm, VmCoroutine* co) {
    if (!vm_coroutine_promote(vm)) return 0;
    /* Close open upvalues pointing into the outgoing coroutine's control stack
     * (slots >= vm->global_top) before another coroutine reuses those stack
     * slots. Bindings below vm->global_top remain open and shared. */
    vm_close_frame_upvalues(vm, vm->global_top);
    if (!vm_co_reserve(co, vm_continuation_allocation_size(vm))) {
        vm->error = 1; return 0;
    }
    VmContinuation* c = (VmContinuation*)co->image;
    memset(c, 0, sizeof(*c));
    c->pc = vm->pc; c->fp = vm->fp; c->sp = vm->sp;
    c->frame_count = vm->frame_count;
    c->n_handlers = vm->n_handlers;
    c->promise_mark = vm->promise_eval_head;
    c->coroutine_owner = vm_coroutine_current(vm);
    co->saved_effect_context = vm_co_get_effect_context(vm);
    vm_capture_continuation_stack(vm, c);
    if (!vm_capture_continuation_dynamic_state(vm, c)) return 0;
    /* Lift parameter bindings without running the surrounding winds. */
    for (int i = vm->n_parameter_bindings; i-- > 0;)
        vm_param_pop(vm_parameter_from_value(vm, vm->parameter_bindings[i]));
    vm->n_parameter_bindings = 0;
    vm_clear_handlers(vm);
    vm->n_winds = 0;
    vm->n_region_brackets = 0;
    vm->promise_eval_head = NIL_VAL;
    vm_co_set_effect_context(vm, NIL_VAL);
    return 1;
}

static int vm_coroutine_restore(VM* vm, VmCoroutine* co) {
    VmContinuation* c = (VmContinuation*)co->image;
    /* Top-level definitions may grow the store while a coroutine is parked.
     * Only the saved control slice moves; shared bindings are never copied. */
    if (!c || !vm_continuation_rebase(vm, c)) return 0;
    {
        int restore_base = vm->global_top;
        if (restore_base < c->stack_base) restore_base = c->stack_base;
        vm_close_frame_upvalues(vm, restore_base);
    }
    if (!vm_restore_continuation_stack(vm, c)) return 0;
    vm_restore_continuation_handlers(vm, c);
    if (vm->error) return 0;
    vm->sp = c->sp; vm->fp = c->fp; vm->pc = c->pc;
    vm->control_shift = c->control_shift;
    vm->frame_count = c->frame_count;
    vm->promise_eval_head = c->promise_mark;
    vm->n_region_brackets = c->n_region_brackets;
    for (int i = 0; i < c->n_region_brackets; ++i) vm->region_bracket_marks[i] = -1;
    if (!vm_ensure_wind_capacity(vm, c->n_winds) ||
        !vm_ensure_parameter_binding_capacity(vm, c->n_parameter_bindings)) {
        vm->error = 1;
        return 0;
    }
    vm->n_winds = c->n_winds;
    vm->n_parameter_bindings = 0;
    int binding = 0;
    for (int i = 0; i < c->n_winds; ++i) {
        Value before = c->saved_wind_befores[i], after = c->saved_wind_afters[i];
        if (after.type == VAL_PARAMETER_OBJ) {
            if (!vm_param_reenter(&vm->heap.regions, vm_parameter_from_value(vm, after),
                                  &c->saved_parameter_values[binding++], (uint64_t)before.as.i) ||
                !vm_record_parameter_binding(vm, after)) { vm->error = 1; return 0; }
            before = NIL_VAL;
        }
        vm->wind_stack[i].before = before;
        vm->wind_stack[i].after = after;
    }
    vm->handler_call_pending = 0;
    vm->handler_region_bracket_mark = -1;
    vm->halted = 0;
    vm_co_set_effect_context(vm, co->saved_effect_context);
    return 1;
}

static int vm_coroutine_finish(VM* vm, Value value, int state) {
    VmCoroutineRuntime* rt = vm->coroutines;
    if (!rt || !rt->current) return 0;
    vm_clear_handlers(vm);
    vm_promise_eval_unwind_to(vm, NIL_VAL);
    if (!vm_coroutine_promote(vm)) return 1;
    vm_co_leave(rt, state);
    if (vm_coroutine_restore(vm, rt->current ? rt->current : &rt->root)) {
        if (state == VM_CO_FAILED) vm_dispatch_exception(vm, value);
        else vm_push(vm, value);
    }
    return 1;
}

static int vm_coroutine_return(VM* vm) {
    if (!vm_coroutine_current(vm) || vm->frame_count != 1 ||
        vm->frames[0].return_pc != -2) return 0;
    Value value = vm_pop(vm);
    return vm_coroutine_finish(vm, value, VM_CO_DONE);
}

static int vm_coroutine_unhandled(VM* vm, Value exn) {
    if (!vm_coroutine_current(vm)) return 0;
    while (vm->n_winds > 0) vm_run_wind_after(vm, vm->wind_stack[--vm->n_winds].after);
    vm_unwind_parameter_bindings(vm, 0);
    return vm_coroutine_finish(vm, exn, VM_CO_FAILED);
}

static int vm_coroutine_continuation_gate(VM* vm, VmContinuation* cont) {
    if (cont->coroutine_owner != vm_coroutine_current(vm)) {
        vm_raise_error_msg(vm, "continuation belongs to another execution context");
        return 0;
    }
    return 1;
}

static int vm_coroutine_switch_allowed(VM* vm, const char* who) {
    if (vm->active_tape) {
        vm_coroutine_error(vm, who, "a coroutine cannot switch inside a differentiation pass");
        return 0;
    }
    if (vm->native_call_depth) {
        vm_coroutine_error(vm, who, "cannot suspend a native callback activation");
        return 0;
    }
    return 1;
}

static void vm_coroutine_resume(VM* vm, VmCoroutine* co, Value value, int inject) {
    const char* who = inject ? "coroutine-raise" : "coroutine-resume";
    if (co->state != VM_CO_SUSPENDED) {
        vm_coroutine_error(vm, who, co->state == VM_CO_RUNNING ?
            "the coroutine is already running" : co->state == VM_CO_NORMAL ?
            "the coroutine is waiting on a coroutine it resumed" : "the coroutine has finished");
        return;
    }
    if (!vm_coroutine_switch_allowed(vm, who)) return;
    if (inject && !co->started) {
        co->state = VM_CO_FAILED;
        vm_dispatch_exception(vm, value);
        return;
    }
    VmCoroutineRuntime* rt = vm->coroutines;
    int started = co->started;
    if (!vm_coroutine_save(vm, rt->current ? rt->current : &rt->root)) return;
    vm_co_enter(rt, co);
    if (started) {
        if (!vm_coroutine_restore(vm, co)) return;
        if (inject) vm_dispatch_exception(vm, value);
        else vm_push(vm, value);
    } else {
        vm->sp = vm->global_top;
        vm->fp = 0;
        vm->frame_count = 0;
        vm->control_shift = 0;
        vm_push(vm, CLOSURE_VAL(co->thunk));
        (void)vm_enter_call(vm, 0, -2);
    }
}

static int vm_dispatch_coroutine(VM* vm, int fid) {
    if (fid < 2800 || fid > 2819) return 0;
    /* Optional-argument contracts consumed by gen_builtin_min_arity.py:
     * "coroutine-resume requires 1 to 2 arguments"
     * "coroutine-yield requires 0 to 1 arguments"
     * "make-coroutine requires 1 to 1 arguments"
     * Preamble rows pad omitted operands with VAL_VOID. */
    VmCoroutineRuntime* rt = vm_coroutine_runtime(vm);
    if (!rt) return 1;
    if (fid == 2800) {
        Value thunk = vm_pop(vm);
        if (thunk.type != VAL_CLOSURE) {
            vm_coroutine_error(vm, "make-coroutine", "expected a procedure of no arguments");
            return 1;
        }
        if (!vm_coroutine_promote(vm)) return 1;
        VmCoroutine* co = vm_co_create(rt, thunk.as.ptr);
        if (!co) { vm->error = 1; return 1; }
        vm_push(vm, INT_VAL(co->handle));
    } else if (fid == 2801) {
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(v.type == VAL_INT && vm_co_find(rt, v.as.i)));
    } else if (fid == 2808) {
        vm_push(vm, rt->current ? INT_VAL(rt->current->handle) : BOOL_VAL(0));
    } else if (fid == 2803) {
        Value v = vm_pop(vm);
        if (v.type == VAL_VOID) v = NIL_VAL;
        if (!rt->current) vm_coroutine_error(vm, "coroutine-yield", "not inside a coroutine");
        else if (vm_coroutine_switch_allowed(vm, "coroutine-yield")) {
            if (!vm_coroutine_save(vm, rt->current)) return 1;
            vm_co_leave(rt, VM_CO_SUSPENDED);
            if (vm_coroutine_restore(vm, rt->current ? rt->current : &rt->root)) vm_push(vm, v);
        }
    } else if (fid == 2807) {
        const char* names[] = {"live", "peak-live", "created", "stacks-mapped",
                              "stacks-pooled", "stack-bytes", "handles-open"};
        /* VM stacks are heap images, not mapped machine stacks. */
        uint64_t values[] = {rt->live, rt->peak_live, rt->created, 0, 0,
                            (uint64_t)STACK_SIZE * sizeof(Value), rt->handles_open};
        Value list = NIL_VAL;
        for (int i = 7; i-- > 0;) {
            Value key = vm_coroutine_symbol(vm, names[i]);
            int32_t pair = heap_alloc(&vm->heap), cell = heap_alloc(&vm->heap);
            if (pair < 0 || cell < 0) { vm->error = 1; return 1; }
            vm->heap.objects[pair]->type = HEAP_CONS;
            vm->heap.objects[pair]->cons.car = key;
            vm->heap.objects[pair]->cons.cdr = INT_VAL((int64_t)values[i]);
            vm->heap.objects[cell]->type = HEAP_CONS;
            vm->heap.objects[cell]->cons.car = (Value){.type = VAL_PAIR, .as.ptr = pair};
            vm->heap.objects[cell]->cons.cdr = list;
            list = (Value){.type = VAL_PAIR, .as.ptr = cell};
        }
        vm_push(vm, list);
    } else if (fid == 2802 || fid == 2804 || fid == 2805 || fid == 2806) {
        Value value = NIL_VAL;
        if (fid == 2802 || fid == 2805) value = vm_pop(vm);
        if (value.type == VAL_VOID) value = NIL_VAL;
        Value handle = vm_pop(vm);
        const char* who = fid == 2802 ? "coroutine-resume" : fid == 2804 ?
            "coroutine-status" : fid == 2805 ? "coroutine-raise" : "coroutine-release!";
        VmCoroutine* co = handle.type == VAL_INT ? vm_co_find(rt, handle.as.i) : NULL;
        if (handle.type != VAL_INT) vm_coroutine_error(vm, who, "expected a coroutine");
        else if (!co && fid == 2806) vm_push(vm, BOOL_VAL(0));
        else if (!co) vm_coroutine_error(vm, who, "not a live coroutine (released or never created)");
        else if (fid == 2804) {
            const char* names[] = {"suspended", "running", "normal", "done", "failed"};
            vm_push(vm, vm_coroutine_symbol(vm, names[co->state]));
        } else if (fid == 2806) {
            int released = vm_co_release(rt, co);
            if (released < 0) vm_coroutine_error(vm, who,
                co->state == VM_CO_SUSPENDED ?
                "the coroutine is suspended mid-body; finish it first (coroutine-raise delivers a cancellation)" :
                "the coroutine is running");
            else vm_push(vm, BOOL_VAL(released));
        } else vm_coroutine_resume(vm, co, value, fid == 2805);
    } else vm_raise_error_msg(vm, "reserved coroutine operation");
    return 1;
}
#endif
