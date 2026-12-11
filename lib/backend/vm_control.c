/**
 * @file vm_control.c
 * @brief Non-local control for the bytecode VM: continuation capture and
 *        resumption, dynamic-wind rerooting, and the exception-handler stack.
 *
 * Split out of vm_run.c: the dispatch loop decides WHICH opcode runs, this
 * file owns the VM state a `call/cc`, a `dynamic-wind` or a `guard` has to
 * save and put back. The capture/restore pair is the delicate part — R7RS
 * `call/cc` captures the control state and not the store (SW-52), so a
 * continuation snapshots only the operand slots above vm->global_top.
 *
 */

/* Slots [0, vm->global_top) are top-level bindings — the store. R7RS
 * `call/cc` captures the control state, not the store, so a continuation
 * snapshots only [global_top, sp) and a re-entry leaves the bindings below
 * holding whatever the program has since `set!` into them. Capturing them
 * too is what made every mutation between capture and re-entry silently
 * revert (SW-52). */
static int vm_continuation_stack_span(const VM* vm) {
    int span = vm->sp - vm->global_top;
    return span > 0 ? span : 0;
}

/* The same parameter may have multiple active bindings. Its innermost
 * binding is current; each enclosing value sits in the parameter's stack. */
static int vm_wind_parameter_offset(const VM* vm, int wind) {
    int offset = 0;
    Value parameter = vm->wind_stack[wind].after;
    for (int i = wind + 1; i < vm->n_winds; i++) {
        Value after = vm->wind_stack[i].after;
        if (after.type == VAL_PARAMETER_OBJ && after.as.ptr == parameter.as.ptr)
            offset++;
    }
    return offset;
}

static size_t vm_continuation_allocation_size(const VM* vm) {
    size_t handler_values = 0;
    for (int i = 0; i < vm->n_handlers; i++) {
        handler_values += (size_t)vm->handler_stack[i].saved_value_count;
    }
    return sizeof(VmContinuation) +
        (size_t)vm_continuation_stack_span(vm) * sizeof(Value) +
        (size_t)vm->frame_count * sizeof(CallFrame) +
        (size_t)vm->n_handlers * sizeof(VmExceptionHandler) +
        handler_values * sizeof(Value) +
        (size_t)vm->n_winds * 2 * sizeof(Value) +
        (size_t)vm->n_parameter_bindings * 2 * sizeof(Value);
}

/* Snapshot the control stack (operands above the store boundary) and the call
 * frames. Must run before vm_capture_continuation_dynamic_state(), which lays
 * its own arrays out after saved_frames. */
static void vm_capture_continuation_stack(VM* vm, VmContinuation* cont) {
    int span = vm_continuation_stack_span(vm);
    cont->stack_base = vm->global_top;
    cont->saved_stack = (Value*)((char*)cont + sizeof(VmContinuation));
    cont->saved_frames =
        (CallFrame*)((char*)cont->saved_stack + (size_t)span * sizeof(Value));
    memcpy(cont->saved_stack, vm->stack + cont->stack_base,
           (size_t)span * sizeof(Value));
    memcpy(cont->saved_frames, vm->frames,
           (size_t)vm->frame_count * sizeof(CallFrame));

    char* cursor = (char*)cont->saved_frames +
        (size_t)vm->frame_count * sizeof(CallFrame);
    cont->saved_handlers = (VmExceptionHandler*)cursor;
    cursor += (size_t)vm->n_handlers * sizeof(VmExceptionHandler);
    Value* handler_values = (Value*)cursor;
    for (int i = 0; i < vm->n_handlers; i++) {
        cont->saved_handlers[i] = vm->handler_stack[i];
        if (vm->handler_stack[i].saved_value_count > 0 &&
            vm->handler_stack[i].saved_values) {
            cont->saved_handlers[i].saved_values = handler_values;
            memcpy(handler_values, vm->handler_stack[i].saved_values,
                   (size_t)vm->handler_stack[i].saved_value_count * sizeof(Value));
            handler_values += vm->handler_stack[i].saved_value_count;
        } else {
            cont->saved_handlers[i].saved_values = NULL;
            cont->saved_handlers[i].saved_value_count = 0;
        }
    }
}

static void vm_restore_continuation_handlers(VM* vm,
                                              const VmContinuation* cont) {
    vm_clear_handlers(vm);
    if (!vm_ensure_handler_capacity(vm, cont->n_handlers)) {
        vm->error = 1;
        return;
    }
    for (int i = 0; i < cont->n_handlers; i++) {
        vm->handler_stack[i] = cont->saved_handlers[i];
        vm->handler_stack[i].saved_values = NULL;
        if (cont->saved_handlers[i].saved_value_count > 0) {
            size_t bytes = (size_t)cont->saved_handlers[i].saved_value_count * sizeof(Value);
            vm->handler_stack[i].saved_values = (Value*)malloc(bytes);
            if (!vm->handler_stack[i].saved_values) {
                vm->handler_stack[i].saved_value_count = 0;
                vm_clear_handlers(vm);
                vm->error = 1;
                return;
            }
            memcpy(vm->handler_stack[i].saved_values,
                   cont->saved_handlers[i].saved_values, bytes);
        }
    }
    vm->n_handlers = cont->n_handlers;
}

static int vm_capture_continuation_dynamic_state(VM* vm,
                                                 VmContinuation* cont) {
    size_t handler_values = 0;
    for (int i = 0; i < vm->n_handlers; i++) {
        handler_values += (size_t)vm->handler_stack[i].saved_value_count;
    }
    char* cursor = (char*)cont->saved_frames +
        (size_t)vm->frame_count * sizeof(CallFrame) +
        (size_t)vm->n_handlers * sizeof(VmExceptionHandler) +
        handler_values * sizeof(Value);
    cont->n_winds = vm->n_winds;
    cont->n_parameter_bindings = vm->n_parameter_bindings;
    cont->n_region_brackets = vm->n_region_brackets;
    /* Stage-1 evacuator: a captured continuation can resurrect a stack state
     * from inside a region body, and re-entering a region whose arena was
     * released is not something Stage-1 supports. So every region open at
     * capture time is PINNED — it will be promoted whole rather than freed.
     * The cost is reclamation in the rare call/cc-inside-with-region case, and
     * it is paid in the direction of a leak, never a dangling index. */
    if (vm->heap.regions.depth > 0 &&
        !heap_region_pin_all(&vm->heap, "a continuation was captured inside a region"))
        return 0;
    cont->saved_wind_befores = (Value*)cursor;
    cursor += (size_t)cont->n_winds * sizeof(Value);
    cont->saved_wind_afters = (Value*)cursor;
    cursor += (size_t)cont->n_winds * sizeof(Value);
    cont->saved_parameter_bindings = (Value*)cursor;
    cursor += (size_t)cont->n_parameter_bindings * sizeof(Value);
    cont->saved_parameter_values = (Value*)cursor;

    int binding = 0;
    for (int i = 0; i < cont->n_winds; i++) {
        Value after = vm->wind_stack[i].after;
        cont->saved_wind_befores[i] = vm->wind_stack[i].before;
        cont->saved_wind_afters[i] = after;
        if (after.type == VAL_PARAMETER_OBJ) {
            if (binding >= cont->n_parameter_bindings) return 0;
            VmParameter* parameter = vm_parameter_from_value(vm, after);
            int offset = vm_wind_parameter_offset(vm, i);
            uint64_t id = vm_param_binding_id(parameter, offset);
            if (!id) return 0;
            cont->saved_wind_befores[i] = INT_VAL((int64_t)id);
            cont->saved_parameter_bindings[binding] = after;
            vm_param_binding_ref(parameter, offset, &cont->saved_parameter_values[binding]);
            binding++;
        }
    }
    return 1;
}

/* Restore the control half of a captured continuation: the operand slots at
 * or above the *current* store boundary, plus the call frames.
 *
 * The store boundary can only have risen since capture (OP_GLOBAL_MARK is
 * monotonic), so bindings established after the capture keep their current
 * values rather than being rolled back to the snapshot — top-level `define`
 * and `set!` are store effects and R7RS re-entry does not undo them.
 *
 * The one shape this representation cannot express is a top-level binding
 * whose slot sits *above* the resumed stack top: the bytecode addresses the
 * operands of every later form by absolute slot index, so resuming either
 * overwrites that live binding with operands or misaligns every later slot.
 * The VM keeps the store and the operand stack in one array, so there is no
 * correct answer here — it fails LOUDLY rather than resuming onto a corrupted
 * store. (A main-program continuation is restored in place; only a
 * coroutine's fp-relative slice can be relocated, which is why this is a
 * refusal rather than a shift.)
 *
 * Returns 1 on success, 0 with vm->error set on failure.
 */
static int vm_restore_continuation_stack(VM* vm, const VmContinuation* cont) {
    if (!vm_ensure_frame_capacity(vm, cont->frame_count)) return 0;
    int base = vm->global_top;
    if (base < cont->stack_base) base = cont->stack_base;   /* defensive */
    if (base > cont->sp) { vm->error = 1; return 0; }  /* checked before unwinding */
    memcpy(vm->stack + base,
           cont->saved_stack + (base - cont->stack_base),
           (size_t)(cont->sp - base) * sizeof(Value));
    memcpy(vm->frames, cont->saved_frames,
           (size_t)cont->frame_count * sizeof(CallFrame));
    return 1;
}

/** @brief Identity of two wind-stack thunk values (same type, same payload). */
static int vm_wind_value_same(Value a, Value b) {
    if (a.type != b.type) return 0;
    return a.as.i == b.as.i;
}

/* Leave inner extents first, then enter outer extents first. Parameter
 * bindings participate in the same order as procedure callbacks. */
static int vm_reroot_winds(VM* vm, const VmContinuation* cont) {
    int limit = vm->n_winds < cont->n_winds ? vm->n_winds : cont->n_winds;
    int common = 0;
    int binding = 0;
    for (; common < limit; common++) {
        Value after = vm->wind_stack[common].after;
        if (!vm_wind_value_same(after, cont->saved_wind_afters[common])) break;
        if (after.type == VAL_PARAMETER_OBJ) {
            VmParameter* parameter = vm_parameter_from_value(vm, after);
            int offset = vm_wind_parameter_offset(vm, common);
            uint64_t id = vm_param_binding_id(parameter, offset);
            if (id != (uint64_t)cont->saved_wind_befores[common].as.i) break;
            binding++;
        } else if (!vm_wind_value_same(vm->wind_stack[common].before,
                                       cont->saved_wind_befores[common])) {
            break;
        }
    }

    while (vm->n_winds > common) {
        vm_run_wind_after(vm, vm->wind_stack[--vm->n_winds].after);
        if (vm->error) return 0;
    }
    if (!vm_ensure_wind_capacity(vm, cont->n_winds) ||
        !vm_ensure_parameter_binding_capacity(vm, cont->n_parameter_bindings)) return 0;
    for (int i = common; i < cont->n_winds; i++) {
        Value before = cont->saved_wind_befores[i];
        Value after = cont->saved_wind_afters[i];
        if (after.type == VAL_PARAMETER_OBJ) {
            if (binding >= cont->n_parameter_bindings) return 0;
            VmParameter* parameter = vm_parameter_from_value(vm, after);
            if (!vm_param_reenter(&vm->heap.regions, parameter,
                                  &cont->saved_parameter_values[binding++],
                                  (uint64_t)before.as.i)) return 0;
            if (!vm_record_parameter_binding(vm, after)) {
                vm_param_pop(parameter);
                return 0;
            }
            before = NIL_VAL;
        } else {
            /* The before callback runs outside the extent it is entering. */
            vm_run_wind_after(vm, before);
            if (vm->error) return 0;
        }
        vm->wind_stack[i].before = before;
        vm->wind_stack[i].after = after;
        vm->n_winds++;
    }
    return 1;
}

/* Build the value frame delivered by a continuation invocation before the
 * saved control stack is restored. The argument slots belong to the active
 * invocation and vm_restore_continuation_stack() may overwrite them. */
static int vm_continuation_result(VM* vm, const Value* args, int argc,
                                  Value* out) {
    if (!vm || !args || argc < 0 || argc > STACK_SIZE) return 0;
    if (argc == 1) {
        *out = args[0];
        return 1;
    }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) return 0;
    VmVector* values = (VmVector*)vm_alloc(&vm->heap.regions,
                                           sizeof(VmVector));
    if (!values) return 0;
    values->len = argc;
    values->cap = argc;
    values->items = (Value*)vm_alloc(&vm->heap.regions,
                                     (size_t)(argc > 0 ? argc : 1) * sizeof(Value));
    if (!values->items) return 0;
    memcpy(values->items, args, (size_t)argc * sizeof(Value));
    vm->heap.objects[ptr]->type = HEAP_MULTI_VALUE;
    vm->heap.objects[ptr]->opaque.ptr = values;
    *out = (Value){.type = VAL_MULTI_VALUE, .as.ptr = ptr};
    return 1;
}

/* Whether this continuation's snapshot can be put back under the store as it
 * now stands. Checked BEFORE anything is unwound or restored, so the raise
 * below reaches the handlers that are installed at the invocation — a `guard`
 * around the call sees it like any other condition. */
static int vm_continuation_resumable(VM* vm, const VmContinuation* cont) {
    int base = vm->global_top;
    if (base < cont->stack_base) base = cont->stack_base;
    /* A top-level binding established after the capture may have taken a slot
     * the snapshot also covers. Slots at or above the store boundary are
     * restored and slots below it are left alone, so this is only safe while
     * nothing below the boundary is part of a procedure activation the
     * snapshot has to put back: a capture made inside a procedure addresses
     * its locals by absolute slot, and those slots are now store. */
    if (vm->global_top > cont->stack_base && cont->frame_count > 0) {
        char frames[256];
        snprintf(frames, sizeof(frames),
                 "this continuation cannot be re-entered on the bytecode VM: it "
                 "was captured inside a procedure, and %d top-level "
                 "definition(s) written after the capture now occupy slots that "
                 "procedure's activation used. Write the affected top-level "
                 "define(s) above the capture, or run the program on the native "
                 "engine",
                 vm->global_top - cont->stack_base);
        vm_raise_error_msg(vm, frames);
        return 0;
    }
    if (base <= cont->sp) return 1;
    char message[320];
    snprintf(message, sizeof(message),
             "this continuation cannot be re-entered on the bytecode VM: "
             "%d top-level definition(s) written after it was captured now "
             "occupy stack slots above it, and the VM keeps top-level bindings "
             "in the operand stack, so resuming would either overwrite those "
             "bindings or move every later operand. Write the affected "
             "top-level define(s) above the capture, or run the program on the "
             "native engine",
             base - cont->sp);
    vm_raise_error_msg(vm, message);
    return 0;
}

static void vm_continuation_resume(VM* vm, VmContinuation* cont, Value val) {
    if (!vm_coroutine_continuation_gate(vm, cont)) return;
    if (!vm_continuation_resumable(vm, cont)) return;
    if (!vm_reroot_winds(vm, cont)) { vm->error = 1; return; }
    vm_promise_eval_unwind_to(vm, cont->promise_mark);
    if (cont->sp > STACK_SIZE ||
        !vm_ensure_frame_capacity(vm, cont->frame_count)) { vm->error = 1; return; }
    /* Captured region brackets are pinned before a transfer closes them. */
    if (!vm_region_bracket_unwind_pinned(vm, cont->n_region_brackets)) {
        vm->error = 1;
        return;
    }
    vm_restore_continuation_handlers(vm, cont);
    if (vm->error) return;
    /* Every slot the restore is about to rewrite, and every slot above the
     * continuation's stack, stops being this variable's location: a capture
     * reading one keeps the value it last saw instead of the operand the
     * restore puts there. The restore writes from max(global_top,
     * stack_base) up (vm_restore_continuation_stack), and leaves the
     * top-level binding slots below it alone, so captures of those stay
     * open and keep sharing the binding. */
    {
        int restore_base = vm->global_top;
        if (restore_base < cont->stack_base) restore_base = cont->stack_base;
        vm_close_frame_upvalues(vm, restore_base);
    }
    if (!vm_restore_continuation_stack(vm, cont)) return;
    vm->sp = cont->sp; vm->fp = cont->fp;
    vm->frame_count = cont->frame_count;
    vm->pc = cont->pc;
    vm_push(vm, val);
    vm_escape_native_control(vm);
}

static void vm_exec_invoke_cc(VM* vm) {
    /* Invoke a captured continuation with a value */
    Value val = vm_pop(vm);
    Value cont_val = vm_pop(vm);
    if (cont_val.type == VAL_CONTINUATION) {
        VmContinuation* cont = (VmContinuation*)vm->heap.objects[cont_val.as.ptr]->opaque.ptr;
        if (cont) vm_continuation_resume(vm, cont, val);
    }
}

static void vm_exec_push_handler(VM* vm, int32_t operand) {
    if (!vm_ensure_handler_capacity(vm, vm->n_handlers + 1)) { vm->error = 1; return; }
    vm->handler_stack[vm->n_handlers].pc = operand;
    vm->handler_stack[vm->n_handlers].sp = vm->sp;
    vm->handler_stack[vm->n_handlers].fp = vm->fp;
    vm->handler_stack[vm->n_handlers].frame_count = vm->frame_count;
    vm->handler_stack[vm->n_handlers].n_winds = vm->n_winds;
    vm->handler_stack[vm->n_handlers].n_parameter_bindings = vm->n_parameter_bindings;
    vm->handler_stack[vm->n_handlers].promise_mark = vm->promise_eval_head;
    vm->handler_stack[vm->n_handlers].region_handle_mark = eshkol_region_handle_seq_mark();  /* #341 */
    vm->handler_stack[vm->n_handlers].region_bracket_mark = vm->n_region_brackets;
    vm->handler_stack[vm->n_handlers].owner_generation = vm_current_frame_generation(vm);
    vm->handler_stack[vm->n_handlers].tail_retained = 0;
    vm->handler_stack[vm->n_handlers].has_proc = 0;
    vm->handler_stack[vm->n_handlers].running = 0;
    if (!vm_capture_handler_values(vm, &vm->handler_stack[vm->n_handlers])) {
        vm->error = 1;
        return;
    }
    vm->n_handlers++;
}
