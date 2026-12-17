/**
 * @file vm_control.c
 * @brief Non-local control for the bytecode VM: continuation capture and
 *        resumption, dynamic-wind rerooting, and the exception-handler stack.
 *
 * Split out of vm_run.c: the dispatch loop decides WHICH opcode runs, this
 * file owns the VM state a `call/cc`, a `dynamic-wind` or a `guard` has to
 * save and put back.
 *
 * Store and control. Stack slots [0, vm->global_top) are the top-level
 * bindings: the store. Everything at or above the boundary is control state:
 * operands, `let` slots of the running top-level form, procedure frames.
 * R7RS `call/cc` captures the control state and not the store, so a
 * continuation image holds only the slots at or above the boundary, and a
 * re-entry leaves every binding holding whatever the program has since
 * stored in it.
 *
 * The two regions are addressed independently. A binding slot is absolute and
 * never moves. Control is relative to the boundary: procedure frames through
 * fp, and top-level code through vm->control_shift (vm_root_local_index in
 * vm_core.c). A continuation can therefore be re-entered wherever the
 * boundary now stands, however many definitions were written after it was
 * captured: its image is rebased to the current boundary
 * (vm_continuation_rebase), and when the re-entered code reaches a
 * definition again, OP_GLOBAL_MARK stores the new value into the binding's
 * own slot (vm_exec_global_mark), which is the assignment R7RS 5.3.1
 * describes.
 */

/* A continuation snapshots only [global_top, sp): the control state. */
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
    /* Only the main program runs top-level code; a coroutine's image is
     * procedure frames, which carry no shift. */
    cont->control_shift = cont->coroutine_owner ? 0 : vm->control_shift;
    cont->store_committed = vm->store_committed;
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

/* Commit the bindings a top-level form established: OP_GLOBAL_MARK @p n,
 * emitted after every top-level form with the number of binding slots the
 * program has at that point.
 *
 * Running forward, the form's new bindings already sit in their slots
 * directly above the boundary, and the boundary rises over them.
 *
 * In a re-entered form (control_shift > 0) the boundary already stands above
 * those slots, because the definitions ran once before, and the form has
 * just built the new values above the boundary instead. They are stored into
 * the bindings' own slots, so a definition executed again assigns the
 * location it established the first time. Captures opened on the new values
 * follow them, any operands above them slide down, and the shift shrinks by
 * the number of bindings committed; it reaches 0 when the re-entered code
 * arrives at forms that have not run before.
 *
 * Returns 1 on success, 0 with vm->error set.
 */
static int vm_exec_global_mark(VM* vm, int32_t n) {
    if (n < 0 || n > STACK_SIZE || n > vm->sp) {
        fprintf(stderr, "ERROR: OP_GLOBAL_MARK %d out of bounds (sp=%d)\n",
                n, vm->sp);
        vm->error = 1;
        return 0;
    }
    vm->store_committed = 1;
    if (vm->control_shift == 0) {
        if (n > vm->global_top) vm->global_top = n;
        return 1;
    }
    int compiled_base = vm->global_top - vm->control_shift;
    int bound = n - compiled_base;       /* bindings this form established */
    if (bound <= 0) return 1;
    int live = vm->sp - vm->global_top;  /* control slots in use */
    if (n > vm->global_top || bound > live) {
        fprintf(stderr,
                "ERROR: OP_GLOBAL_MARK %d does not match the re-entered "
                "top-level form (boundary=%d shift=%d sp=%d)\n",
                n, vm->global_top, vm->control_shift, vm->sp);
        vm->error = 1;
        return 0;
    }
    int from = vm->global_top;
    int rest = live - bound;
    if (vm->n_open_uvs > 0)
        vm_retarget_open_upvalues(vm, from, bound, compiled_base);
    memmove(vm->stack + compiled_base, vm->stack + from,
            (size_t)bound * sizeof(Value));
    memmove(vm->ad_node_map + compiled_base, vm->ad_node_map + from,
            (size_t)bound * sizeof(vm->ad_node_map[0]));
    if (rest > 0) {
        memmove(vm->stack + from, vm->stack + from + bound,
                (size_t)rest * sizeof(Value));
        memmove(vm->ad_node_map + from, vm->ad_node_map + from + bound,
                (size_t)rest * sizeof(vm->ad_node_map[0]));
    }
    vm->sp = from + rest;
    vm->control_shift -= bound;
    return 1;
}

/* Move a continuation image to the current store boundary. The image holds
 * control state only, and every index in it is either relative to a frame or
 * counted from the boundary it was captured at, so re-entering it above
 * bindings established since is a uniform shift: the stack top, each
 * procedure frame's base, each handler's saved stack positions, and the
 * offset at which the captured top-level code finds its control slots. The
 * root frame's base is 0 and stays 0.
 *
 * The shifted image has to fit in the operand stack (ESHKOL_VM_STACK_SIZE);
 * when it does not, the error is raised to the handlers installed at the
 * invocation. Returns 1 on success, 0 with a condition raised.
 */
static int vm_continuation_rebase(VM* vm, VmContinuation* c) {
    int delta = vm->global_top - c->stack_base;
    if (delta <= 0) return 1;
    if (c->sp > STACK_SIZE - delta) {
        char message[256];
        snprintf(message, sizeof(message),
                 "stack overflow: re-entering this continuation needs %d "
                 "operand slots above %d top-level bindings, and the operand "
                 "stack holds %d (ESHKOL_VM_STACK_SIZE)",
                 c->sp - c->stack_base, vm->global_top, STACK_SIZE);
        vm_raise_error_msg(vm, message);
        return 0;
    }
    c->stack_base += delta;
    c->sp += delta;
    if (!c->coroutine_owner) c->control_shift += delta;
    if (c->fp > 0) c->fp += delta;
    for (int i = 0; i < c->frame_count; ++i)
        if (c->saved_frames[i].return_fp > 0)
            c->saved_frames[i].return_fp += delta;
    for (int i = 0; i < c->n_handlers; ++i) {
        VmExceptionHandler* h = &c->saved_handlers[i];
        h->sp += delta;
        if (h->fp > 0) h->fp += delta;
        h->saved_value_base += delta;
    }
    return 1;
}

/* Put back the control half of a captured continuation: its operand slots
 * and its call frames. The image has been rebased, so its slots start at the
 * current store boundary and nothing below the boundary is written; bindings
 * keep their current values.
 *
 * An image captured before the program's first store mark (stack_base 0, only
 * in bytecode that does not commit its bindings before its first form) still
 * contains binding slots. It is restored in place, from the current boundary
 * up, and vm_continuation_place() has already checked that this is possible.
 *
 * Returns 1 on success, 0 with vm->error set on failure.
 */
static int vm_restore_continuation_stack(VM* vm, const VmContinuation* cont) {
    if (!vm_ensure_frame_capacity(vm, cont->frame_count)) return 0;
    int base = vm->global_top;
    if (base < cont->stack_base) base = cont->stack_base;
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

/* Place a continuation image for re-entry. Checked BEFORE anything is
 * unwound or restored, so a condition raised here reaches the handlers that
 * are installed at the invocation; a `guard` around the call sees it like any
 * other. */
static int vm_continuation_place(VM* vm, VmContinuation* cont) {
    if (cont->coroutine_owner || cont->store_committed)
        return vm_continuation_rebase(vm, cont);
    /* Captured before any store mark: the image starts at slot 0 and holds
     * the program's binding slots as they were. It cannot be moved, and it is
     * restored from the current boundary up, which is only meaningful while
     * no binding established since lies inside it. */
    if (vm->global_top > cont->stack_base && cont->frame_count > 0) {
        vm_raise_error_msg(vm,
            "this continuation was captured before the program committed its "
            "top-level bindings, inside a procedure, and bindings established "
            "since occupy that procedure's slots. Bytecode written by this "
            "release commits its bindings first; recompile the program");
        return 0;
    }
    if (vm->global_top <= cont->sp) return 1;
    vm_raise_error_msg(vm,
        "this continuation was captured before the program committed its "
        "top-level bindings, and bindings established since lie above it. "
        "Bytecode written by this release commits its bindings first; "
        "recompile the program");
    return 0;
}

static void vm_continuation_resume(VM* vm, VmContinuation* cont, Value val) {
    if (!vm_coroutine_continuation_gate(vm, cont)) return;
    if (!vm_continuation_place(vm, cont)) return;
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
     * restore puts there. The restore writes from the store boundary up and
     * leaves the binding slots below it alone, so captures of those stay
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
    vm->control_shift = cont->control_shift;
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

static int vm_callcc_state_valid(VM* vm) {
    if (!vm || vm->sp < 0 || vm->sp > STACK_SIZE ||
        vm->fp < 0 || vm->fp >= STACK_SIZE ||
        vm->global_top < 0 || vm->global_top > vm->sp ||
        vm->frame_count < 0 || vm->frame_count > vm->frame_cap ||
        !vm->frames ||
        vm->n_handlers < 0 || vm->n_handlers > vm->handler_cap ||
        (vm->n_handlers > 0 && !vm->handler_stack) ||
        vm->n_winds < 0 || vm->n_winds > vm->wind_cap ||
        (vm->n_winds > 0 && !vm->wind_stack) ||
        vm->n_parameter_bindings < 0 ||
        vm->n_parameter_bindings > vm->parameter_binding_cap) {
        if (vm) vm->error = 1;
        return 0;
    }
    return 1;
}

static int vm_push_wind(VM* vm, Value before, Value after) {
    if (before.type == VAL_PARAMETER_OBJ || after.type == VAL_PARAMETER_OBJ) {
        fprintf(stderr, "ERROR: OP_WIND_PUSH cannot push parameter bindings directly\n");
        vm->error = 1;
        return 0;
    }
    if (vm->n_winds < 0 || !vm_ensure_wind_capacity(vm, vm->n_winds + 1)) {
        /* A catchable condition: guard and with-exception-handler see it. */
        vm_raise_error_msg(vm, "dynamic-wind: dynamic extent nesting exceeds the supported depth");
        return 0;
    }
    vm->wind_stack[vm->n_winds].before = before;
    vm->wind_stack[vm->n_winds].after = after;
    vm->n_winds++;
    return 1;
}
