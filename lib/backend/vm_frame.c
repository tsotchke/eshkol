/**
 * @file vm_frame.c
 * @brief Call-frame and closure management for the bytecode VM: upvalue
 *        access, closure construction, and the return sequence.
 *
 * Split out of vm_run.c, and shared by both dispatch mechanisms for the same
 * reason as vm_ops.c: these bodies were identical in the computed-goto loop
 * and in the `switch` fallback, so they are defined once and called twice.
 * OP_CALL and OP_TAIL_CALL stay inline in the dispatch loop — their two
 * copies are not equivalent today (they differ in what happens when a
 * continuation object carries a null payload), and unifying them would be a
 * behaviour change rather than a move.
 *
 */

static void vm_exec_get_upvalue(VM* vm, int32_t operand) {
    if (vm->fp <= 0 || vm->fp > STACK_SIZE) {
        fprintf(stderr, "ERROR: OP_GET_UPVALUE with invalid frame pointer fp=%d\n", vm->fp);
        vm->error = 1;
        return;
    }
    Value closure_val = vm->stack[vm->fp - 1];
    if (closure_val.type == VAL_CLOSURE && is_valid_heap_ptr(vm, closure_val.as.ptr) &&
        vm->heap.objects[closure_val.as.ptr]->type == HEAP_CLOSURE) {
        HeapObject* cl = vm->heap.objects[closure_val.as.ptr];
        if (operand >= 0 && operand < cl->closure.n_upvalues) {
            int32_t open_slot = cl->closure.open_slots[operand];
            int node = -1;
            if (vm->active_tape)
                node = (open_slot >= 0 && open_slot < STACK_SIZE)
                    ? vm->ad_node_map[open_slot]
                    : heap_ad_indexed_node(&vm->heap, closure_val.as.ptr,
                                           vm->ad_tape_generation, operand);
            if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = node;
            if (open_slot >= 0 && open_slot < STACK_SIZE)
                vm_push(vm, vm->stack[open_slot]);
            else
                vm_push(vm, cl->closure.upvalues[operand]);
        } else {
            fprintf(stderr, "UPVALUE INDEX OUT OF BOUNDS\n");
            vm_push(vm, NIL_VAL);
        }
    } else {
        vm_push(vm, NIL_VAL);
    }
}

static void vm_exec_set_upvalue(VM* vm, int32_t operand) {
    if (vm->fp <= 0 || vm->fp > STACK_SIZE) {
        fprintf(stderr, "ERROR: OP_SET_UPVALUE with invalid frame pointer fp=%d\n", vm->fp);
        vm->error = 1;
        return;
    }
    Value closure_val = vm->stack[vm->fp - 1];
    if (closure_val.type == VAL_CLOSURE && is_valid_heap_ptr(vm, closure_val.as.ptr) &&
        vm->heap.objects[closure_val.as.ptr]->type == HEAP_CLOSURE) {
        HeapObject* cl = vm->heap.objects[closure_val.as.ptr];
        if (operand >= 0 && operand < cl->closure.n_upvalues) {
            int32_t open_slot = cl->closure.open_slots[operand];
            int val_node = (vm->active_tape && vm->sp > 0 && vm->sp <= STACK_SIZE)
                ? vm->ad_node_map[vm->sp - 1] : -1;
            if (open_slot >= 0 && open_slot < STACK_SIZE) {
                vm->stack[open_slot] = vm_peek(vm, 0);
                vm->ad_node_map[open_slot] = val_node;
            } else {
                cl->closure.upvalues[operand] = vm_peek(vm, 0);
                heap_write_barrier(&vm->heap, closure_val.as.ptr, vm_peek(vm, 0));
                if (vm->active_tape && !heap_ad_indexed_node_set(&vm->heap,
                        closure_val.as.ptr, vm->ad_tape_generation, operand,
                        cl->closure.n_upvalues, val_node)) {
                    vm_raise_error_msg(vm, "reverse-gradient: capture metadata allocation failed");
                    return;
                }
            }
        } else {
            fprintf(stderr, "UPVALUE INDEX OUT OF BOUNDS\n");
        }
    }
    vm_pop(vm);
}

static void vm_exec_close_upvalue(VM* vm, int32_t operand) {
    /* Patch the TOS closure's upvalue[operand] to point to the closure itself */
    Value cl_val = vm_peek(vm, 0);
    if (cl_val.type == VAL_CLOSURE && is_valid_heap_ptr(vm, cl_val.as.ptr) &&
        vm->heap.objects[cl_val.as.ptr]->type == HEAP_CLOSURE) {
        HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
        if (operand >= 0 && operand < cl->closure.n_upvalues) {
            cl->closure.upvalues[operand] = cl_val;
            heap_write_barrier(&vm->heap, cl_val.as.ptr, cl_val);
        }
    }
}

static void vm_exec_closure_with_count(VM* vm, int32_t const_idx,
                                       int32_t n_upvalues) {
    if (const_idx < 0 || const_idx >= vm->n_constants || n_upvalues < 0) {
        fprintf(stderr, "ERROR: invalid OP_CLOSURE operands (constant=%d count=%d)\n",
                const_idx, n_upvalues);
        vm->error = 1;
        return;
    }
    /* The compiler allocates capture storage to exactly this closure's count.
     * The only remaining bound is the signed instruction operand/resource
     * domain; there is no source-level capture-count field to truncate. */
    if (n_upvalues > ESHKOL_VM_MAX_CLOSURE_UPVALUES) {
        fprintf(stderr,
                "ERROR: OP_CLOSURE upvalue count %d exceeds runtime capacity %d "
                "(pc=%d) — refusing to run a program with a corrupted or "
                "build-mismatched closure encoding\n",
                n_upvalues, ESHKOL_VM_MAX_CLOSURE_UPVALUES, vm->pc - 1);
        vm->error = 1; return;
    }
    Value func_const = vm->constants[const_idx];
    int32_t func_pc = (int32_t)func_const.as.i;
    if (func_const.type != VAL_INT || func_pc < 0 || func_pc >= vm->code_len) {
        fprintf(stderr, "ERROR: invalid OP_CLOSURE func_pc %d (code_len=%d)\n",
                func_pc, vm->code_len);
        vm->error = 1;
        return;
    }
    /* Arity packed by the compiler in the high bits of the func-PC constant;
     * low 32 bits are the PC, so PC re-basing on inlining/ESKB load leaves
     * the arity untouched. */
    int32_t clo_arity = vm_func_arity_unpack(func_const.as.i);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_CLOSURE;
    vm->heap.objects[ptr]->closure.func_pc = func_pc;
    vm->heap.objects[ptr]->closure.arity = clo_arity;
    vm->heap.objects[ptr]->closure.n_upvalues = n_upvalues;
    if (n_upvalues > 0) {
        vm->heap.objects[ptr]->closure.upvalues =
            (Value*)vm_alloc(&vm->heap.regions,
                             (size_t)n_upvalues * sizeof(Value));
        vm->heap.objects[ptr]->closure.open_slots =
            (int32_t*)vm_alloc(&vm->heap.regions,
                               (size_t)n_upvalues * sizeof(int32_t));
        if (!vm->heap.objects[ptr]->closure.upvalues ||
            !vm->heap.objects[ptr]->closure.open_slots) {
            fprintf(stderr, "ERROR: closure capture storage allocation failed\n");
            vm->error = 1;
            return;
        }
        for (int i = 0; i < n_upvalues; i++)
            vm->heap.objects[ptr]->closure.open_slots[i] = -1;
    }
    for (int i = n_upvalues - 1; i >= 0; i--) {
        int node = (vm->active_tape && vm->sp > 0 && vm->sp <= STACK_SIZE)
            ? vm->ad_node_map[vm->sp - 1] : -1;
        vm->heap.objects[ptr]->closure.upvalues[i] = vm_pop(vm);
        if (vm->active_tape && !heap_ad_indexed_node_set(&vm->heap, ptr,
                vm->ad_tape_generation, i, n_upvalues, node)) {
            vm_raise_error_msg(vm, "reverse-gradient: capture metadata allocation failed");
            return;
        }
    }
    if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
    vm_push(vm, CLOSURE_VAL(ptr));
}

static void vm_exec_closure(VM* vm, int32_t operand) {
    vm_exec_closure_with_count(vm, operand & 0xFFFF, (operand >> 16) & 0xFF);
}

static void vm_exec_closure_long(VM* vm, int32_t const_idx) {
    if (vm->pc >= vm->code_len || vm->code[vm->pc].op != OP_CLOSURE_COUNT) {
        fprintf(stderr, "ERROR: OP_CLOSURE_LONG missing OP_CLOSURE_COUNT\n");
        vm->error = 1;
        return;
    }
    int32_t n_upvalues = vm->code[vm->pc++].operand;
    vm_exec_closure_with_count(vm, const_idx, n_upvalues);
}

static void vm_exec_return(VM* vm) {
    if (vm_coroutine_return(vm)) return;
    int result_slot = vm->sp - 1;
    int result_node = (vm->active_tape && result_slot >= 0 && result_slot < STACK_SIZE)
        ? vm->ad_node_map[result_slot] : -1;
    Value result = vm_pop(vm);
    if (vm->frame_count > 0) {
        CallFrame* frame = &vm->frames[vm->frame_count - 1];
        if (frame->handler_region_active) {
            /* Keep the returned value rooted while the handler's transient
             * region is evacuated; any value that escapes is rewritten in
             * place before the frame is retired. */
            vm_push(vm, result);
            if (vm->active_tape && vm->sp > 0 && vm->sp <= STACK_SIZE)
                vm->ad_node_map[vm->sp - 1] = result_node;
            if (vm->fp > 0) vm->stack[vm->fp - 1] = NIL_VAL;
            vm_close_handler_region(vm, frame);
            result = vm_pop(vm);
        }
    }
    // A tail transfer intentionally leaves its guard handlers live so a
    // re-raise reaches the next logical activation. Retire only handlers
    // explicitly marked by that transfer and owned by this frame generation;
    // frame_count alone is not an identity and can match an enclosing frame.
    vm_pop_tail_retained_handlers(vm);
    if (vm->frame_count <= 0) {
        if (vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = vm->active_tape ? result_node : -1;
        vm_push(vm, result);
        vm->halted = 1;
        return;
    }
    vm->frame_count--;
    /* The frame's slots, from its callee slot up, are retired here. */
    vm_close_frame_upvalues(vm, vm->fp - 1);
    /* Check for native-call sentinel */
    if (vm->frames[vm->frame_count].return_pc == -1) {
        if (vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = vm->active_tape ? result_node : -1;
        vm_push(vm, result);
        vm->halted = 1;
        return;
    }
    vm->sp = vm->fp - 1;
    vm->fp = vm->frames[vm->frame_count].return_fp;
    vm->pc = vm->frames[vm->frame_count].return_pc;
    if (vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = vm->active_tape ? result_node : -1;
    vm_push(vm, result);
}

/* These guards are shared by both dispatch loops so platform selection cannot
 * change which bytecode indices may touch VM-owned state. */
static int vm_local_slot(VM* vm, int32_t operand, int* slot) {
    if (!vm || operand < 0 || vm->fp < 0 || vm->fp >= STACK_SIZE ||
        operand >= STACK_SIZE - vm->fp) {
        int64_t requested = vm ? (int64_t)vm->fp + operand : operand;
        fprintf(stderr, "LOCAL: index %lld out of bounds [0, %d)\n",
                (long long)requested, STACK_SIZE);
        if (vm) vm->error = 1;
        return 0;
    }
    *slot = vm->fp + operand;
    if (vm->control_shift != 0) {
        /* A re-entered top-level form: its control slots lie above the
         * bindings established since it was captured. */
        int index = vm_root_local_index(vm, operand);
        if (index < 0 || index >= STACK_SIZE) {
            fprintf(stderr, "LOCAL: index %d out of bounds [0, %d)\n",
                    index, STACK_SIZE);
            vm->error = 1;
            return 0;
        }
        *slot = vm->fp + index;
    }
    return 1;
}

static int vm_call_stack_args_valid(VM* vm, int argc) {
    if (!vm || argc < 0 || vm->sp < 0 || vm->sp > STACK_SIZE ||
        argc >= vm->sp) {
        fprintf(stderr,
                "ERROR: CALL stack underflow or invalid depth "
                "(sp=%d argc=%d stack=%d)\n",
                vm ? vm->sp : -1, argc, STACK_SIZE);
        if (vm) vm->error = 1;
        return 0;
    }
    return 1;
}

/* Shared application contract for both interpreter dispatches and native
 * higher-order operations. Arguments and callable are already rooted on the
 * VM stack; positive means enter bytecode, zero means an immediate result. */
static int vm_enter_call(VM* vm, int argc, int32_t return_pc) {
    if (!vm_call_stack_args_valid(vm, argc)) return -1;
    Value func = vm->stack[vm->sp - 1 - argc];

    vm_language_coverage_named_call(vm, func);

    if (func.type == VAL_PARAMETER_OBJ) {
        Value result = vm_parameter_invoke(vm, func, &vm->stack[vm->sp - argc], argc);
        vm->sp -= argc + 1;
        vm_push(vm, result);
        return 0;
    }

    /* Continuation invocation carries the complete value frame. */
    if (func.type == VAL_CONTINUATION) {
        if (!is_valid_heap_ptr(vm, func.as.ptr) ||
            vm->heap.objects[func.as.ptr]->type != HEAP_CONTINUATION) {
            fprintf(stderr, "ERROR: invalid continuation heap reference\n");
            vm->error = 1; return -1;
        }
        Value val;
        if (!vm_continuation_result(vm, &vm->stack[vm->sp - argc], argc, &val)) {
            fprintf(stderr, "ERROR: cannot allocate continuation value frame\n");
            vm->error = 1; return -1;
        }
        VmContinuation* cont = (VmContinuation*)vm->heap.objects[func.as.ptr]->opaque.ptr;
        if (cont) {
            vm_continuation_resume(vm, cont, val);
            return 0;
        }
    }

    HeapObject* cl = vm_callable_closure(vm, func, argc);
    if (!cl) return -1;
    if (cl->closure.func_pc < 0 || cl->closure.func_pc >= vm->code_len) {
        fprintf(stderr, "ERROR: invalid closure func_pc %d (code_len=%d)\n",
                cl->closure.func_pc, vm->code_len);
        vm->error = 1; return -1;
    }

    if (!vm_ensure_frame_capacity(vm, vm->frame_count + 1)) return -1;
    vm->frames[vm->frame_count].return_pc = return_pc;
    vm->frames[vm->frame_count].return_fp = vm->fp;
    vm->frames[vm->frame_count].func_pc = cl->closure.func_pc;
    vm->frames[vm->frame_count].generation = vm_new_frame_generation(vm);
    vm->frames[vm->frame_count].exception_handler_frame =
        (uint8_t)vm->handler_call_pending;
    vm->frames[vm->frame_count].handler_region_bracket_mark =
        vm->handler_region_bracket_mark;
    vm->frames[vm->frame_count].handler_region_active =
        (uint8_t)vm->handler_call_pending;
    vm->handler_call_pending = 0;
    vm->handler_region_bracket_mark = -1;
    vm->frame_count++;

    vm->fp = vm->sp - argc;
    vm->pc = cl->closure.func_pc;
    return 1;
}
