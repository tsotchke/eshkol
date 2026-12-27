/**
 * @file vm_ops.c
 * @brief Value-opcode bodies shared by both of the VM's dispatch
 *        implementations: the numeric-operand guards, the comparison
 *        opcodes, the pair opcodes, the operand-stack shuffle, and the
 *        vector opcodes.
 *
 * vm_run.c implements one interpreter through two dispatch mechanisms — a
 * computed-goto threaded loop on GCC/Clang and a `switch` fallback elsewhere.
 * Every body below was duplicated once per mechanism; each is now defined
 * once here and called from both, so a fix to an opcode cannot land in one
 * dispatch path and miss the other. Opcodes whose two copies are NOT
 * equivalent today are deliberately left inline in vm_run.c rather than
 * unified here, because unifying them would change behaviour.
 *
 * Signalling convention, unchanged from the inline bodies: a handler reports
 * failure by setting vm->error (or vm->halted) and returning; the caller's
 * next dispatch step observes the flag and leaves the loop, exactly as the
 * `goto vm_exit` / `break` it replaced did.
 *
 */

/**
 * @brief Is @p v an EXACT number (integer, bignum, rational, i128)?
 *
 * R7RS exactness decides the division-by-zero policy, so OP_DIV needs it:
 * exact-by-exact-zero is a fatal "division by zero", while a single INEXACT
 * operand makes the whole operation IEEE-754 float division, which must
 * produce +nan.0 / ±inf.0 exactly as the native backend does. Anything
 * non-numeric answers 0 (inexact) so it cannot turn a float division into a
 * spurious error.
 */
static int vm_is_exact_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_BIGNUM ||
           v.type == VAL_RATIONAL || v.type == VAL_I128;
}

/** Return non-zero for every scalar tag accepted by the arithmetic opcodes. */
static int vm_is_arithmetic_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT ||
           v.type == VAL_BIGNUM || v.type == VAL_RATIONAL ||
           v.type == VAL_COMPLEX || v.type == VAL_DUAL ||
           v.type == VAL_HYPER_DUAL || v.type == VAL_I128;
}

/** Raise a catchable type error before an opcode reaches as_number_vm(). */
static int vm_require_arithmetic_numbers(VM* vm, Value a, Value b,
                                         const char* op) {
    char message[96];
    if (vm_is_arithmetic_number(a) && vm_is_arithmetic_number(b)) return 1;
    snprintf(message, sizeof(message), "%s: expected numeric operands", op);
    vm_raise_error_msg(vm, message);
    return 0;
}

/* reverse-gradient's real scalar tape supports int/float/rational/bignum
 * operands. Complex and dual carriers have different derivative contracts and
 * are refused while a reverse tape is active rather than silently projected. */
static int vm_ad_real_scalar(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT ||
           v.type == VAL_RATIONAL || v.type == VAL_BIGNUM;
}

static void vm_ad_record_binary_result(VM* vm, int destination,
        int left_node, int right_node, Value left, Value right,
        int (*record)(AdTape*, int, int)) {
    if (!vm || destination < 0 || destination >= STACK_SIZE) return;
    if (!vm->active_tape) {
        vm->ad_node_map[destination] = -1;
        return;
    }
    vm->ad_node_map[destination] = -1;
    if (left_node == -1 && right_node == -1) return;
    AdTape* tape = (AdTape*)vm->active_tape;
    if (!vm_ad_real_scalar(left) || !vm_ad_real_scalar(right) ||
        !vm_ad_real_scalar(vm->stack[destination])) {
        vm_raise_error_msg(vm,
            "reverse-gradient on the VM supports real scalar arithmetic only; complex/dual carriers are unsupported");
        return;
    }
    if (left_node < -1 || right_node < -1 ||
        left_node >= tape->len || right_node >= tape->len) {
        vm_raise_error_msg(vm, "reverse-gradient: invalid operand tape metadata");
        return;
    }
    int a = left_node >= 0 ? left_node : ad_const(tape, as_number_vm(vm, left));
    int b = right_node >= 0 ? right_node : ad_const(tape, as_number_vm(vm, right));
    if (a < 0 || b < 0) {
        vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed");
        return;
    }
    int result = record(tape, a, b);
    if (result < 0) {
        vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed");
        return;
    }
    vm->ad_node_map[destination] = result;
}

/**
 * @brief The four arithmetic operators, `+ - * /`, on the two values on top
 *        of the operand stack. Pops both and pushes the result.
 *
 * This is the ONLY implementation. OP_ADD/OP_SUB/OP_MUL/OP_DIV call it from
 * both dispatch loops, and so do the first-class procedures `+ - * /` (natives
 * 142-145, which the variadic prelude folds with and which `apply`, `map`,
 * `fold-left`, `reduce` and a procedure-valued variable reach).
 *
 * There used to be three copies. The first-class natives kept their own list
 * of operand types (complex, then rational, then bignum, each added after a
 * defect), which never gained the dual number, the hyper-dual, the i128 or the
 * operand check, and never recorded on the reverse tape. So
 * `(derivative (lambda (a) (fold-left + 0.0 (list (* a 1.0) (* a 2.0)))) 2.0)`
 * was 0 on the VM, as was every gradient through `apply +` (SW-183). The
 * switch-dispatch twin had no reverse-tape recording.
 *
 * Operand order is fixed: complex (which lifts a real carrier, ADR-0025), then
 * dual carriers (hyper-dual, then dual), exact domains (rational), bignum,
 * fixnum and inexact. Failure sets
 * vm->error, per this file's convention.
 */
static void vm_op_arith(VM* vm, char op) {
    int call_sp = vm->sp;
    int b_sp = call_sp - 1, a_sp = call_sp - 2;
    int dispatch_pc = vm->pc;
    Value b = vm_pop(vm), a = vm_pop(vm);
    /* B-9 hot fast paths when no reverse-AD tape is active: handle int/int
     * (+,-,* without overflow) and float/float (+,-,*,/) directly before the
     * multi-tower dispatch below. */
    if (__builtin_expect(!vm->active_tape, 1)) {
        if (a.type == VAL_INT && b.type == VAL_INT && op != '/') {
            int64_t r;
            int overflow = (op == '+') ? __builtin_add_overflow(a.as.i, b.as.i, &r)
                         : (op == '-') ? __builtin_sub_overflow(a.as.i, b.as.i, &r)
                         :               __builtin_mul_overflow(a.as.i, b.as.i, &r);
            if (__builtin_expect(!overflow, 1)) {
                vm_push(vm, INT_VAL(r));
                return;
            }
            vm_bignum_arith(vm, a, b, op);
            return;
        }
        if (a.type == VAL_FLOAT && b.type == VAL_FLOAT) {
            double r = (op == '+') ? (a.as.f + b.as.f)
                     : (op == '-') ? (a.as.f - b.as.f)
                     : (op == '*') ? (a.as.f * b.as.f)
                     :               (a.as.f / b.as.f);
            vm_push(vm, FLOAT_VAL(r));
            return;
        }
    }
    const char* name;
    int i128_id, hyper_id, dual_id, rational_id, complex_id;
    int (*tape_fn)(AdTape*, int, int);
    switch (op) {
        case '+': name = "+"; i128_id = 2103; hyper_id = 1905; dual_id = 373; rational_id = 331; complex_id = 307; tape_fn = ad_add; break;
        case '-': name = "-"; i128_id = 2104; hyper_id = 1906; dual_id = 374; rational_id = 332; complex_id = 308; tape_fn = ad_sub; break;
        case '*': name = "*"; i128_id = 2105; hyper_id = 1907; dual_id = 375; rational_id = 333; complex_id = 309; tape_fn = ad_mul; break;
        case '/': name = "/"; i128_id = 2106; hyper_id = 1908; dual_id = 376; rational_id = 334; complex_id = 310; tape_fn = ad_div; break;
        default:
            fprintf(stderr, "vm_op_arith: unknown operator '%c'\n", op);
            vm->error = 1;
            return;
    }
    if (!vm_require_arithmetic_numbers(vm, a, b, name)) return;
    int a_node = vm->active_tape ? vm->ad_node_map[a_sp] : -1;
    int b_node = vm->active_tape ? vm->ad_node_map[b_sp] : -1;
    if (vm->active_tape && ((AdTape*)vm->active_tape)->allow_complex_intermediates &&
        (a.type == VAL_COMPLEX || b.type == VAL_COMPLEX)) {
        vm_push(vm, a);
        vm_push(vm, b);
        vm_trace_complex_primitive(vm, complex_id, 2);
        return;
    }
    if (vm->active_tape && (!vm_ad_real_scalar(a) || !vm_ad_real_scalar(b))) {
        if (a_sp >= 0 && a_sp < STACK_SIZE) vm->ad_node_map[a_sp] = -1;
        if (b_sp >= 0 && b_sp < STACK_SIZE) vm->ad_node_map[b_sp] = -1;
        vm_raise_error_msg(vm,
            "reverse-gradient on the VM supports real scalar arithmetic only; complex/dual carriers are unsupported");
        return;
    }
    if (vm->active_tape && (a_node < -1 || b_node < -1 ||
        a_node >= ((AdTape*)vm->active_tape)->len ||
        b_node >= ((AdTape*)vm->active_tape)->len)) {
        if (a_sp >= 0 && a_sp < STACK_SIZE) vm->ad_node_map[a_sp] = -1;
        if (b_sp >= 0 && b_sp < STACK_SIZE) vm->ad_node_map[b_sp] = -1;
        vm_raise_error_msg(vm, "reverse-gradient: invalid operand tape metadata");
        return;
    }
    /* SW-09: a heap-boxed i128 read by as_number_vm() is 0.0; route it through
     * the shared i128 kernel so fixed-width wrap semantics agree with native. */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, i128_id);
    }
    /* A complex operand takes the complex path first: its natives lift a real
     * carrier to a complex with a tangent (ADR-0025), where the dual path
     * would read the complex as a real number. */
    else if (a.type == VAL_COMPLEX || b.type == VAL_COMPLEX) { vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, complex_id); }
    else if (a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL) { vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, hyper_id); }
    else if (a.type == VAL_DUAL || b.type == VAL_DUAL)       { vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, dual_id); }
    else if (a.type == VAL_RATIONAL || b.type == VAL_RATIONAL) { vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, rational_id); }
    else if (op == '/' && a.type == VAL_INT && b.type == VAL_INT) {
        /* exact/exact -> exact result (R7RS): native 334 (rational div) reduces
         * the fraction and collapses denom==1 back to an integer, so (/ 1 3) is
         * 1/3 and (/ 6 3) is 2 rather than an inexact float. */
        /* Native 334 also raises a catchable exact-zero condition. */
        vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 334);
    }
    /* A bignum must reach the bignum domain: as_number() reads a heap pointer's
     * .as.i and answers 0.0, so the double path would silently produce 0. */
    else if (vm_either_bignum(a, b)) { vm_bignum_arith(vm, a, b, op); }
    else if (a.type == VAL_INT && b.type == VAL_INT) {
        int64_t r; int overflow;
        if (op == '+')      overflow = __builtin_add_overflow(a.as.i, b.as.i, &r);
        else if (op == '-') overflow = __builtin_sub_overflow(a.as.i, b.as.i, &r);
        else                overflow = __builtin_mul_overflow(a.as.i, b.as.i, &r);
        if (overflow) vm_bignum_arith(vm, a, b, op); else vm_push(vm, INT_VAL(r));
    } else {
        double av = as_number_vm(vm, a), bv = as_number_vm(vm, b), r;
        if (op == '/') {
            /* Only EXACT-by-exact-zero is an error. With any inexact operand
             * this is IEEE-754 division and yields +nan.0 / +-inf.0 like native
             * (tests/vm_parity/corpus/37_float_div_zero.esk). */
            if (bv == 0 && vm_is_exact_number(a) && vm_is_exact_number(b)) {
                vm_raise_error_msg(vm, "DIVIDE BY ZERO"); return;
            }
            r = av / bv;
        } else {
            r = (op == '+') ? av + bv : (op == '-') ? av - bv : av * bv;
        }
        vm_push(vm, number_val_contagious(a, b, r));
    }
    if (vm->error || vm->pc != dispatch_pc || vm->sp != call_sp - 1) return;
    vm_ad_record_binary_result(vm, a_sp, a_node, b_node, a, b, tape_fn);
    vm->ad_node_map[b_sp] = -1;
}


/* vm_either_ad_carrier() lives in vm_native.c, next to vm_either_exact_wide()
 * and vm_bignum_compare_vals() which it must be checked ahead of; vm_ops.c is
 * #included after vm_native.c (see eshkol_vm.c) so it is already in scope
 * here. See its doc comment there for the full SW-158 rationale. */

static void vm_exec_eq(VM* vm) {
    Value b = vm_pop(vm), a = vm_pop(vm);
    if (!vm_require_arithmetic_numbers(vm, a, b, "=")) return;
    /* Generic comparison over i128 uses the shared fixed-width kernel rather
     * than as_number_vm(), which cannot inspect the boxed 128-bit payload. */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b);
        vm_dispatch_native(vm, 2112);
        return;
    }
    if (vm_either_ad_carrier(a, b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm, a) == as_number_vm(vm, b))); return; }
    if (vm_either_exact_wide(a, b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm, a, b) == 0)); return; }
    if (a.type == VAL_INT && b.type == VAL_INT) { vm_push(vm, BOOL_VAL(a.as.i == b.as.i)); return; }
    vm_push(vm, BOOL_VAL(as_number_vm(vm, a) == as_number_vm(vm, b)));
}

static void vm_exec_lt(VM* vm) {
    Value b = vm_pop(vm), a = vm_pop(vm);
    if (!vm_require_arithmetic_numbers(vm, a, b, "<")) return;
    /* SW-09b: see vm_exec_eq(). */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b);
        vm_dispatch_native(vm, 2113);
        return;
    }
    if (vm_either_ad_carrier(a, b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm, a) <  as_number_vm(vm, b))); return; }
    if (vm_either_exact_wide(a, b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm, a, b) <  0)); return; }
    if (a.type == VAL_INT && b.type == VAL_INT) { vm_push(vm, BOOL_VAL(a.as.i <  b.as.i)); return; }
    vm_push(vm, BOOL_VAL(as_number_vm(vm, a) <  as_number_vm(vm, b)));
}

static void vm_exec_gt(VM* vm) {
    Value b = vm_pop(vm), a = vm_pop(vm);
    if (!vm_require_arithmetic_numbers(vm, a, b, ">")) return;
    /* SW-09b: see vm_exec_eq(). */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b);
        vm_dispatch_native(vm, 2114);
        return;
    }
    if (vm_either_ad_carrier(a, b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm, a) >  as_number_vm(vm, b))); return; }
    if (vm_either_exact_wide(a, b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm, a, b) >  0)); return; }
    if (a.type == VAL_INT && b.type == VAL_INT) { vm_push(vm, BOOL_VAL(a.as.i >  b.as.i)); return; }
    vm_push(vm, BOOL_VAL(as_number_vm(vm, a) >  as_number_vm(vm, b)));
}

static void vm_exec_le(VM* vm) {
    Value b = vm_pop(vm), a = vm_pop(vm);
    if (!vm_require_arithmetic_numbers(vm, a, b, "<=")) return;
    /* SW-09b: see vm_exec_eq(). */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b);
        vm_dispatch_native(vm, 2115);
        return;
    }
    if (vm_either_ad_carrier(a, b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm, a) <= as_number_vm(vm, b))); return; }
    if (vm_either_exact_wide(a, b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm, a, b) <= 0)); return; }
    if (a.type == VAL_INT && b.type == VAL_INT) { vm_push(vm, BOOL_VAL(a.as.i <= b.as.i)); return; }
    vm_push(vm, BOOL_VAL(as_number_vm(vm, a) <= as_number_vm(vm, b)));
}

static void vm_exec_ge(VM* vm) {
    Value b = vm_pop(vm), a = vm_pop(vm);
    if (!vm_require_arithmetic_numbers(vm, a, b, ">=")) return;
    /* SW-09b: see vm_exec_eq(). */
    if (a.type == VAL_I128 || b.type == VAL_I128) {
        vm_push(vm, a); vm_push(vm, b);
        vm_dispatch_native(vm, 2116);
        return;
    }
    if (vm_either_ad_carrier(a, b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm, a) >= as_number_vm(vm, b))); return; }
    if (vm_either_exact_wide(a, b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm, a, b) >= 0)); return; }
    if (a.type == VAL_INT && b.type == VAL_INT) { vm_push(vm, BOOL_VAL(a.as.i >= b.as.i)); return; }
    vm_push(vm, BOOL_VAL(as_number_vm(vm, a) >= as_number_vm(vm, b)));
}

static void vm_exec_cons(VM* vm) {
    /* Compiler ABI pushes cdr first, then car; vm_pop therefore reads car
     * from sp-1 and cdr from sp-2. Keep metadata aligned with those values. */
    int car_sp = vm->sp - 1, cdr_sp = vm->sp - 2;
    int car_node = (car_sp >= 0 && car_sp < STACK_SIZE) ? vm->ad_node_map[car_sp] : -1;
    int cdr_node = (cdr_sp >= 0 && cdr_sp < STACK_SIZE) ? vm->ad_node_map[cdr_sp] : -1;
    Value car = vm_pop(vm), cdr = vm_pop(vm);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_CONS;
    vm->heap.objects[ptr]->cons.car = car;
    vm->heap.objects[ptr]->cons.cdr = cdr;
    if (vm->active_tape && !heap_ad_pair_nodes_set(&vm->heap, ptr,
            vm->ad_tape_generation, car_node, cdr_node)) {
        vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
        return;
    }
    if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
    vm_push(vm, PAIR_VAL(ptr));
}

static void vm_exec_car(VM* vm) {
    Value pair = vm_pop(vm);
    if (pair.type != VAL_PAIR) {
        vm_raise_error_msg(vm, "car: argument is not a pair");
        return;
    }
    HeapObject* object = vm->heap.objects[pair.as.ptr];
    if (vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = vm->active_tape
            ? heap_ad_pair_field_node(&vm->heap, pair.as.ptr, vm->ad_tape_generation, 0) : -1;
    vm_push(vm, object->cons.car);
}

static void vm_exec_cdr(VM* vm) {
    Value pair = vm_pop(vm);
    if (pair.type != VAL_PAIR) {
        vm_raise_error_msg(vm, "cdr: argument is not a pair");
        return;
    }
    HeapObject* object = vm->heap.objects[pair.as.ptr];
    if (vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = vm->active_tape
            ? heap_ad_pair_field_node(&vm->heap, pair.as.ptr, vm->ad_tape_generation, 1) : -1;
    vm_push(vm, object->cons.cdr);
}

static void vm_exec_set_car(VM* vm) {
    int pair_sp = vm->sp - 2, value_sp = vm->sp - 1;
    Value val = vm_pop(vm), pair = vm_pop(vm);
    if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr) &&
        is_heap_type(vm, pair, HEAP_CONS)) {
        int node = vm->active_tape && value_sp >= 0 && value_sp < STACK_SIZE
            ? vm->ad_node_map[value_sp] : -1;
        if (vm->active_tape && node >= 0 && !vm_ad_real_scalar(val)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair field contains an unsupported tracked value");
            return;
        }
        vm->heap.objects[pair.as.ptr]->cons.car = val;
        heap_write_barrier(&vm->heap, pair.as.ptr, val);
        if (vm->active_tape && !heap_ad_pair_field_set(&vm->heap, pair.as.ptr,
                vm->ad_tape_generation, 0, node)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
            return;
        }
    }
    if (pair_sp >= 0 && pair_sp < STACK_SIZE) vm->ad_node_map[pair_sp] = -1;
    vm_push(vm, (Value){.type = VAL_VOID});  /* ADR-0024: unspecified */
}

static void vm_exec_set_cdr(VM* vm) {
    int pair_sp = vm->sp - 2, value_sp = vm->sp - 1;
    Value val = vm_pop(vm), pair = vm_pop(vm);
    if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr) &&
        is_heap_type(vm, pair, HEAP_CONS)) {
        int node = vm->active_tape && value_sp >= 0 && value_sp < STACK_SIZE
            ? vm->ad_node_map[value_sp] : -1;
        if (vm->active_tape && node >= 0 && !vm_ad_real_scalar(val)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair field contains an unsupported tracked value");
            return;
        }
        vm->heap.objects[pair.as.ptr]->cons.cdr = val;
        heap_write_barrier(&vm->heap, pair.as.ptr, val);
        if (vm->active_tape && !heap_ad_pair_field_set(&vm->heap, pair.as.ptr,
                vm->ad_tape_generation, 1, node)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
            return;
        }
    }
    if (pair_sp >= 0 && pair_sp < STACK_SIZE) vm->ad_node_map[pair_sp] = -1;
    vm_push(vm, (Value){.type = VAL_VOID});  /* ADR-0024: unspecified */
}

static void vm_exec_popn(VM* vm, int32_t operand) {
    int n = operand;
    if (vm->frame_count > 0 && n > vm->sp - vm->fp - 1) {
        /* Older case-lambda images counted consumed arity operands as
         * locals in the cleanup immediately before RETURN. The result on
         * top is valid; only this frame's live slots can be retired. */
        if (vm->sp > vm->fp && vm->pc < vm->code_len && vm->code[vm->pc].op == OP_RETURN)
            n = vm->sp - vm->fp - 1;
        else {
            vm_raise_error_msg(vm, "scope cleanup exceeds the current call frame");
            return;
        }
    }
    if (n > 0 && vm->sp > n) {
        /* The n slots beneath the result are this scope's locals; a closure
         * still reading one of them keeps its last value (SW-190). */
        if (vm->n_open_uvs > 0) vm_close_open_upvalues_from(vm, vm->sp - 1 - n);
        Value top = vm->stack[vm->sp - 1];
        int node = vm->active_tape ? vm->ad_node_map[vm->sp - 1] : -1;
        vm->sp -= n;
        vm->stack[vm->sp - 1] = top;
        vm->ad_node_map[vm->sp - 1] = node;
    }
}

/* Numeric reader literals use binary64 tensor cells in the native runtime.
 * Keep that cell exactness in the VM's reader-vector carrier too. Ordinary
 * constructed/quoted vectors retain their integer cells. The large literal
 * builder calls this after filling its otherwise ordinary vector. */
static void vm_reader_tensor_float_integer_cells(VmVector* vec) {
    if (!vec) return;
    for (int i = 0; i < vec->len; ++i)
        if (vec->items[i].type == VAL_INT)
            vec->items[i] = FLOAT_VAL((double)vec->items[i].as.i);
}

static void vm_exec_vec_create(VM* vm, int32_t operand) {
    /* A negative operand is the reader-only numeric tensor-literal form:
     * -(count + 1). Existing vector construction continues to use count >= 0.
     * Decode in int64 so INT32_MIN cannot overflow during negation. */
    int tensor_literal = operand < 0;
    int64_t decoded_count = tensor_literal ? -(int64_t)operand - 1 : operand;
    if (decoded_count > INT32_MAX) {
        vm_raise_error_msg(vm, "vector: size is outside the representable range");
        return;
    }
    int count = (int)decoded_count;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vec) { vm->error = 1; return; }
    vec->len = count;
    vec->cap = count;
    vec->items = (Value*)vm_alloc(&vm->heap.regions, count * sizeof(Value));
    if (!vec->items && count > 0) { vm->error = 1; return; }
    for (int i = count - 1; i >= 0; i--) {
        int node = vm->active_tape && vm->sp > 0 ? vm->ad_node_map[vm->sp-1] : -1;
        vec->items[i] = vm_pop(vm);
        if (node >= 0 && !heap_ad_indexed_node_set(&vm->heap, ptr, vm->ad_tape_generation,
                                                   i, count, node)) {
            vm_raise_error_msg(vm, "vector: tape metadata allocation failed");
            return;
        }
    }
    if (vm->active_tape && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
    vm->heap.objects[ptr]->opaque.ptr = vec;
    if (tensor_literal) {
        vm_reader_tensor_float_integer_cells(vec);
        vm->heap.objects[ptr]->opaque.subtype = VM_SUBTYPE_TENSOR_LITERAL;
    }
    vm_push(vm, (Value){.type = VAL_VECTOR, .as.ptr = ptr});
}

static void vm_exec_vec_ref(VM* vm) {
    Value idx = vm_pop(vm), vec_val = vm_pop(vm);
    if (vec_val.type == VAL_TENSOR) {
        /* SW-26: e.g. (vector-ref (fg-marginal fg 0) 0). */
        vm_vecref_tensor_path(vm, vec_val, idx);
        return;
    }
    if (!vm_require_container(vm, vec_val, VM_CONTAINER_VECTOR | VM_CONTAINER_TENSOR, "vector-ref", "a vector or tensor")) return;
    VmVector* vec = (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr;
    if (!vec || idx.type != VAL_INT || idx.as.i < 0 || idx.as.i >= (int64_t)vec->len) {
        vm_raise_error_msg(vm, "vector-ref: index out of bounds");
        return;
    }
    int i = (int)idx.as.i;
    if (vm->active_tape && vm->sp < STACK_SIZE) {
        vm->ad_node_map[vm->sp] = heap_ad_indexed_node(&vm->heap, vec_val.as.ptr,
                                                        vm->ad_tape_generation, i);
    }
    vm_push(vm, vec->items[i]);
}

static void vm_exec_vec_set(VM* vm) {
    int node = vm->active_tape && vm->sp > 0 ? vm->ad_node_map[vm->sp-1] : -1;
    Value val = vm_pop(vm), idx = vm_pop(vm), vec_val = vm_pop(vm);
    if (!vm_require_container(vm, vec_val, VM_CONTAINER_VECTOR | VM_CONTAINER_TENSOR, "vector-set!", "a vector or tensor")) return;
    if (vec_val.type == VAL_VECTOR) {
        VmVector* vec = (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr;
        if (!vec || idx.type != VAL_INT || idx.as.i < 0 || idx.as.i >= (int64_t)vec->len) {
            vm_raise_error_msg(vm, "vector-set!: index out of bounds");
            return;
        }
        int i = (int)idx.as.i;
        if (vm->heap.objects[vec_val.as.ptr]->opaque.subtype ==
                VM_SUBTYPE_TENSOR_LITERAL && val.type == VAL_INT)
            val = FLOAT_VAL((double)val.as.i);
        if (vm->active_tape) {
            if (!heap_ad_indexed_node_set(&vm->heap, vec_val.as.ptr, vm->ad_tape_generation,
                                          i, vec->len, node)) {
                vm_raise_error_msg(vm, "vector-set!: tape metadata allocation failed");
                return;
            }
            if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        }
        vec->items[i] = val;
        heap_write_barrier(&vm->heap, vec_val.as.ptr, val);
        /* Reader-origin numeric literals retain tensor? while every stored
         * value remains numeric. Once a successful general-vector store puts
         * a non-number in one, the native carrier has promoted to a vector;
         * drop the reader marker so tensor? follows that same transition.
         * vector-copy! and vector-append use this opcode through the prelude,
         * so they inherit the same rule. */
        if (vm->heap.objects[vec_val.as.ptr]->type == HEAP_VECTOR &&
            vm->heap.objects[vec_val.as.ptr]->opaque.subtype ==
                VM_SUBTYPE_TENSOR_LITERAL && !vm_is_arithmetic_number(val))
            vm->heap.objects[vec_val.as.ptr]->opaque.subtype = 0;
    } else if (vec_val.type == VAL_TENSOR) {
        /* SW-26 sibling gap. */
        if (!vm_vecset_tensor_path(vm, vec_val, idx, val, node)) return;
    }
    vm_push(vm, (Value){.type = VAL_VOID});  /* ADR-0024: unspecified */
}

/* The compiler's large reader-literal path marks its final OP_VEC_SET with
 * operand 1. Preserve vm_exec_vec_set's one-argument interface because the
 * first-class native vector-set! dispatch shares it. */
static void vm_exec_vec_set_with_literal_marker(VM* vm, int32_t operand) {
    Value vec_val = vm->sp >= 3 ? vm->stack[vm->sp - 3] : NIL_VAL;
    vm_exec_vec_set(vm);
    if (operand == 1 && !vm->error && vec_val.type == VAL_VECTOR &&
        is_valid_heap_ptr(vm, vec_val.as.ptr) && vm->heap.objects[vec_val.as.ptr] &&
        vm->heap.objects[vec_val.as.ptr]->type == HEAP_VECTOR) {
        vm_reader_tensor_float_integer_cells(
            (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr);
        vm->heap.objects[vec_val.as.ptr]->opaque.subtype = VM_SUBTYPE_TENSOR_LITERAL;
    }
}

static void vm_exec_vec_len(VM* vm) {
    Value vec_val = vm_pop(vm);
    if (!vm_require_container(vm, vec_val, VM_CONTAINER_VECTOR | VM_CONTAINER_TENSOR, "vector-length", "a vector or tensor")) return;
    if (vec_val.type == VAL_VECTOR) {
        VmVector* vec = (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr;
        vm_push(vm, INT_VAL(vec ? vec->len : 0));
    } else if (vec_val.type == VAL_TENSOR) {
        /* SW-26 sibling gap. */
        vm_push(vm, INT_VAL(vm_veclen_tensor_path(vm, vec_val)));
    }
}

/* string-ref / string-length: the one implementation behind both the inline
 * opcodes (OP_STR_REF / OP_STR_LEN) and the first-class natives (551 / 550). */
static void vm_exec_str_ref(VM* vm) {
    Value idx = vm_pop(vm), str_val = vm_pop(vm);
    if (!vm_require_container(vm, str_val, VM_CONTAINER_STRING, "string-ref", "a string")) return;
    VmString* s = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
    /* R7RS 6.7 + parity contract: out of range is a catchable error. */
    if (!s || idx.type != VAL_INT || idx.as.i < 0 || idx.as.i >= (int64_t)s->char_len) {
        vm_raise_error_msg(vm, "string-ref: index out of bounds");
        return;
    }
    int i = (int)idx.as.i;
    /* R7RS string-ref returns a character, not its integer code. */
    vm_push(vm, (Value){.type = VAL_CHAR, .as.i = vm_string_ref(s, i)});
}

static void vm_exec_str_len(VM* vm) {
    Value str_val = vm_pop(vm);
    if (!vm_require_container(vm, str_val, VM_CONTAINER_STRING, "string-length", "a string")) return;
    VmString* s = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
    vm_push(vm, INT_VAL(s ? vm_string_length(s) : 0));
}

/* Unary negate / abs on a boxed numeric carrier, shared by the threaded
 * lbl_NEG/lbl_ABS handlers and their switch-dispatch twins in vm_run.c so the
 * two loops cannot drift apart again (SW-40). Returns 1 when @p a was handled
 * (its result pushed, or an error raised).
 *
 * A complex number used to fall through to the double path, which reads the
 * heap pointer as 0.0: (- 1+2i) answered -0.0 and (abs 3+4i) answered 0. The
 * negation is the complex one, carriers and all; abs is defined on the reals
 * only and raises, as native does. */
static int vm_unary_sign_carrier(VM* vm, Value a, int is_abs) {
    if (a.type == VAL_COMPLEX) {
        if (is_abs) {
            vm_raise_error_msg(vm, "abs: argument is a complex number and abs is defined on the reals only (use magnitude for |z|)");
            return 1;
        }
        vm_push(vm, INT_VAL(0)); vm_push(vm, a); vm_dispatch_native(vm, 308);
        return 1;
    }
    if (a.type == VAL_HYPER_DUAL) { vm_push(vm, a); vm_dispatch_native(vm, is_abs ? 1916 : 1909); return 1; }
    if (a.type == VAL_DUAL) { vm_push(vm, a); vm_dispatch_native(vm, is_abs ? 383 : 384); return 1; }
    if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, is_abs ? 336 : 335); return 1; }
    return 0;
}
