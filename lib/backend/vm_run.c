#include "vm_integer_arithmetic.h"

/* Shared i128 boxing helpers are defined by vm_native.c, which is included
 * before this interpreter in the VM unity build. */
extern __int128 vm_unbox_i128(VM* vm, Value v);
extern void vm_push_i128(VM* vm, __int128 value);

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
    return 1;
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

/**
 * @file vm_run.c
 * @brief The bytecode interpreter's DISPATCH LOOP: fetch, decode, and route
 *        every opcode to its body.
 *
 * One interpreter, two dispatch mechanisms. On GCC/Clang each opcode handler
 * ends by jumping directly to the next handler through a label-address table
 * (computed-goto threading), which avoids the switch statement's bounds check
 * and indirect branch; every other compiler gets the plain `switch` loop
 * below the `#else`.
 *
 * The opcode bodies themselves live beside this file, one module per
 * responsibility, so that a fix to an opcode lands once instead of once per
 * dispatch mechanism:
 *
 *   vm_ops.c        numeric-operand guards, comparison, pair, vector and
 *                   operand-stack opcodes
 *   vm_frame.c      upvalue access, closure construction, the return sequence
 *   vm_control.c    continuation capture/resume, dynamic-wind rerooting,
 *                   the exception-handler stack
 *   vm_limits.c     the runaway-instruction guard and timeout checkpoint
 *   vm_lifecycle.c  vm_create()/vm_free() and the test-program assembler
 *   vm_native.c     the native-call trampoline OP_NATIVE_CALL dispatches to
 *
 * What stays inline here is what the two dispatch mechanisms do NOT share:
 * the arithmetic opcodes (only the threaded path records reverse-mode AD tape
 * nodes), the local-variable, string-accessor, call and call/cc bodies, and
 * the loop's own control flow.
 */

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

void vm_run(VM* vm) {
    VmNativeEscape escape;
    escape.previous = vm->native_escape_context;
    escape.frame_floor = escape.previous ? vm->frame_count : 0;
    escape.frame_generation = escape.frame_floor > 0 ?
        vm->frames[escape.frame_floor - 1].generation : 0;
    escape.native_depth = vm->native_call_depth;
    escape.ad_live_passes = vm->ad_live_passes;
    escape.active_tape = vm->active_tape;
    vm->native_escape_context = &escape;
    if (setjmp(escape.destination) != 0) {
        /* A handled raise or continuation crossed one or more native C
         * helper frames. Resume the nearest still-owning interpreter loop
         * from the restored VM state, preserving its native callback depth. */
        vm->native_call_depth = escape.native_depth;
        vm->ad_live_passes = escape.ad_live_passes;
        vm->active_tape = escape.active_tape;
        vm->halted = 0;
        vm->error = 0;
    }
#if (defined(__GNUC__) || defined(__clang__)) && \
    !defined(ESHKOL_VM_FORCE_SWITCH_DISPATCH)
/* =========================================================================
 * Computed-goto (threaded) dispatch — GCC/Clang only.
 *
 * Each handler ends with DISPATCH() which fetches the next instruction and
 * jumps directly to its handler via the dispatch_table, eliminating the
 * switch overhead (an explicit opcode bounds check followed by a single
 * indirect goto, without a compiler-generated switch jump table).
 * ========================================================================= */

    static void* dispatch_table[OP_COUNT] = {
        [OP_NOP]           = &&lbl_NOP,
        [OP_CONST]         = &&lbl_CONST,
        [OP_NIL]           = &&lbl_NIL,
        [OP_TRUE]          = &&lbl_TRUE,
        [OP_FALSE]         = &&lbl_FALSE,
        [OP_POP]           = &&lbl_POP,
        [OP_DUP]           = &&lbl_DUP,
        [OP_ADD]           = &&lbl_ADD,
        [OP_SUB]           = &&lbl_SUB,
        [OP_MUL]           = &&lbl_MUL,
        [OP_DIV]           = &&lbl_DIV,
        [OP_MOD]           = &&lbl_MOD,
        [OP_NEG]           = &&lbl_NEG,
        [OP_ABS]           = &&lbl_ABS,
        [OP_EQ]            = &&lbl_EQ,
        [OP_LT]            = &&lbl_LT,
        [OP_GT]            = &&lbl_GT,
        [OP_LE]            = &&lbl_LE,
        [OP_GE]            = &&lbl_GE,
        [OP_NOT]           = &&lbl_NOT,
        [OP_GET_LOCAL]     = &&lbl_GET_LOCAL,
        [OP_SET_LOCAL]     = &&lbl_SET_LOCAL,
        [OP_GET_UPVALUE]   = &&lbl_GET_UPVALUE,
        [OP_SET_UPVALUE]   = &&lbl_SET_UPVALUE,
        [OP_CLOSURE]       = &&lbl_CLOSURE,
        [OP_CLOSURE_LONG]  = &&lbl_CLOSURE_LONG,
        [OP_CLOSURE_COUNT] = &&lbl_CLOSURE_COUNT,
        [OP_CALL]          = &&lbl_CALL,
        [OP_TAIL_CALL]     = &&lbl_TAIL_CALL,
        [OP_TAIL_CALL_POPN] = &&lbl_TAIL_CALL,
        [OP_RETURN]        = &&lbl_RETURN,
        [OP_JUMP]          = &&lbl_JUMP,
        [OP_JUMP_IF_FALSE] = &&lbl_JUMP_IF_FALSE,
        [OP_LOOP]          = &&lbl_LOOP,
        [OP_CONS]          = &&lbl_CONS,
        [OP_CAR]           = &&lbl_CAR,
        [OP_CDR]           = &&lbl_CDR,
        [OP_NULL_P]        = &&lbl_NULL_P,
        [OP_PRINT]         = &&lbl_PRINT,
        [OP_HALT]          = &&lbl_HALT,
        [OP_NATIVE_CALL]   = &&lbl_NATIVE_CALL,
        [OP_CLOSE_UPVALUE] = &&lbl_CLOSE_UPVALUE,
        [OP_VEC_CREATE]    = &&lbl_VEC_CREATE,
        [OP_VEC_REF]       = &&lbl_VEC_REF,
        [OP_VEC_SET]       = &&lbl_VEC_SET,
        [OP_VEC_LEN]       = &&lbl_VEC_LEN,
        [OP_STR_REF]       = &&lbl_STR_REF,
        [OP_STR_LEN]       = &&lbl_STR_LEN,
        [OP_PAIR_P]        = &&lbl_PAIR_P,
        [OP_NUM_P]         = &&lbl_NUM_P,
        [OP_STR_P]         = &&lbl_STR_P,
        [OP_BOOL_P]        = &&lbl_BOOL_P,
        [OP_PROC_P]        = &&lbl_PROC_P,
        [OP_VEC_P]         = &&lbl_VEC_P,
        [OP_SET_CAR]       = &&lbl_SET_CAR,
        [OP_SET_CDR]       = &&lbl_SET_CDR,
        [OP_POPN]          = &&lbl_POPN,
        [OP_OPEN_CLOSURE]  = &&lbl_NOP,
        [OP_CALLCC]        = &&lbl_CALLCC,
        [OP_INVOKE_CC]     = &&lbl_INVOKE_CC,
        [OP_PUSH_HANDLER]  = &&lbl_PUSH_HANDLER,
        [OP_POP_HANDLER]   = &&lbl_POP_HANDLER,
        [OP_GET_EXN]       = &&lbl_GET_EXN,
        [OP_PACK_REST]     = &&lbl_PACK_REST,
        [OP_WIND_PUSH]     = &&lbl_WIND_PUSH,
        [OP_WIND_POP]      = &&lbl_WIND_POP,
        [OP_VOID]          = &&lbl_VOID,
        [OP_LANGUAGE_COVERAGE] = &&lbl_LANGUAGE_COVERAGE,
        [OP_LANGUAGE_COVERAGE_CALL] = &&lbl_LANGUAGE_COVERAGE_CALL,
        [OP_LANGUAGE_COVERAGE_FORM] = &&lbl_LANGUAGE_COVERAGE_FORM,
        [OP_LANGUAGE_COVERAGE_READ] = &&lbl_LANGUAGE_COVERAGE_READ,
        [OP_GLOBAL_MARK]   = &&lbl_GLOBAL_MARK,
        [OP_RAISE_SECONDARY] = &&lbl_RAISE_SECONDARY,
    };

    #define DISPATCH() do { \
        if (vm->halted || vm->error || vm->pc < 0 || vm->pc >= vm->code_len) goto vm_exit; \
        if (!vm_embed_step(vm)) goto vm_exit; \
        if (--vm_check_budget == 0) { \
            vm_check_budget = VM_CHECK_INTERVAL; \
            if (!vm_limits_checkpoint(vm, &vm->insns_executed, vm_max_insn)) \
                goto vm_exit; \
        } \
        instr = vm->code[vm->pc++]; \
        if (instr.op != OP_LANGUAGE_COVERAGE_READ) vm->language_coverage_load_pc = 0; \
        if (instr.op >= OP_COUNT) { \
            fprintf(stderr, "UNKNOWN OPCODE %u\n", (unsigned)instr.op); \
            vm->error = 1; \
            goto vm_exit; \
        } \
        goto *dispatch_table[instr.op]; \
    } while(0)

    Instr instr;
    /* budget lives on the VM (vm->insns_executed) so it survives the
     * native-escape longjmp a continuation invoke performs; as a local it
     * reset to 0 on every re-entry and the runaway guard never tripped. */
    const uint64_t vm_max_insn = g_eshkol_vm_max_insn;
    unsigned vm_check_budget = VM_CHECK_INTERVAL;
    DISPATCH();

    /* --- Constants & Stack --- */

    lbl_NOP:
        DISPATCH();

    lbl_CONST:
        if (instr.operand < 0 || instr.operand >= vm->n_constants) {
            fprintf(stderr, "INVALID CONSTANT INDEX %d\n", instr.operand);
            vm->error = 1; goto vm_exit;
        }
        /* A literal constant is never a tape node; clear any stale mapping on
         * its slot so reverse-mode AD treats it as an ad_const operand rather
         * than reusing a prior node index left in ad_node_map (only when a tape
         * is active — a NULL check keeps non-AD execution untouched). */
        if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = -1;
        vm_push(vm, vm->constants[instr.operand]);
        DISPATCH();

    lbl_NIL:   vm_push(vm, NIL_VAL);     DISPATCH();
    lbl_TRUE:  vm_push(vm, BOOL_VAL(1)); DISPATCH();
    lbl_FALSE: vm_push(vm, BOOL_VAL(0)); DISPATCH();
    lbl_POP:   vm_pop(vm);               DISPATCH();
    lbl_DUP: {
        if (vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = vm->active_tape && vm->sp > 0
                ? vm->ad_node_map[vm->sp - 1] : -1;
        vm_push(vm, vm_peek(vm, 0)); DISPATCH(); }

    /* --- Arithmetic ---
     *
     * Reverse-mode AD tracing: when vm->active_tape is set, binary/unary
     * operations record on the Wengert tape in addition to computing values.
     * ad_node_map[stack_slot] tracks which tape node corresponds to each
     * stack value (-1 = untracked). Untracked operands that interact with
     * tracked ones are promoted to ad_const nodes on the tape.
     */

/* vm_op_arith in vm_ops.c records binary real-scalar tape nodes for both
 * threaded and switch dispatch. */

#define VM_AD_UNARY(vm, a_sp, tape_fn) do { \
    if ((vm)->active_tape) { \
        AdTape* _t = (AdTape*)(vm)->active_tape; \
        int _an = (vm)->ad_node_map[(a_sp)]; \
        if (_an != -1) { \
            int _node = tape_fn(_t, _an); \
            if (_node < 0) { \
                (vm)->ad_node_map[(vm)->sp] = -1; \
                vm_raise_error_msg((vm), "reverse-gradient: tape allocation failed"); \
            } \
            else (vm)->ad_node_map[(vm)->sp] = _node; \
        } else { (vm)->ad_node_map[(vm)->sp] = -1; } \
    } else { (vm)->ad_node_map[(vm)->sp] = -1; } \
} while(0)

    lbl_ADD: vm_op_arith(vm, '+'); DISPATCH();
    lbl_SUB: vm_op_arith(vm, '-'); DISPATCH();
    lbl_MUL: vm_op_arith(vm, '*'); DISPATCH();
    lbl_DIV: vm_op_arith(vm, '/'); DISPATCH();
    lbl_MOD: {
        if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "modulo") ||
            vm_ad_reject_untraced_input(vm, vm->sp - 1, "modulo")) DISPATCH();
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* SW-09b: see lbl_ADD. modulo's double path (fmod) reads a
         * heap-boxed VAL_I128 as 0.0 exactly like the other arithmetic ops. */
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b);
            vm_dispatch_native(vm, 2119); /* generic modulo/floor-remainder */
            DISPATCH();
        }
        if (vm_either_bignum(a, b)) { vm->ad_node_map[vm->sp] = -1; vm_bignum_arith(vm, a, b, 'm'); DISPATCH(); }
        if (a.type == VAL_INT && b.type == VAL_INT) {
            if (b.as.i == 0) { vm_raise_error_msg(vm, "MODULO BY ZERO"); DISPATCH(); }
            int64_t r = vm_i64_remainder_nonzero(a.as.i, b.as.i); if (r != 0 && ((r ^ b.as.i) < 0)) r += b.as.i;
            vm_push(vm, INT_VAL(r)); DISPATCH();
        }
        double bd = as_number_vm(vm, b);
        if (bd == 0) { vm_raise_error_msg(vm, "MODULO BY ZERO"); DISPATCH(); }
        double r = fmod(as_number_vm(vm, a), bd);
        if (r != 0 && ((r > 0) != (bd > 0))) r += bd;
        vm_push(vm, number_val_contagious(a, b, r));
        DISPATCH();
    }
    lbl_NEG: { int a_sp = vm->sp - 1; Value a = vm_pop(vm);
        /* SW-09b: see lbl_ADD. Unary negate has the same fall-through-to-
         * double shape as the binary ops. */
        if (a.type == VAL_I128) {
            vm_push_i128(vm, eshkol_i128_neg(vm_unbox_i128(vm, a))); /* i128-neg */
            DISPATCH();
        }
        /* Complex, dual, hyper-dual and rational: one shared arm (a rational
         * read by the double path was 0.0, so (- 1/3) answered -0). */
        if (vm_unary_sign_carrier(vm, a, 0)) { }
        else if (a.type == VAL_BIGNUM) { vm->ad_node_map[vm->sp] = -1; vm_push_bignum_norm(vm, bignum_neg(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); }
        else if (a.type == VAL_INT) { VM_AD_UNARY(vm, a_sp, ad_neg);
            if (a.as.i == INT64_MIN) vm_push_bignum_norm(vm, bignum_neg(&vm->heap.regions, bignum_from_int64(&vm->heap.regions, a.as.i)));
            else vm_push(vm, INT_VAL(-a.as.i)); }
        else { VM_AD_UNARY(vm, a_sp, ad_neg); vm_push(vm, number_val_contagious1(a, -as_number_vm(vm, a))); } DISPATCH(); }
    lbl_ABS: { int a_sp = vm->sp - 1; Value a = vm_pop(vm);
        /* SW-09b: see lbl_NEG. */
        if (a.type == VAL_I128) {
            __int128 av = vm_unbox_i128(vm, a);
            vm_push_i128(vm, av < 0 ? eshkol_i128_neg(av) : av);
            DISPATCH();
        }
        /* See lbl_NEG: (abs 1/3) answered 0 through the double path. */
        if (vm_unary_sign_carrier(vm, a, 1)) { }
        else if (a.type == VAL_BIGNUM) { vm->ad_node_map[vm->sp] = -1; vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); }
        else if (a.type == VAL_INT) { VM_AD_UNARY(vm, a_sp, ad_abs);
            if (a.as.i == INT64_MIN) vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, bignum_from_int64(&vm->heap.regions, a.as.i)));
            else vm_push(vm, INT_VAL(a.as.i < 0 ? -a.as.i : a.as.i)); }
        else { VM_AD_UNARY(vm, a_sp, ad_abs); vm_push(vm, number_val_contagious1(a, fabs(as_number_vm(vm, a)))); } DISPATCH(); }

    /* --- Comparison --- */

    lbl_EQ: vm_exec_eq(vm); DISPATCH();
    lbl_LT: vm_exec_lt(vm); DISPATCH();
    lbl_GT: vm_exec_gt(vm); DISPATCH();
    lbl_LE: vm_exec_le(vm); DISPATCH();
    lbl_GE: vm_exec_ge(vm); DISPATCH();
    lbl_NOT: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!is_truthy(a))); DISPATCH(); }

    /* --- Variables --- */

    lbl_GET_LOCAL: {
        vm->language_coverage_load_pc = vm->pc;
        int src;
        if (!vm_local_slot(vm, instr.operand, &src)) goto vm_exit;
        if (vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = vm->ad_node_map[src];
        vm_push(vm, vm->stack[src]);
        DISPATCH(); }
    lbl_SET_LOCAL: {
        int dst;
        if (!vm_local_slot(vm, instr.operand, &dst)) goto vm_exit;
        if (vm->sp > 0 && vm->sp <= STACK_SIZE)
            vm->ad_node_map[dst] = vm->ad_node_map[vm->sp - 1];
        vm->stack[dst] = vm_peek(vm, 0);
        vm_pop(vm);
        DISPATCH(); }
    lbl_GET_UPVALUE: vm->language_coverage_load_pc = vm->pc; vm_exec_get_upvalue(vm, instr.operand); DISPATCH();
    lbl_SET_UPVALUE: vm_exec_set_upvalue(vm, instr.operand); DISPATCH();

    /* --- Closures --- */

    lbl_CLOSURE: vm_exec_closure(vm, instr.operand); DISPATCH();
    lbl_CLOSURE_LONG: vm_exec_closure_long(vm, instr.operand); DISPATCH();
    lbl_CLOSURE_COUNT:
        fprintf(stderr, "ERROR: stray OP_CLOSURE_COUNT\n");
        vm->error = 1; goto vm_exit;

    /* --- Function call --- */

    lbl_CALL: {
        if (vm_enter_call(vm, instr.operand, vm->pc) < 0 && vm->error) goto vm_exit;
        DISPATCH();
    }

    lbl_TAIL_CALL: {
        int argc = instr.op == OP_TAIL_CALL_POPN
                       ? (instr.operand & 0xFFFF) : instr.operand;
        if (!vm_call_stack_args_valid(vm, argc)) goto vm_exit;
        vm_mark_tail_retained_handlers(vm);
        Value func = vm->stack[vm->sp - 1 - argc];
        vm_language_coverage_named_call(vm, func);
        if (func.type == VAL_PARAMETER_OBJ) {
            Value result = vm_parameter_invoke(vm, func, &vm->stack[vm->sp - argc], argc);
            if (vm->frame_count <= 0) {
                vm->sp = 0;
                vm_push(vm, result);
                vm->halted = 1;
                goto vm_exit;
            }
            vm_pop_tail_retained_handlers(vm);
            vm->frame_count--;
            vm_close_frame_upvalues(vm, vm->fp - 1);
            if (vm->frames[vm->frame_count].return_pc == -1) {
                vm->sp = 0;
                vm_push(vm, result);
                vm->halted = 1;
                goto vm_exit;
            }
            vm->sp = vm->fp - 1;
            vm->fp = vm->frames[vm->frame_count].return_fp;
            vm->pc = vm->frames[vm->frame_count].return_pc;
            vm_push(vm, result);
            DISPATCH();
        }
        /* Continuation invocation in tail position carries all values. */
        if (func.type == VAL_CONTINUATION) {
            if (!is_valid_heap_ptr(vm, func.as.ptr) ||
                vm->heap.objects[func.as.ptr]->type != HEAP_CONTINUATION) {
                fprintf(stderr, "ERROR: invalid continuation heap reference\n");
                vm->error = 1; goto vm_exit;
            }
            Value val;
            if (!vm_continuation_result(vm, &vm->stack[vm->sp - argc], argc, &val)) {
                fprintf(stderr, "ERROR: cannot allocate continuation value frame\n");
                vm->error = 1; goto vm_exit;
            }
            VmContinuation* cont = (VmContinuation*)vm->heap.objects[func.as.ptr]->opaque.ptr;
            if (cont) {
                vm_continuation_resume(vm, cont, val);
                DISPATCH();
            }
        }
        if (func.type != VAL_CLOSURE) {
            vm_raise_error_msg(vm, "Type error in apply: expected procedure");
            if (vm->error) goto vm_exit;
            DISPATCH();
        }
        if (!is_valid_heap_ptr(vm, func.as.ptr) ||
            vm->heap.objects[func.as.ptr]->type != HEAP_CLOSURE) {
            fprintf(stderr, "ERROR: invalid closure heap reference in TAIL_CALL\n");
            vm->error = 1; goto vm_exit;
        }
        HeapObject* cl = vm->heap.objects[func.as.ptr];
        if (cl->closure.func_pc < 0 || cl->closure.func_pc >= vm->code_len) {
            fprintf(stderr, "ERROR: invalid closure func_pc %d in TAIL_CALL (code_len=%d)\n",
                    cl->closure.func_pc, vm->code_len);
            vm->error = 1; goto vm_exit;
        }
        if (!vm_check_closure_arity(vm, cl, argc)) {
            if (vm->error) goto vm_exit;
            DISPATCH();   /* a handler took the arity condition */
        }

        if (vm_tail_call_from_exception_handler(vm, argc, &func)) {
            if (!is_valid_heap_ptr(vm, func.as.ptr) ||
                vm->heap.objects[func.as.ptr]->type != HEAP_CLOSURE) {
                vm->error = 1; goto vm_exit;
            }
            cl = vm->heap.objects[func.as.ptr];
            if (cl->closure.func_pc < 0 || cl->closure.func_pc >= vm->code_len) {
                vm->error = 1; goto vm_exit;
            }
            vm->pc = cl->closure.func_pc;
            DISPATCH();
        }

        if (vm->fp == 0) {
            if (vm_enter_call(vm, argc, vm->pc) < 0 && vm->error) goto vm_exit;
            DISPATCH();
        }
        if (vm->fp < 0 || vm->fp > STACK_SIZE - argc) {
            fprintf(stderr, "ERROR: TAIL_CALL frame reuse out of bounds (fp=%d argc=%d stack=%d)\n",
                    vm->fp, argc, STACK_SIZE);
            vm->error = 1; goto vm_exit;
        }

        /* The frame is reused: its slots are retired before the arguments
         * move down over them. */
        vm_close_frame_upvalues(vm, vm->fp);
        for (int i = 0; i < argc; i++) {
            vm->stack[vm->fp + i] = vm->stack[vm->sp - argc + i];
        }
        if (vm->active_tape)
            memmove(&vm->ad_node_map[vm->fp], &vm->ad_node_map[vm->sp - argc],
                    (size_t)argc * sizeof(int));
        vm->sp = vm->fp + argc;
        /* Update closure slot so GET_UPVALUE sees the NEW closure's upvalues */
        vm->stack[vm->fp - 1] = func;
        vm->pc = cl->closure.func_pc;
        DISPATCH();
    }

    lbl_RETURN: vm_exec_return(vm); DISPATCH();

    /* --- Control Flow --- */

    lbl_JUMP:
        vm->pc = instr.operand;
        DISPATCH();
    lbl_JUMP_IF_FALSE: {
        Value cond = vm_pop(vm);
        if (!is_truthy(cond)) vm->pc = instr.operand;
        DISPATCH();
    }
    lbl_LOOP:
        vm->pc = instr.operand;
        DISPATCH();

    /* --- Pairs --- */

    lbl_CONS: vm_exec_cons(vm); DISPATCH();
    lbl_CAR: vm_exec_car(vm); DISPATCH();
    lbl_CDR: vm_exec_cdr(vm); DISPATCH();
    lbl_NULL_P: {
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(v.type == VAL_NIL));
        DISPATCH();
    }

    /* --- I/O --- */

    lbl_PRINT: {
        Value v = vm_pop(vm);
        if (v.type != VAL_VOID) {
            vm_emit_current(vm, v, 0);   /* the current output port */
            if (vm->n_outputs < 256) vm->outputs[vm->n_outputs++] = v;
        }
        DISPATCH();
    }

    lbl_VOID:
        vm_push(vm, (Value){.type = VAL_VOID});
        DISPATCH();

    lbl_LANGUAGE_COVERAGE:
        DISPATCH();

    lbl_LANGUAGE_COVERAGE_CALL:
        vm->language_coverage_call_hash = (uint32_t)instr.operand;
        vm->language_coverage_call_pc = vm->pc;
        DISPATCH();

    lbl_LANGUAGE_COVERAGE_READ:
        vm_language_coverage_read(vm, instr.operand);
        DISPATCH();

    lbl_LANGUAGE_COVERAGE_FORM:
        vm_language_coverage_form(instr.operand);
        DISPATCH();

    lbl_HALT:
        vm->halted = 1;
        goto vm_exit;

    lbl_NATIVE_CALL: {
        vm_language_coverage_native_dispatch(vm, instr.operand);
        vm_dispatch_native(vm, instr.operand);
        DISPATCH();
    }

    lbl_RAISE_SECONDARY:
        vm_raise_secondary_exception(vm);
        DISPATCH();

    lbl_CLOSE_UPVALUE:
        vm_exec_close_upvalue(vm, instr.operand);
        DISPATCH();

    lbl_VEC_CREATE: vm_exec_vec_create(vm, instr.operand); DISPATCH();

    lbl_VEC_REF: vm_exec_vec_ref(vm); DISPATCH();

    lbl_VEC_SET: vm_exec_vec_set_with_literal_marker(vm, instr.operand); DISPATCH();

    lbl_VEC_LEN: vm_exec_vec_len(vm); DISPATCH();

    /* The threaded (computed-goto) bodies and the switch-based fallback below
     * are the two halves of the same interpreter, so the string accessors are
     * one implementation shared by both (vm_ops.c). The threaded copy used to
     * index bytes where the switch copy indexed characters, so
     * (string-ref "\u00e9t\u00e9" 1) depended on the dispatch mode. */
    lbl_STR_REF: vm_exec_str_ref(vm); DISPATCH();

    lbl_STR_LEN: vm_exec_str_len(vm); DISPATCH();

    lbl_PAIR_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_PAIR)); DISPATCH(); }
    /* SW-31: number? is the WHOLE tower, not just fixnum/flonum. This single
     * opcode also used to serve `integer?` and `real?`, which is how
     * (integer? 5.5) answered #t; those now lower to their own natives. */
    lbl_NUM_P:   { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(v))); DISPATCH(); }
    lbl_STR_P:   { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_STRING)); DISPATCH(); }
    lbl_BOOL_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_BOOL)); DISPATCH(); }
    lbl_PROC_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_CLOSURE)); DISPATCH(); }
    lbl_VEC_P:   { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_VECTOR || v.type == VAL_TENSOR)); DISPATCH(); }

    lbl_SET_CAR: vm_exec_set_car(vm); DISPATCH();
    lbl_SET_CDR: vm_exec_set_cdr(vm); DISPATCH();

    lbl_POPN: vm_exec_popn(vm, instr.operand); DISPATCH();

    lbl_CALLCC: {
        Value proc = vm_pop(vm);
        if (proc.type != VAL_CLOSURE) { vm_push(vm, NIL_VAL); DISPATCH(); }
        if (!is_valid_heap_ptr(vm, proc.as.ptr) ||
            vm->heap.objects[proc.as.ptr]->type != HEAP_CLOSURE) {
            fprintf(stderr, "ERROR: invalid closure heap reference in CALLCC\n");
            vm->error = 1; goto vm_exit;
        }
        HeapObject* proc_closure = vm->heap.objects[proc.as.ptr];
        if (proc_closure->closure.func_pc < 0 || proc_closure->closure.func_pc >= vm->code_len) {
            fprintf(stderr, "ERROR: invalid closure func_pc %d in CALLCC (code_len=%d)\n",
                    proc_closure->closure.func_pc, vm->code_len);
            vm->error = 1; goto vm_exit;
        }
        if (!vm_check_closure_arity(vm, proc_closure, 1)) {
            if (vm->error) goto vm_exit;
            DISPATCH();
        }
        /* Validate bounds before capture */
        if (!vm_callcc_state_valid(vm)) goto vm_exit;
        int32_t cont_ptr = heap_alloc(&vm->heap);
        if (cont_ptr < 0) { vm->error = 1; goto vm_exit; }
        vm->heap.objects[cont_ptr]->type = HEAP_CONTINUATION;
        /* Store: pc, fp, sp, frame_count, n_handlers, n_winds + copy of stack + frames */
        VmContinuation* cont = (VmContinuation*)vm_alloc(&vm->heap.regions,
            vm_continuation_allocation_size(vm));
        if (!cont) { vm->error = 1; goto vm_exit; }
        cont->pc = vm->pc; cont->fp = vm->fp; cont->sp = vm->sp;
        cont->frame_count = vm->frame_count;
        cont->n_handlers = vm->n_handlers;
        cont->promise_mark = vm->promise_eval_head;
        cont->coroutine_owner = vm_coroutine_current(vm);
        vm_capture_continuation_stack(vm, cont);
        if (!vm_capture_continuation_dynamic_state(vm, cont)) {
            vm->error = 1;
            goto vm_exit;
        }
        vm->heap.objects[cont_ptr]->opaque.ptr = cont;
        /* Create continuation closure: a special closure that invokes OP_INVOKE_CC */
        Value cont_val = (Value){.type = VAL_CONTINUATION, .as.ptr = cont_ptr};
        /* Call proc(continuation) */
        vm_push(vm, proc);
        vm_push(vm, cont_val);
        /* Set up call frame for proc(k) */
        HeapObject* cl_cc = vm->heap.objects[proc.as.ptr];
        if (!vm_ensure_frame_capacity(vm, vm->frame_count + 1)) goto vm_exit;
        vm->frames[vm->frame_count].return_pc = vm->pc;
        vm->frames[vm->frame_count].return_fp = vm->fp;
        vm->frames[vm->frame_count].func_pc = cl_cc->closure.func_pc;
        vm->frames[vm->frame_count].generation = vm_new_frame_generation(vm);
        vm->frames[vm->frame_count].exception_handler_frame = 0;
        vm->frames[vm->frame_count].handler_region_bracket_mark = -1;
        vm->frames[vm->frame_count].handler_region_active = 0;
        vm->frame_count++;
        vm->fp = vm->sp - 1; /* 1 arg: the continuation */
        vm->pc = cl_cc->closure.func_pc;
        DISPATCH();
    }

    lbl_PUSH_HANDLER: vm_exec_push_handler(vm, instr.operand); DISPATCH();

    lbl_POP_HANDLER: {
        vm_pop_handler(vm);
        DISPATCH();
    }

    lbl_GET_EXN: {
        vm_push(vm, vm->current_exception);
        DISPATCH();
    }

    lbl_INVOKE_CC: vm_exec_invoke_cc(vm); DISPATCH();

    lbl_PACK_REST: {
        int n_fixed = instr.operand;
        int n_args = vm->sp - vm->fp;
        if (n_args < n_fixed) {
            /* A variadic procedure's fixed part is its minimum (SW-217). */
            char msg[192];
            snprintf(msg, sizeof(msg), ESHKOL_ARITY_MISMATCH_PREFIX
                     "<procedure> expects at least %d argument%s but got %d",
                     n_fixed, n_fixed == 1 ? "" : "s", n_args);
            vm_raise_error_msg(vm, msg);
            if (vm->error) goto vm_exit;
            DISPATCH();
        }
        Value list = NIL_VAL;
        for (int i = n_args - 1; i >= n_fixed; i--) {
            Value item = vm->stack[vm->fp + i];
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; goto vm_exit; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = item;
            vm->heap.objects[p]->cons.cdr = list;
            if (vm->active_tape &&
                !heap_ad_pair_nodes_set(&vm->heap, p, vm->ad_tape_generation,
                                       vm->ad_node_map[vm->fp + i], -1)) {
                vm->error = 1;
                goto vm_exit;
            }
            list = PAIR_VAL(p);
        }
        vm->sp = vm->fp + n_fixed;
        if (vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = -1;
        vm_push(vm, list);
        DISPATCH();
    }

    lbl_WIND_PUSH: {
        /* The compiler has already called `before`; it leaves the before
         * closure below the after closure so the entry can record BOTH.
         * `before` is what a continuation re-entering this extent must run
         * again (see vm_reroot_winds). */
        Value after = vm_pop(vm);
        Value before = vm_pop(vm);
        if (!vm_push_wind(vm, before, after) && vm->error) goto vm_exit;
        DISPATCH();
    }

    lbl_WIND_POP: {
        /* Normal-path after invocation is emitted explicitly by the
         * compiler.  This opcode only removes the exceptional-exit guard. */
        if (vm->n_winds > 0) vm->n_winds--;
        DISPATCH();
    }

    lbl_GLOBAL_MARK: {
        /* Raise the STORE/CONTROL boundary. Monotonic: a top-level binding,
         * once established, stays established even if a continuation
         * re-entry rewinds the instruction pointer past its define. */
        if (instr.operand < 0 || instr.operand > STACK_SIZE || instr.operand > vm->sp) {
            fprintf(stderr, "ERROR: OP_GLOBAL_MARK %d out of bounds (sp=%d)\n",
                    instr.operand, vm->sp);
            vm->error = 1;
            goto vm_exit;
        }
        if (instr.operand > vm->global_top) vm->global_top = instr.operand;
        DISPATCH();
    }

vm_exit:
    #undef DISPATCH
    vm->native_escape_context = escape.previous;

#else
/* =========================================================================
 * Fallback: standard switch dispatch for non-GCC/Clang compilers (MSVC etc.)
 * ========================================================================= */

    /* Same guard and the same configurable ceiling as the computed-goto path
     * above, so the two dispatch implementations of this one interpreter agree
     * about when a program has run away. */
    /* budget lives on the VM (vm->insns_executed) so it survives the
     * native-escape longjmp a continuation invoke performs; as a local it
     * reset to 0 on every re-entry and the runaway guard never tripped. */
    const uint64_t vm_max_insn = g_eshkol_vm_max_insn;
    unsigned vm_check_budget = VM_CHECK_INTERVAL;
    while (!vm->halted && !vm->error && vm->pc >= 0 && vm->pc < vm->code_len) {
        if (!vm_embed_step(vm)) break;
        if (--vm_check_budget == 0) {
            vm_check_budget = VM_CHECK_INTERVAL;
            if (!vm_limits_checkpoint(vm, &vm->insns_executed, vm_max_insn)) break;
        }
        Instr instr = vm->code[vm->pc++];
        if (instr.op != OP_LANGUAGE_COVERAGE_READ) vm->language_coverage_load_pc = 0;

        switch (instr.op) {
        case OP_NOP: break;

        case OP_CONST:
            if (instr.operand < 0 || instr.operand >= vm->n_constants) {
                fprintf(stderr, "INVALID CONSTANT INDEX %d\n", instr.operand);
                vm->error = 1; break;
            }
            if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = -1;
            vm_push(vm, vm->constants[instr.operand]);
            break;

        case OP_NIL:   vm_push(vm, NIL_VAL); break;
        case OP_TRUE:  vm_push(vm, BOOL_VAL(1)); break;
        case OP_FALSE: vm_push(vm, BOOL_VAL(0)); break;
        case OP_POP:   vm_pop(vm); break;
        case OP_DUP:
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape && vm->sp > 0
                    ? vm->ad_node_map[vm->sp - 1] : -1;
            vm_push(vm, vm_peek(vm, 0)); break;

        /* Arithmetic */
        case OP_ADD: vm_op_arith(vm, '+'); break;
        case OP_SUB: vm_op_arith(vm, '-'); break;
        case OP_MUL: vm_op_arith(vm, '*'); break;
        case OP_DIV: vm_op_arith(vm, '/'); break;
        case OP_MOD: {
            if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "modulo") ||
                vm_ad_reject_untraced_input(vm, vm->sp - 1, "modulo")) break;
            Value b = vm_pop(vm), a = vm_pop(vm);
            /* SW-09b: switch-based twin of lbl_MOD. */
            if (a.type == VAL_I128 || b.type == VAL_I128) {
                vm_push(vm, a); vm_push(vm, b);
                vm_dispatch_native(vm, 2119); /* generic modulo/floor-remainder */
                break;
            }
            if (vm_either_bignum(a, b)) { vm_bignum_arith(vm, a, b, 'm'); break; }
            if (a.type == VAL_INT && b.type == VAL_INT) {
                if (b.as.i == 0) { vm_raise_error_msg(vm, "MODULO BY ZERO"); break; }
                int64_t r = vm_i64_remainder_nonzero(a.as.i, b.as.i); if (r != 0 && ((r ^ b.as.i) < 0)) r += b.as.i;
                vm_push(vm, INT_VAL(r)); break;
            }
            double bd = as_number_vm(vm, b);
            if (bd == 0) { vm_raise_error_msg(vm, "MODULO BY ZERO"); break; }
            double r = fmod(as_number_vm(vm, a), bd);
            if (r != 0 && ((r > 0) != (bd > 0))) r += bd;
            vm_push(vm, number_val_contagious(a, b, r));
            break;
        }
        case OP_NEG: { Value a = vm_pop(vm);
            /* SW-09b: switch-based twin of lbl_NEG. */
            if (a.type == VAL_I128) {
                vm_push_i128(vm, eshkol_i128_neg(vm_unbox_i128(vm, a))); /* i128-neg */
                break;
            }
            /* See the threaded lbl_NEG: one shared carrier arm. */
            if (vm_unary_sign_carrier(vm, a, 0)) break;
            if (a.type == VAL_BIGNUM) { vm_push_bignum_norm(vm, bignum_neg(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); break; }
            if (a.type == VAL_INT && a.as.i != INT64_MIN) { vm_push(vm, INT_VAL(-a.as.i)); break; }
            if (a.type == VAL_INT) { vm_push_bignum_norm(vm, bignum_neg(&vm->heap.regions, bignum_from_int64(&vm->heap.regions, a.as.i))); break; }
            vm_push(vm, number_val_contagious1(a, -as_number_vm(vm, a))); break; }
        case OP_ABS: { Value a = vm_pop(vm);
            /* SW-09b: switch-based twin of lbl_ABS. */
            if (a.type == VAL_I128) {
                __int128 av = vm_unbox_i128(vm, a);
                vm_push_i128(vm, av < 0 ? eshkol_i128_neg(av) : av);
                break;
            }
            /* SW-40: this switch arm is the twin of lbl_ABS and must carry the
             * SAME carrier arms. It was missing both AD ones, so on a build
             * that uses the switch dispatch (no computed-goto — the Windows/
             * MSVC lane) a derivative through `abs` fell to the double path,
             * which discards the tangent and answers 0. The computed-goto loop
             * has had these two lines all along; the twin simply drifted. */
            if (vm_unary_sign_carrier(vm, a, 1)) break;
            if (a.type == VAL_BIGNUM) { vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); break; }
            if (a.type == VAL_INT && a.as.i != INT64_MIN) { vm_push(vm, INT_VAL(a.as.i < 0 ? -a.as.i : a.as.i)); break; }
            if (a.type == VAL_INT) { vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, bignum_from_int64(&vm->heap.regions, a.as.i))); break; }
            vm_push(vm, number_val_contagious1(a, fabs(as_number_vm(vm, a)))); break; }

        /* Comparison — push proper booleans */
        case OP_EQ: vm_exec_eq(vm); break;
        case OP_LT: vm_exec_lt(vm); break;
        case OP_GT: vm_exec_gt(vm); break;
        case OP_LE: vm_exec_le(vm); break;
        case OP_GE: vm_exec_ge(vm); break;
        case OP_NOT: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!is_truthy(a))); break; }

        /* Variables */
        case OP_GET_LOCAL: {
            vm->language_coverage_load_pc = vm->pc;
            int src;
            if (!vm_local_slot(vm, instr.operand, &src)) break;
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->ad_node_map[src];
            vm_push(vm, vm->stack[src]);
            break; }
        case OP_SET_LOCAL: {
            int dst;
            if (!vm_local_slot(vm, instr.operand, &dst)) break;
            if (vm->sp > 0 && vm->sp <= STACK_SIZE)
                vm->ad_node_map[dst] = vm->ad_node_map[vm->sp - 1];
            vm->stack[dst] = vm_peek(vm, 0);
            vm_pop(vm);
            break; }
        case OP_GET_UPVALUE: vm->language_coverage_load_pc = vm->pc; vm_exec_get_upvalue(vm, instr.operand); break;
        case OP_SET_UPVALUE: vm_exec_set_upvalue(vm, instr.operand); break;

        /* Closures */
        case OP_CLOSURE: vm_exec_closure(vm, instr.operand); break;
        case OP_CLOSURE_LONG: vm_exec_closure_long(vm, instr.operand); break;
        case OP_CLOSURE_COUNT:
            fprintf(stderr, "ERROR: stray OP_CLOSURE_COUNT\n");
            vm->error = 1;
            break;

        /* Function call */
        case OP_CALL: {
            vm_enter_call(vm, instr.operand, vm->pc);
            break;
        }

        case OP_TAIL_CALL:
        case OP_TAIL_CALL_POPN: {
            int argc = instr.op == OP_TAIL_CALL_POPN
                           ? (instr.operand & 0xFFFF) : instr.operand;
            if (!vm_call_stack_args_valid(vm, argc)) break;
            vm_mark_tail_retained_handlers(vm);
            Value func = vm->stack[vm->sp - 1 - argc];
            vm_language_coverage_named_call(vm, func);
            if (func.type == VAL_PARAMETER_OBJ) {
                Value result = vm_parameter_invoke(vm, func,
                    &vm->stack[vm->sp - argc], argc);
                if (vm->frame_count <= 0) {
                    vm->sp = 0;
                    vm_push(vm, result);
                    vm->halted = 1;
                    break;
                }
                vm_pop_tail_retained_handlers(vm);
                vm->frame_count--;
                vm_close_frame_upvalues(vm, vm->fp - 1);
                if (vm->frames[vm->frame_count].return_pc == -1) {
                    vm->sp = 0;
                    vm_push(vm, result);
                    vm->halted = 1;
                    break;
                }
                vm->sp = vm->fp - 1;
                vm->fp = vm->frames[vm->frame_count].return_fp;
                vm->pc = vm->frames[vm->frame_count].return_pc;
                vm_push(vm, result);
                break;
            }
            if (func.type == VAL_CONTINUATION) {
                if (!is_valid_heap_ptr(vm, func.as.ptr) ||
                    vm->heap.objects[func.as.ptr]->type != HEAP_CONTINUATION) {
                    fprintf(stderr, "ERROR: invalid continuation heap reference\n");
                    vm->error = 1; break;
                }
                Value val;
                if (!vm_continuation_result(vm, &vm->stack[vm->sp - argc], argc, &val)) {
                    fprintf(stderr, "ERROR: cannot allocate continuation value frame\n");
                    vm->error = 1; break;
                }
                VmContinuation* cont = (VmContinuation*)
                    vm->heap.objects[func.as.ptr]->opaque.ptr;
                if (cont) {
                    vm_continuation_resume(vm, cont, val);
                }
                break;
            }
            if (func.type != VAL_CLOSURE) {
                vm_raise_error_msg(vm, "Type error in apply: expected procedure");
                break;
            }
            if (!is_valid_heap_ptr(vm, func.as.ptr) ||
                vm->heap.objects[func.as.ptr]->type != HEAP_CLOSURE) {
                fprintf(stderr, "ERROR: invalid closure heap reference in TAIL_CALL\n");
                vm->error = 1; break;
            }
            HeapObject* cl = vm->heap.objects[func.as.ptr];
            if (cl->closure.func_pc < 0 || cl->closure.func_pc >= vm->code_len) {
                fprintf(stderr, "ERROR: invalid closure func_pc %d in TAIL_CALL (code_len=%d)\n",
                        cl->closure.func_pc, vm->code_len);
                vm->error = 1; break;
            }
            if (!vm_check_closure_arity(vm, cl, argc)) break;

            if (vm_tail_call_from_exception_handler(vm, argc, &func)) {
                if (!is_valid_heap_ptr(vm, func.as.ptr) ||
                    vm->heap.objects[func.as.ptr]->type != HEAP_CLOSURE) {
                    vm->error = 1; break;
                }
                cl = vm->heap.objects[func.as.ptr];
                if (cl->closure.func_pc < 0 || cl->closure.func_pc >= vm->code_len) {
                    vm->error = 1; break;
                }
                vm->pc = cl->closure.func_pc;
                break;
            }

            if (vm->fp == 0) {
                vm_enter_call(vm, argc, vm->pc);
                break;
            }
            if (vm->fp < 0 || vm->fp > STACK_SIZE - argc) {
                fprintf(stderr, "ERROR: TAIL_CALL frame reuse out of bounds (fp=%d argc=%d stack=%d)\n",
                        vm->fp, argc, STACK_SIZE);
                vm->error = 1; break;
            }

            /* Move args to current frame position (reuse frame); the frame's
             * slots are retired before the arguments move down over them. */
            vm_close_frame_upvalues(vm, vm->fp);
            for (int i = 0; i < argc; i++) {
                vm->stack[vm->fp + i] = vm->stack[vm->sp - argc + i];
            }
            if (vm->active_tape)
                memmove(&vm->ad_node_map[vm->fp], &vm->ad_node_map[vm->sp - argc],
                        (size_t)argc * sizeof(int));
            vm->sp = vm->fp + argc;
            /* Update closure slot so GET_UPVALUE sees the NEW closure's upvalues */
            vm->stack[vm->fp - 1] = func;
            vm->pc = cl->closure.func_pc;
            break;
        }

        case OP_RETURN: vm_exec_return(vm); break;

        /* Control Flow */
        case OP_JUMP:
            vm->pc = instr.operand;
            break;
        case OP_JUMP_IF_FALSE: {
            Value cond = vm_pop(vm);
            if (!is_truthy(cond)) vm->pc = instr.operand;
            break;
        }
        case OP_LOOP:
            vm->pc = instr.operand;
            break;

        /* Pairs */
        case OP_CONS: vm_exec_cons(vm); break;
        case OP_CAR: vm_exec_car(vm); break;
        case OP_CDR: vm_exec_cdr(vm); break;
        case OP_NULL_P: {
            Value v = vm_pop(vm);
            vm_push(vm, BOOL_VAL(v.type == VAL_NIL));
            break;
        }

        /* I/O */
        case OP_PRINT: {
            Value v = vm_pop(vm);
            if (v.type != VAL_VOID) {
                vm_emit_current(vm, v, 0);   /* the current output port */
                if (vm->n_outputs < 256) vm->outputs[vm->n_outputs++] = v;
            }
            break;
        }

        case OP_VOID:
            vm_push(vm, (Value){.type = VAL_VOID});
            break;

        case OP_LANGUAGE_COVERAGE:
            break;

        case OP_LANGUAGE_COVERAGE_CALL:
            vm->language_coverage_call_hash = (uint32_t)instr.operand;
            vm->language_coverage_call_pc = vm->pc;
            break;

        case OP_LANGUAGE_COVERAGE_READ:
            vm_language_coverage_read(vm, instr.operand);
            break;
        case OP_LANGUAGE_COVERAGE_FORM:
            vm_language_coverage_form(instr.operand);
            break;

        case OP_HALT:
            vm->halted = 1;
            break;

        case OP_NATIVE_CALL: {
            vm_language_coverage_native_dispatch(vm, instr.operand);
            vm_dispatch_native(vm, instr.operand);
            break;
        }

        case OP_CLOSE_UPVALUE: vm_exec_close_upvalue(vm, instr.operand); break;

        case OP_VEC_CREATE: vm_exec_vec_create(vm, instr.operand); break;

        /* OP_VEC_REF / OP_VEC_SET / OP_STR_REF are the inline fast paths the
         * VM compiler emits for direct (vector-ref v i) / (vector-set! v i x) /
         * (string-ref s i) calls; the native-call handlers (vm_native.c cases
         * 219/220/551) serve the indirect/higher-order calls.  Both must
         * enforce the same catchable out-of-range contract as the native
         * codegen — see vm_raise_error_msg() in vm_native.c. */
        case OP_VEC_REF: vm_exec_vec_ref(vm); break;

        case OP_VEC_SET: vm_exec_vec_set_with_literal_marker(vm, instr.operand); break;

        case OP_VEC_LEN: vm_exec_vec_len(vm); break;

        case OP_STR_REF: vm_exec_str_ref(vm); break;

        case OP_STR_LEN: vm_exec_str_len(vm); break;

        case OP_PAIR_P: { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_PAIR)); break; }
        case OP_NUM_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(v))); break; } /* SW-31 */
        case OP_STR_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_STRING)); break; }
        case OP_BOOL_P: { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_BOOL)); break; }
        case OP_PROC_P: { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_CLOSURE)); break; }
        case OP_VEC_P:  { Value v = vm_pop(vm); vm_push(vm, BOOL_VAL(v.type == VAL_VECTOR || v.type == VAL_TENSOR)); break; } /* a tensor is a vector, as natively */

        case OP_SET_CAR: vm_exec_set_car(vm); break;
        case OP_SET_CDR: vm_exec_set_cdr(vm); break;

        case OP_POPN: vm_exec_popn(vm, instr.operand); break;

        case OP_CALLCC: {
            /* Switch fallback: same logic as computed-goto lbl_CALLCC */
            Value proc = vm_pop(vm);
            if (proc.type != VAL_CLOSURE) { vm_push(vm, NIL_VAL); break; }
            if (!is_valid_heap_ptr(vm, proc.as.ptr) ||
                vm->heap.objects[proc.as.ptr]->type != HEAP_CLOSURE) {
                fprintf(stderr, "ERROR: invalid closure heap reference in CALLCC\n");
                vm->error = 1; break;
            }
            HeapObject* proc_closure = vm->heap.objects[proc.as.ptr];
            if (proc_closure->closure.func_pc < 0 || proc_closure->closure.func_pc >= vm->code_len) {
                fprintf(stderr, "ERROR: invalid closure func_pc %d in CALLCC (code_len=%d)\n",
                        proc_closure->closure.func_pc, vm->code_len);
                vm->error = 1; break;
            }
            if (!vm_check_closure_arity(vm, proc_closure, 1)) break;
            if (!vm_callcc_state_valid(vm)) break;
            int32_t cont_ptr = heap_alloc(&vm->heap);
            if (cont_ptr < 0) { vm->error = 1; break; }
            vm->heap.objects[cont_ptr]->type = HEAP_CONTINUATION;
            VmContinuation* cont = (VmContinuation*)vm_alloc(&vm->heap.regions,
                vm_continuation_allocation_size(vm));
            if (!cont) { vm->error = 1; break; }
            cont->pc = vm->pc; cont->fp = vm->fp; cont->sp = vm->sp;
            cont->frame_count = vm->frame_count;
            cont->n_handlers = vm->n_handlers;
            cont->promise_mark = vm->promise_eval_head;
            cont->coroutine_owner = vm_coroutine_current(vm);
            vm_capture_continuation_stack(vm, cont);
            if (!vm_capture_continuation_dynamic_state(vm, cont)) {
                vm->error = 1;
                break;
            }
            vm->heap.objects[cont_ptr]->opaque.ptr = cont;
            Value cont_val = (Value){.type = VAL_CONTINUATION, .as.ptr = cont_ptr};
            vm_push(vm, proc); vm_push(vm, cont_val);
            HeapObject* cl_cc = vm->heap.objects[proc.as.ptr];
            if (!vm_ensure_frame_capacity(vm, vm->frame_count + 1)) break;
            vm->frames[vm->frame_count].return_pc = vm->pc;
            vm->frames[vm->frame_count].return_fp = vm->fp;
            vm->frames[vm->frame_count].func_pc = cl_cc->closure.func_pc;
            vm->frames[vm->frame_count].generation = vm_new_frame_generation(vm);
            vm->frames[vm->frame_count].exception_handler_frame = 0;
            vm->frames[vm->frame_count].handler_region_bracket_mark = -1;
            vm->frames[vm->frame_count].handler_region_active = 0;
            vm->frame_count++;
            vm->fp = vm->sp - 1; vm->pc = cl_cc->closure.func_pc;
            break;
        }
        case OP_INVOKE_CC: vm_exec_invoke_cc(vm); break;
        case OP_OPEN_CLOSURE: break;
        case OP_PUSH_HANDLER: vm_exec_push_handler(vm, instr.operand); break;
        case OP_POP_HANDLER: { vm_pop_handler(vm); break; }
        case OP_GET_EXN: { vm_push(vm, vm->current_exception); break; }
        case OP_RAISE_SECONDARY: { vm_raise_secondary_exception(vm); break; }
        case OP_PACK_REST: {
            int n_fixed = instr.operand;
            int n_args = vm->sp - vm->fp;
            if (n_args < n_fixed) {
                char msg[192];
                snprintf(msg, sizeof(msg), ESHKOL_ARITY_MISMATCH_PREFIX
                         "<procedure> expects at least %d argument%s but got %d",
                         n_fixed, n_fixed == 1 ? "" : "s", n_args);
                vm_raise_error_msg(vm, msg);
                break;
            }
            Value list = NIL_VAL;
            for (int i = n_args - 1; i >= n_fixed; i--) {
                Value item = vm->stack[vm->fp + i];
                int32_t p = heap_alloc(&vm->heap);
                if (p < 0) { vm->error = 1; break; }
                vm->heap.objects[p]->type = HEAP_CONS;
                vm->heap.objects[p]->cons.car = item;
                vm->heap.objects[p]->cons.cdr = list;
                if (vm->active_tape &&
                    !heap_ad_pair_nodes_set(&vm->heap, p, vm->ad_tape_generation,
                                            vm->ad_node_map[vm->fp + i], -1)) {
                    vm->error = 1;
                    break;
                }
                list = PAIR_VAL(p);
            }
            if (vm->error) break;
            vm->sp = vm->fp + n_fixed;
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = -1;
            vm_push(vm, list);
            break;
        }
        case OP_WIND_PUSH: {
            Value after = vm_pop(vm);
            Value before = vm_pop(vm);
            vm_push_wind(vm, before, after);
            break;
        }
        case OP_WIND_POP: {
            if (vm->n_winds > 0) vm->n_winds--;
            break;
        }
        case OP_GLOBAL_MARK: {
            if (instr.operand < 0 || instr.operand > STACK_SIZE || instr.operand > vm->sp) {
                fprintf(stderr, "ERROR: OP_GLOBAL_MARK %d out of bounds (sp=%d)\n",
                        instr.operand, vm->sp);
                vm->error = 1;
                break;
            }
            if (instr.operand > vm->global_top) vm->global_top = instr.operand;
            break;
        }
        /* OP_CLOSE_UPVALUE handled at line 720 — no duplicate */

        default:
            fprintf(stderr, "UNKNOWN OPCODE %d\n", instr.op);
            vm->error = 1;
            break;
        }
    }
    vm->native_escape_context = escape.previous;
#endif
}
