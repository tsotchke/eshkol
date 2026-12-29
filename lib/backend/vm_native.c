/*
 * vm_native.c — Primary vm_dispatch_native switch(fid) dispatch.
 * Helpers live in vm_native_helpers.c & vm_native_ad_io.c;
 * extended dispatch cases live in vm_native_dispatch_ext.c.
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void vm_dispatch_native_ext(VM* vm, int fid);

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void vm_dispatch_native_slow(VM* vm, int fid);

static void vm_dispatch_native(VM* vm, int fid) {
    if (vm->heap.regions.depth > 0 &&
        (vm->active_tape || !vm_native_store_audited(fid))) {
        /* An active AD tape grows payloads owned by objects outside the region,
         * which no barrier sees; every native counts as unbarriered then. */
        static int trace = -1;
        if (trace < 0) trace = vm_host_env_flag("ESHKOL_VM_REGION_TRACE_UNBARRIERED") ? 1 : 0;
        heap_note_unbarriered(&vm->heap);
        if (trace)
            fprintf(stderr, "eshkol-vm: region remembered set: native %d is not audited; "
                            "this region exit marks from the whole heap\n", fid);
    }
    if (vm_embed_native_gate(vm, fid)) return;
    vm_timers_poll_due(vm);
    /* Fast path for `force` (fid 132): recursive promise/stream forcing
     * re-enters vm_run -> vm_dispatch_native -> vm_force_promise_value -> vm_run.
     * Keeping this wrapper's stack frame tiny avoids blowing WASM's 8 MB stack
     * on deep lazy streams (e.g., SICP §4.4 query evaluator). */
    if (fid == 132) {
        Value promise = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (promise.type == VAL_FUTURE && promise.as.ptr >= 0 &&
            promise.as.ptr < vm->heap.next_free &&
            vm->heap.objects[promise.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[promise.as.ptr]->opaque.ptr;
            Value result;
            if (vm_future_force_on_caller(vm, handle, &result)) vm_push(vm, result);
            return;
        }
#endif
        vm_push(vm, vm_force_promise_value(vm, promise));
        return;
    }
    vm_dispatch_native_slow(vm, fid);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void vm_dispatch_native_slow(VM* vm, int fid) {
    if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY &&
        ESHKOL_VM_IS_PACKED_LITERAL_FID(fid)) {
        fprintf(stderr, "VM native policy rejected packed literal fid %d\n", fid);
        vm->error = 1;
        return;
    }
    if (fid >= ESHKOL_VM_PACKED_STRING_FID_BASE &&
        fid < ESHKOL_VM_PACKED_STRING_FID_LIMIT) {
        vm_dispatch_packed_literal(
            vm, fid - ESHKOL_VM_PACKED_STRING_FID_BASE, 0);
        return;
    }
    if (fid >= ESHKOL_VM_PACKED_SYMBOL_FID_BASE &&
        fid < ESHKOL_VM_PACKED_SYMBOL_FID_LIMIT) {
        vm_dispatch_packed_literal(
            vm, fid - ESHKOL_VM_PACKED_SYMBOL_FID_BASE, 1);
        return;
    }
    if (fid >= ESHKOL_VM_PACKED_APPEND_FID_BASE &&
        fid < ESHKOL_VM_PACKED_APPEND_FID_LIMIT) {
        vm_dispatch_packed_append(vm, fid - ESHKOL_VM_PACKED_APPEND_FID_BASE);
        return;
    }
    if (fid >= ESHKOL_VM_HOST_NATIVE_BASE) {
        int slot = fid - ESHKOL_VM_HOST_NATIVE_BASE;
        if (slot >= 0 && slot < g_host_native_count && g_host_natives[slot]) {
            if (g_host_natives[slot](vm) != 0) vm->error = 1;
        } else {
            vm->error = 1;
        }
        return;
    }
    if (fid >= VM_NATIVE_SHA256_EXTERN && fid <= VM_NATIVE_RANDOM_HEX_EXTERN) {
        if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
            fprintf(stderr, "VM native policy rejected content extern fid %d\n", fid);
            vm->error = 1;
            return;
        }
        vm_dispatch_content_extern(vm, fid);
        return;
    }
    if (fid >= VM_NATIVE_SQLITE_BASE && fid <= VM_NATIVE_SQLITE_CHANGES) {
        if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY &&
            vm_runtime_symbol(vm_sqlite_extern_symbol(fid))) {
            fprintf(stderr, "VM native policy rejected desktop native fid %d\n", fid);
            vm->error = 1;
            return;
        }
        /* On WASM and other hosts without the linked SQLite backend,
         * vm_runtime_symbol() is NULL and the typed helper raises a catchable
         * unsupported condition instead of invoking a missing-link stub. */
        vm_dispatch_sqlite_extern(vm, fid);
        return;
    }
    if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
        fprintf(stderr, "VM native policy rejected desktop native fid %d\n", fid);
        vm->error = 1;
        return;
    }
    if (vm_dispatch_coroutine(vm, fid) || vm_eval_env_ext_dispatch(vm, fid)) return;
    if (vm_host_dispatch(vm, fid)) return;
    switch (fid) {
    /* ══════════════════════════════════════════════════════════════════════
     * Math functions (20-35)
     * ══════════════════════════════════════════════════════════════════════ */

    /* Reverse-mode AD tracing for the transcendental unary ops: when a tape
     * is active and the operand slot is tracked, record the matching tape node
     * (ad_sin/ad_cos/...) and map the result slot to it, so a closure run under
     * `gradient` differentiates through sin/cos/exp/log/sqrt on the one tape.
     * The plain-double forward value the VM already computes matches the tape
     * node's stored value (same libm call), keeping VM/native output aligned. */
#define VM_AD_TRACE_UNARY(vm, in_node, tape_fn, is_dual) do { \
    if ((vm)->active_tape && (vm)->sp > 0) { \
        if (is_dual) { \
            (vm)->ad_node_map[(vm)->sp - 1] = -1; \
            vm_raise_error_msg((vm), "reverse-gradient: dual carriers are unsupported on the VM"); \
        } else { \
            int _node = ((in_node) != -1) \
                ? tape_fn((AdTape*)(vm)->active_tape, (in_node)) : -1; \
            if ((in_node) >= 0 && _node < 0) { \
                (vm)->ad_node_map[(vm)->sp - 1] = -1; \
                vm_raise_error_msg((vm), "reverse-gradient: tape allocation failed"); \
            } else (vm)->ad_node_map[(vm)->sp - 1] = _node; \
        } \
    } \
} while (0)
    case 20: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 20)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,377); } else vm_push(vm, FLOAT_VAL(sin(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_sin, _d); break; }
    case 21: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 21)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,378); } else vm_push(vm, FLOAT_VAL(cos(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_cos, _d); break; }
    case 22: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "tan")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 22)) break; if (a.type==VAL_DUAL) { /* tan = sin/cos */ vm_push(vm,a); vm_dispatch_native(vm,377); Value s=vm_pop(vm); vm_push(vm,a); vm_dispatch_native(vm,378); Value c=vm_pop(vm); vm_push(vm,s); vm_push(vm,c); vm_dispatch_native(vm,376); } else vm_push(vm, FLOAT_VAL(tan(as_number_vm(vm, a)))); break; }
    case 23: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 23)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,379); } else vm_push(vm, FLOAT_VAL(exp(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_exp, _d); break; }
    /* MS-05 follow-on: both this case and sqrt (25) directly below share the
     * R7RS 6.2.6 negative-exact -> complex promotion architecture (see
     * vm_math_promote_negative's doc comment) and, before this fix, also
     * shared its bug: the non-negative fallback called the heap-blind
     * as_number() rather than as_number_vm(), so `(log 1/2)` (or any
     * non-promoted exact rational/bignum operand) read as_number()'s
     * default 0.0 and answered `log(0.0)` = -inf instead of log(0.5) —
     * caught by exact_roots_test.esk's VM lane exercising the sibling sqrt
     * case with the identical operand shape. */
    case 24: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 24)) break; if (vm_math_promote_negative(vm, a, 0)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,380); } else vm_push(vm, FLOAT_VAL(log(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_log, _d); break; }
    case 25: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 25)) break; if (vm_math_promote_negative(vm, a, 1)) break;
        /* MS-05 / SW-167: R7RS 6.2.6 exact sqrt -- `a` is non-negative here
         * (a negative exact operand already promoted to complex above). */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM || a.type==VAL_RATIONAL) && vm_exact_sqrt(vm, a)) {
            VM_AD_TRACE_UNARY(vm, _in, ad_sqrt, 0); break;
        }
        /* as_number_vm, not as_number: an exact rational/bignum operand
         * that reaches here (no exact root -- e.g. (sqrt 1/2)) must still
         * convert through its heap payload, not read the heap-blind
         * as_number()'s default 0.0 (see case 24's comment above). */
        int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,381); } else vm_push(vm, FLOAT_VAL(sqrt(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_sqrt, _d); break; }
    /* floor/ceiling/round preserve exactness: (floor 2.5) is the INEXACT 2.0,
     * not the exact 2 — the integral result shape must not decide the tag. */
    /* SW-29: floor/ceiling/truncate/round of an EXACT operand must stay exact.
     * These went through as_number_vm() unconditionally, so a rational came
     * back as an inexact double — and a bignum-backed one lost every digit past
     * the 53rd. An exact integer is already its own floor/ceiling/truncation/
     * rounding, and a ratnum routes to the exact rational natives (342-345),
     * which compute in the bignum domain. Only a genuinely inexact operand
     * takes the double path. */
    case 26: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "floor")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 342); break; }
        vm_push(vm, number_val_contagious1(a, floor(as_number_vm(vm,a)))); break; }
    case 27: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "ceiling")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 343); break; }
        vm_push(vm, number_val_contagious1(a, ceil(as_number_vm(vm,a)))); break; }
    case 28: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "round")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 345); break; }
        vm_push(vm, number_val_contagious1(a, vm_round_half_even(as_number_vm(vm,a)))); break; }
    /* SW-29: `truncate` had NO implementation at all — the BUILTINS table bound
     * it to native id 190, which no case handled, so every call warned
     * "unhandled native call ID 190" and produced the empty list. */
    case 190: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "truncate")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 344); break; }
        vm_push(vm, number_val_contagious1(a, trunc(as_number_vm(vm,a)))); break; }
    case 29: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "asin")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 29)) break; vm_push_real_unary(vm, a, asin, vm_d_asin, "asin", vm_dual_inverse_trig, 0); break; }
    case 30: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "acos")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 30)) break; vm_push_real_unary(vm, a, acos, vm_d_acos, "acos", vm_dual_inverse_trig, 1); break; }
    case 31: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "atan")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 31)) break; vm_push_real_unary(vm, a, atan, vm_d_atan, "atan", vm_dual_inverse_trig, 2); break; }
    case 32: {
        if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "expt") ||
            vm_ad_reject_untraced_input(vm, vm->sp - 1, "expt")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        if (a.type==VAL_DUAL||b.type==VAL_DUAL) { vm_push(vm,a); vm_push(vm,b); vm_dispatch_native(vm,382); break; }
        if ((a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL) &&
            a.type != VAL_COMPLEX && b.type != VAL_COMPLEX) {
            VmHyperDual ah = {as_number_vm(vm, a), 0, 0, 0};
            VmHyperDual bh = {as_number_vm(vm, b), 0, 0, 0};
            if (a.type == VAL_HYPER_DUAL)
                ah = *(VmHyperDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_HYPER_DUAL)
                bh = *(VmHyperDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            VmHyperDual* result = vm_hd_pow_hd(&vm->heap.regions, &ah, &bh);
            if (!result) { vm_raise_error_msg(vm, "expt: carrier allocation failed"); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result);
            break;
        }
        /* Task #113: a complex base OR exponent promotes both and takes the
         * principal a^b = exp(b log a). Without it as_number() answered 0 for
         * the complex side and (expt z 2) silently became 0^2. */
        if (a.type==VAL_COMPLEX || b.type==VAL_COMPLEX) {
            VmComplex az32 = { .real = as_number_vm(vm, a), .imag = 0.0 }, bz32 = { .real = as_number_vm(vm, b), .imag = 0.0 };
            VmComplex* rz32;
            int32_t pz32;
            if (a.type==VAL_COMPLEX) az32 = *(VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type==VAL_COMPLEX) bz32 = *(VmComplex*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            rz32 = vm_complex_expt(&vm->heap.regions, &az32, &bz32);
            if (!rz32) { vm->error = 1; break; }
            pz32 = heap_alloc(&vm->heap);
            if (pz32 < 0) { vm->error = 1; break; }
            vm->heap.objects[pz32]->type = HEAP_COMPLEX;
            vm->heap.objects[pz32]->opaque.ptr = rz32;
            vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = pz32});
            break;
        }
        /* Exact integer base with an exact integer exponent -> exact result,
         * matching the native eshkol_bignum_pow_tagged contract (this class
         * of bug was already fixed for non-negative exponents; SW-152 adds
         * the negative-exponent and rational-base cases, which previously
         * fell to pow(as_number(a), as_number(b)) — as_number() returns 0.0
         * for VAL_RATIONAL/VAL_BIGNUM (it only reads VAL_INT/VAL_FLOAT/
         * VAL_CHAR), so (expt 1/3 50) silently printed 0 and (expt 2 -2)
         * printed 0.0 instead of the exact rational 1/4. */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM) && b.type==VAL_INT) {
            VmRegionStack* bn_rs = &vm->heap.regions;
            VmBignum* base_bn = (a.type==VAL_BIGNUM)
                ? (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr
                : bignum_from_int64(bn_rs, a.as.i);
            /* |b.as.i|, overflow-safe even for INT64_MIN (unsigned negation). */
            uint64_t mag = (b.as.i >= 0) ? (uint64_t)b.as.i : ((uint64_t)0 - (uint64_t)b.as.i);
            VmBignum* p = base_bn ? bignum_pow(bn_rs, base_bn, mag) : NULL;
            if (p) {
                if (b.as.i >= 0) { vm_push_bignum_norm(vm, p); break; }
                /* R7RS 6.2.6: exact base ^ negative exact exponent = the
                 * exact rational 1/base^|exponent|, not an inexact double
                 * (e.g. (expt 2 -2) => 1/4). (expt 0 -n): 1/0 is undefined. */
                if (bignum_is_zero(p)) {
                    vm_raise_error_msg(vm, "expt: 0 raised to a negative power");
                    break;
                }
                vm_push_rational_norm(vm,
                    vm_rational_alloc_bn(bn_rs, bignum_from_int64(bn_rs, 1), p));
                break;
            }
        }
        /* Exact rational base with an exact integer exponent -> exact
         * rational result: numerator and denominator raised independently
         * (repeated squaring), inverted for a negative exponent. Mirrors
         * native eshkol_rational_pow_tagged, which exists precisely because
         * eshkol_bignum_pow_tagged never misreads a rational base as a
         * bignum. */
        if (a.type==VAL_RATIONAL && b.type==VAL_INT) {
            if (b.as.i == 0) { vm_push(vm, INT_VAL(1)); break; }
            VmRegionStack* rs = &vm->heap.regions;
            const VmRational* ra = (const VmRational*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            uint64_t mag = (b.as.i > 0) ? (uint64_t)b.as.i : ((uint64_t)0 - (uint64_t)b.as.i);
            VmBignum* num_bn = vm_rat_num_bn(rs, ra);
            VmBignum* den_bn = vm_rat_den_bn(rs, ra);
            VmBignum* num_pow = num_bn ? bignum_pow(rs, num_bn, mag) : NULL;
            VmBignum* den_pow = den_bn ? bignum_pow(rs, den_bn, mag) : NULL;
            if (num_pow && den_pow) {
                /* A genuine VAL_RATIONAL's numerator is never 0 (that value
                 * reduces to VAL_INT 0 instead), so num_pow can't be 0 either
                 * — inverting it as a denominator never divides by zero. */
                if (b.as.i > 0) vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_pow, den_pow));
                else vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, den_pow, num_pow));
                break;
            }
        }
        /* MS-05 / SW-167: exact base ^ fractional exact rational exponent
         * -- (expt 4 1/2) => 2, (expt 8 2/3) => 4, (expt 1/27 1/3) => 1/3.
         * Falls through to the inexact pow() below when the exact root
         * doesn't exist (or the base is negative -- vm_exact_rational_pow
         * checks that itself and returns 0). */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM || a.type==VAL_RATIONAL) &&
            b.type==VAL_RATIONAL && vm_exact_rational_pow(vm, a, b)) {
            break;
        }
        vm_push(vm, FLOAT_VAL(pow(as_number_vm(vm,a), as_number_vm(vm,b)))); break; }
    /* SW-40: min/max are SELECTION operators — the result IS one of the
     * operands — so a forward-mode derivative through them must carry the
     * SELECTED operand's tangent. Native ArithmeticCodegen::min/max open with
     * exactly this arm (see their "DUAL NUMBER PATH" blocks: promote both
     * sides, compare primals, pack the chosen dual). The VM had no such arm:
     * both operands fell through to as_number_vm(), which returns a dual's
     * primal and DISCARDS its tangent, so the result came back a bare flonum
     * and every derivative through min/max read 0 while the primal stayed
     * correct. A zero derivative is the worst shape of silent-wrong for an AD
     * system: it is indistinguishable from a legitimate stationary point.
     *
     * Tie-breaking mirrors native exactly — FCmpOLE for min and FCmpOGE for
     * max both select the LEFT operand when the primals are equal, which is
     * also what the double path below does.
     *
     * The hyper-dual arm is the second-order twin (VAL_HYPER_DUAL is the VM's
     * {f,f1,f2,f12} carrier); lbl_ABS already treats the two carriers this way
     * and min/max now agree with it. */
    case 33: case 34: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, fid == 33 ? "min" : "max") ||
                            vm_ad_reject_untraced_input(vm, vm->sp - 1, fid == 33 ? "min" : "max")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        const int want_max = (fid == 34);
        if (a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL) {
            VmHyperDual ah = {as_number_vm(vm,a), 0.0, 0.0, 0.0};
            VmHyperDual bh = {as_number_vm(vm,b), 0.0, 0.0, 0.0};
            if (a.type == VAL_HYPER_DUAL) ah = *(VmHyperDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_HYPER_DUAL) bh = *(VmHyperDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            const VmHyperDual* pick = want_max ? ((ah.f >= bh.f) ? &ah : &bh)
                                               : ((ah.f <= bh.f) ? &ah : &bh);
            VmHyperDual* out = vm_hd_make(&vm->heap.regions, pick->f, pick->f1, pick->f2, pick->f12);
            if (!out) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, out);
            break;
        }
        if (a.type == VAL_DUAL || b.type == VAL_DUAL) {
            VmDual* ad_ptr = a.type == VAL_DUAL
                ? (VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr : NULL;
            VmDual* bd_ptr = b.type == VAL_DUAL
                ? (VmDual*)vm->heap.objects[b.as.ptr]->opaque.ptr : NULL;
            /* A Taylor tower is a complete coefficient series. Selection
             * operators must select that original carrier, not reconstruct a
             * first-order dual and discard c[2..K]. */
            if ((ad_ptr && vm_dual_is_series(ad_ptr)) ||
                (bd_ptr && vm_dual_is_series(bd_ptr))) {
                VmRational ascratch, bscratch;
                const VmRational* ar = vm_taylor_exact_primal(vm, a, ad_ptr, &ascratch);
                const VmRational* br = vm_taylor_exact_primal(vm, b, bd_ptr, &bscratch);
                int pick_left;
                if (ar && br) {
                    int cmp = vm_rational_compare_exact_values(
                        &vm->heap.regions, ar, br);
                    pick_left = want_max ? (cmp >= 0) : (cmp <= 0);
                } else {
                    /* as_number_vm reads a carrier's primal, recursively. */
                    double ap = as_number_vm(vm, a);
                    double bp = as_number_vm(vm, b);
                    pick_left = want_max ? (ap >= bp) : (ap <= bp);
                }
                vm_push(vm, pick_left ? a : b);
                break;
            }
            VmDual ad = { .primal = as_number_vm(vm,a), .tangent = 0.0 };
            VmDual bd = { .primal = as_number_vm(vm,b), .tangent = 0.0 };
            if (a.type == VAL_DUAL) ad = *(VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_DUAL) bd = *(VmDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            const VmDual* pick = want_max ? ((ad.primal >= bd.primal) ? &ad : &bd)
                                          : ((ad.primal <= bd.primal) ? &ad : &bd);
            VmDual* out = vm_dual_make(&vm->heap.regions, pick->primal, pick->tangent);
            if (!out) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, out);
            break;
        }
        /* Exact and double paths below are MASTER's, verbatim in behaviour:
         * the both-exact ordering tier (#439, SW-32 — min/max agreeing with the
         * engine's own `<`) in front of the exact-wide tier (#432, SW-18/SW-28),
         * then the double fallback. The dual arms above sit in FRONT of all of
         * them, so the changes compose: a dual operand never reaches an exact
         * tier, and an exact operand never reaches a dual arm. */
        if (vm_tag_is_exact_number(a) && vm_tag_is_exact_number(b)) {
            int cmp = vm_bignum_compare_vals(vm,a,b);
            vm_push(vm, (want_max ? (cmp >= 0) : (cmp <= 0)) ? a : b); break; }
        if (vm_either_exact_wide(a,b)) {
            int cmp = vm_bignum_compare_vals(vm,a,b);
            vm_push(vm, (want_max ? (cmp >= 0) : (cmp <= 0)) ? a : b); break; }
        double da=as_number_vm(vm,a),db=as_number_vm(vm,b);
        vm_push(vm, number_val_contagious(a,b, want_max ? (da>db?da:db) : (da<db?da:db))); break; }
    case 35: { int call_sp = vm->sp, call_pc = vm->pc;
        int input_slot = vm->sp - 1;
        int input_node = (vm->active_tape && input_slot >= 0 && input_slot < STACK_SIZE)
            ? vm->ad_node_map[input_slot] : -1;
        Value a = vm_pop(vm);
        if (vm->active_tape && (a.type == VAL_COMPLEX || a.type == VAL_DUAL || a.type == VAL_HYPER_DUAL)) {
            vm_raise_error_msg(vm, "reverse-gradient: abs of complex/dual carriers is unsupported on the VM");
            break;
        }
        if (a.type==VAL_DUAL) { vm_push(vm,a); vm_dispatch_native(vm,383); }
        else if (a.type==VAL_RATIONAL) { vm_push(vm,a); vm_dispatch_native(vm,336); }
        else if (a.type==VAL_BIGNUM) { vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); }
        else vm_push(vm, number_val_contagious1(a, fabs(as_number_vm(vm,a))));
        if (!vm->error && vm->pc == call_pc && vm->sp == call_sp && vm->sp > 0)
            vm_ad_record_unary_result(vm, input_node, a, vm->sp - 1, ad_abs);
        break; }
    /* modulo, remainder, quotient — first-class closure versions */
    /* Each of the three used to `break` on a zero divisor with a bare
     * vm->error = 1 and NO message.  Combined with the VM's old exit-0 that
     * made a division by zero completely invisible: no diagnostic, no exit
     * status, and every later top-level form silently dropped.  Every fatal
     * path here now names itself on stderr. */
    case 36: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "modulo") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "modulo")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* Inexactness is contagious, including when the exact operand is a
         * bignum or i128. Keep an integral inexact result as a float. */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { vm_raise_error_msg(vm, "MODULO BY ZERO"); break; }
            double r = fmod(x, y);
            if (r != 0.0 && signbit(r) != signbit(y)) r += y;
            vm_push(vm, FLOAT_VAL(r)); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2119); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'m'); break; }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        /* `modulo` by zero is fatal for exact AND inexact operands — native
         * raises "division by zero" for both (modulo 1 0) and (modulo 1 0.0). */
        if (ib==0){ vm_raise_error_msg(vm, "MODULO BY ZERO"); break; }
        if (ia == INT64_MIN && ib == -1) { vm_push(vm, INT_VAL(0)); break; }
        int64_t r=vm_i64_remainder_nonzero(ia, ib); if(r!=0&&((r^ib)<0)) r+=ib;
        vm_push(vm, INT_VAL(r)); break; }
    case 37: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "remainder") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "remainder")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* Native remainder treats an inexact zero divisor as fatal too. */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { vm_raise_error_msg(vm, "REMAINDER BY ZERO"); break; }
            vm_push(vm, FLOAT_VAL(fmod(x, y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2107); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'r'); break; }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib==0){ vm_raise_error_msg(vm, "REMAINDER BY ZERO"); break; }
        if (ia == INT64_MIN && ib == -1) { vm_push(vm, INT_VAL(0)); break; }
        vm_push(vm, INT_VAL(vm_i64_remainder_nonzero(ia, ib))); break; }
    case 38: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "quotient") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "quotient")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* `quotient` truncates toward zero and preserves inexact contagion.
         * Do the division in double so large results never pass through an
         * int64 conversion (which both wrapped and made them exact). */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { vm_raise_error_msg(vm, "DIVIDE BY ZERO"); break; }
            vm_push(vm, FLOAT_VAL(trunc(x / y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2106); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'q'); break; }
        /* Exact fixnums must stay in the integer domain.  Converting them
         * through double first rounds values near INT64_MAX to 2^63; the
         * implementation-defined conversion back to int64_t then turns a
         * positive dividend into INT64_MIN.  That made quotient silently
         * return -4611686018427387904 for
         * (quotient 9223372036854775806 2). */
        if (a.type == VAL_INT && b.type == VAL_INT) {
            if (b.as.i == 0) { vm_raise_error_msg(vm, "DIVIDE BY ZERO"); break; }
            if (a.as.i == INT64_MIN && b.as.i == -1) {
                /* The exact quotient does not fit a fixnum; promote it to
                 * the VM's arbitrary-precision integer representation. */
                vm_bignum_arith(vm, a, b, 'q');
                break;
            }
            vm_push(vm, INT_VAL(a.as.i / b.as.i));
            break;
        }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib==0){ vm_raise_error_msg(vm, "DIVIDE BY ZERO"); break; }
        vm_push(vm, INT_VAL(ia/ib)); break; }
    case 39: { Value b = vm_pop(vm); Value a = vm_pop(vm);
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { fprintf(stderr, "FLOOR QUOTIENT BY ZERO\n"); vm->error = 1; break; }
            vm_push(vm, FLOAT_VAL(floor(x / y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            int oka = 0, okb = 0;
            __int128 x = vm_coerce_i128(vm, a, &oka);
            __int128 y = vm_coerce_i128(vm, b, &okb);
            if (!oka || !okb) { fprintf(stderr, "ERROR: floor-quotient: expected integer operands\n"); vm->error = 1; break; }
            if (y == 0) { fprintf(stderr, "ERROR: floor-quotient: division by zero\n"); vm->error = 1; break; }
            vm_push_i128(vm, eshkol_i128_floor_quotient(x, y));
            break;
        }
        if (vm_either_bignum(a, b)) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 36);
            Value m = vm_pop(vm);
            vm_push(vm, a); vm_push(vm, m); vm_dispatch_native(vm, 143);
            Value adjusted = vm_pop(vm);
            vm_push(vm, adjusted); vm_push(vm, b); vm_dispatch_native(vm, 38);
            break;
        }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib == 0) { fprintf(stderr, "FLOOR QUOTIENT BY ZERO\n"); vm->error = 1; break; }
        if (ia == INT64_MIN && ib == -1) {
            vm_bignum_arith(vm, a, b, 'q');
            break;
        }
        int64_t q = ia / ib, r = vm_i64_remainder_nonzero(ia, ib);
        if (r != 0 && ((ia < 0) != (ib < 0))) q -= 1;
        vm_push(vm, INT_VAL(q));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Predicates (40-50)
     * ══════════════════════════════════════════════════════════════════════ */
    /* SW-31: the sign and parity predicates used as_number(), which reads a
     * heap-boxed value's .as union as an int64 and answers 0.0 — so every
     * rational, bignum and i128 was reported as neither positive nor negative,
     * (zero? 1/3) answered #t, and (odd? <bignum>) was always #f. The exact
     * tags are compared through the exact comparator the ordering opcodes use;
     * only a genuinely inexact operand goes through a double.
     * These are the FIRST-CLASS routes ((map positive? xs)); the inline
     * compiled forms lower to opcodes that were already exact. */
    case 40: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) > 0
            : as_number_vm(vm, a) > 0)); break; }
    case 41: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) < 0
            : as_number_vm(vm, a) < 0)); break; }
    case 42: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_parity_is_odd(vm, a))); break; }
    case 43: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!vm_num_parity_is_odd(vm, a))); break; }
    case 44: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) == 0
            : as_number_vm(vm, a) == 0)); break; }
    case 45: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_PAIR)); break; }
    case 46: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(a))); break; } /* number? (SW-31) */
    case 47: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_STRING)); break; }
    case 48: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_BOOL)); break; }
    case 49: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CLOSURE)); break; }
    case 50: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_VECTOR)); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * String operations (51-56) — legacy IDs
     * ══════════════════════════════════════════════════════════════════════ */
    case 51: { /* number->string (n, radix) — radix defaults to 10 via prelude wrapper */
        Value radix_val = vm_pop(vm);
        Value a = vm_pop(vm);
        int radix = (radix_val.type == VAL_INT) ? (int)radix_val.as.i : 10;
        /* SW-157: the decimal path used to fall through to `as_number(a)` for
         * every non-VAL_INT tag, which is a double coercion that only knows
         * VAL_INT/FLOAT/CHAR and reads a rational or bignum as 0.0 — so
         * (number->string (/ (expt 7 30) (expt 11 25))), an exact
         * bignum-backed rational, printed "0". Route VAL_RATIONAL/VAL_BIGNUM
         * (and everything else) through the shared exact/inexact formatter
         * that also backs print_value_mode's display of the same tags. */
        if ((radix == 10 || radix <= 1 || radix > 36) &&
            (a.type == VAL_RATIONAL || a.type == VAL_BIGNUM)) {
            VmString* s = vm_number_value_to_string(vm, a);
            if (s) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_STRING;
                    vm->heap.objects[ptr]->opaque.ptr = s;
                    vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                    break;
                }
            }
            vm_push(vm, NIL_VAL);
            break;
        }
        char buf[128];
        if (radix == 10 || radix <= 1 || radix > 36) {
            if (a.type == VAL_INT) snprintf(buf, sizeof(buf), "%lld", (long long)a.as.i);
            else eshkol_dtoa_shortest(buf, sizeof(buf), as_number(a));
        } else {
            int64_t n = (a.type == VAL_INT) ? a.as.i : (int64_t)as_number(a);
            if (n == 0) { buf[0] = '0'; buf[1] = '\0'; }
            else {
                static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
                char tmp[128]; int pos = 0, neg = (n < 0);
                uint64_t un = neg ? (uint64_t)(-(n + 1)) + 1 : (uint64_t)n;
                while (un > 0) { tmp[pos++] = digits[un % (uint64_t)radix]; un /= (uint64_t)radix; }
                if (neg) tmp[pos++] = '-';
                for (int i = 0; i < pos; i++) buf[i] = tmp[pos - 1 - i];
                buf[pos] = '\0';
            }
        }
        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 55: { Value b = vm_pop(vm); Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(as_number(a) == as_number(b))); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * I/O (60-61)
     * ══════════════════════════════════════════════════════════════════════ */
    case 60: vm_newline_current(vm); vm_push(vm, (Value){.type = VAL_VOID}); break;
    case 61: { Value v = vm_pop(vm); vm_emit_current(vm, v, 0); vm_push(vm, (Value){.type = VAL_VOID}); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * List/apply (70-73)
     * ══════════════════════════════════════════════════════════════════════ */
    case 70: case VM_NATIVE_APPLY_PACKED: { /* apply */
        /* Legacy 70 still consumes (procedure, final-list). New variadic
         * preambles pack after two fixed arguments and supply a third tail
         * containing any further leading operands and the final list. */
        Value packed = fid == VM_NATIVE_APPLY_PACKED ? vm_pop(vm) : NIL_VAL;
        Value args_list = vm_pop(vm);
        Value func = vm_pop(vm);
        /* Push closure below args (OP_CALL convention: closure at fp-1) */
        vm_push(vm, func);
        int argc = 0;
        int invalid_prefix = 0;
        while (packed.type == VAL_PAIR) {
            if (!is_heap_type(vm, packed, HEAP_CONS) || vm->sp >= STACK_SIZE) {
                invalid_prefix = 1;
                break;
            }
            vm_push(vm, args_list);
            argc++;
            args_list = vm->heap.objects[packed.as.ptr]->cons.car;
            packed = vm->heap.objects[packed.as.ptr]->cons.cdr;
        }
        if (vm->error) break;
        if (invalid_prefix) {
            vm_raise_error_msg(vm, "apply: invalid prefix or VM stack capacity exceeded");
            break;
        }
        if (packed.type != VAL_NIL) {
            vm_raise_error_msg(vm, "apply: invalid packed argument tail");
            break;
        }
        if (vm_apply_variadic(vm, func, argc, args_list)) break;
        Value cur = args_list;
        int invalid_tail = 0;
        /* `apply` has no language-level sixteen-argument limit.  The old
         * fixed cap silently dropped the tail of a proper argument list, so
         * (apply + (list ...)) returned a plausible partial sum with exit 0.
         * Use the VM stack as the actual finite resource and fail loudly if
         * the caller asks for more arguments than this invocation can hold. */
        while (cur.type == VAL_PAIR && vm->sp < STACK_SIZE) {
            if (!is_heap_type(vm, cur, HEAP_CONS)) {
                invalid_tail = 1;
                break;
            }
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, cur.as.ptr, vm->ad_tape_generation, 0) : -1;
            vm_push(vm, vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            argc++;
        }
        if (vm->error) break;
        if (invalid_tail) {
            vm_raise_error_msg(vm, "apply: final argument must be a proper list");
            break;
        }
        if (cur.type == VAL_PAIR) {
            fprintf(stderr, "ERROR: apply: argument list exceeds VM stack capacity\n");
            vm->error = 1;
            break;
        }
        if (cur.type != VAL_NIL) {
            vm_raise_error_msg(vm, "apply: final argument must be a proper list");
            break;
        }
        /* Match native spread dispatch. Negative arities denote variadic
         * or legacy closures, so the rest list itself stays unbounded. */
        if (func.type == VAL_CLOSURE && is_heap_type(vm, func, HEAP_CLOSURE) &&
            vm->heap.objects[func.as.ptr]->closure.arity > ESHKOL_MAX_VALUE_CALL_PARAMETERS) {
            vm_apply_width_error(vm);
            break;
        }
        /* Parameters, continuations and closures share OP_CALL's exact
         * admission/arity contract instead of bypassing it here. */
        (void)vm_enter_call(vm, argc, vm->pc);
        break;
    }
    case 71: { /* length */
        Value lst = vm_pop(vm);
        int len = 0;
        while (lst.type == VAL_PAIR) { len++; if (len > 1000000) { vm->error = 1; break; } lst = vm->heap.objects[lst.as.ptr]->cons.cdr; }
        if (vm->error) break;
        /* R7RS length takes a proper list. Any other operand (a vector,
         * tensor, string, number, or a list whose final cdr is not '())
         * raises the same catchable condition native raises. */
        if (lst.type != VAL_NIL) {
            vm_raise_error_msg(vm, "length: argument is not a proper list");
            break;
        }
        vm_push(vm, INT_VAL(len));
        break;
    }
    case 72: { /* reverse */
        Value lst = vm_pop(vm);
        Value result = NIL_VAL;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr < 0) { vm->error = 1; break; }
            vm->heap.objects[ptr]->type = HEAP_CONS;
            vm->heap.objects[ptr]->cons.car = car;
            vm->heap.objects[ptr]->cons.cdr = result;
            result = PAIR_VAL(ptr);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, result);
        break;
    }
    case 73: { /* append */
        Value b = vm_pop(vm), a = vm_pop(vm);
        if (a.type == VAL_NIL) { vm_push(vm, b); break; }
        Value rev = NIL_VAL;
        Value cur2 = a;
        while (cur2.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[cur2.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = rev;
            rev = PAIR_VAL(p);
            cur2 = vm->heap.objects[cur2.as.ptr]->cons.cdr;
        }
        Value result2 = b;
        while (rev.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[rev.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = result2;
            result2 = PAIR_VAL(p);
            rev = vm->heap.objects[rev.as.ptr]->cons.cdr;
        }
        vm_push(vm, result2);
        break;
    }

    /* Compound list accessors (77-106; 100-101 are reserved).  The compiler lowers call-position
     * c[ad]+r forms to the same CAR/CDR sequence.  Builtin values reach this
     * dispatcher through the preamble closure, so keep the family in one
     * path table rather than adding one implementation per spelling. */
    case 77: case 78: case 79: case 80: case 81: case 82: case 83:
    case 84: case 85: case 86: case 87: case 88: case 89: case 90:
    case 91: case 92: case 93: case 94: case 95: case 96: case 97:
    case 98: case 99: case 102: case 103: case 104: case 105: case 106: {
        static const char* const accessor_paths[107] = {
            [77] = "da",   [78] = "dd",   [79] = "aa",   [80] = "dda",  [81] = "ad",
            [82] = "aaa",  [83] = "daa",  [84] = "ada",  [85] = "aad",  [86] = "dad",
            [87] = "add",  [88] = "ddd",  [89] = "aaaa", [90] = "daaa", [91] = "adaa",
            [92] = "ddaa", [93] = "aada", [94] = "dada", [95] = "adda", [96] = "ddda",
            [97] = "aaad", [98] = "daad", [99] = "adad", [102] = "ddad", [103] = "aadd",
            [104] = "dadd", [105] = "addd", [106] = "dddd"
        };
        Value result = vm_pop(vm);
        const char* path = accessor_paths[fid];
        int raised = 0;
        for (const char* step = path; *step; step++) {
            if (result.type != VAL_PAIR) {
                vm_raise_error_msg(vm, *step == 'a'
                    ? "car: argument is not a pair"
                    : "cdr: argument is not a pair");
                raised = 1;
                break;
            }
            HeapObject* pair = vm->heap.objects[result.as.ptr];
            result = (*step == 'a') ? pair->cons.car : pair->cons.cdr;
        }
        if (!raised) vm_push(vm, result);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * List search: member (137), assoc (138)
     * ══════════════════════════════════════════════════════════════════════ */
    case 137: { /* member: (member obj list) — returns sublist starting from obj, or #f */
        Value lst = vm_pop(vm), obj = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (vm_deep_equal(vm, car, obj)) {
                vm_push(vm, lst); break;
            }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        if (lst.type != VAL_PAIR) vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 138: { /* assoc: (assoc key alist) — returns (key . val) pair, or #f */
        Value alist = vm_pop(vm), key = vm_pop(vm);
        int found = 0;
        while (alist.type == VAL_PAIR) {
            Value pair = vm->heap.objects[alist.as.ptr]->cons.car;
            if (pair.type == VAL_PAIR) {
                Value car = vm->heap.objects[pair.as.ptr]->cons.car;
                if (vm_deep_equal(vm, car, key)) {
                    vm_push(vm, pair); found = 1; break;
                }
            }
            alist = vm->heap.objects[alist.as.ptr]->cons.cdr;
        }
        if (!found) vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 139: { /* memq: (memq obj list) — identity-based search (eq?) */
        Value lst = vm_pop(vm), obj = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (vm_identity_equal(vm, car, obj)) {
                vm_push(vm, lst); break;
            }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        if (lst.type != VAL_PAIR) vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 140: { /* vector->list: preserve element order */
        Value vec_val = vm_pop(vm);
        if (!vm_require_container(vm, vec_val, VM_CONTAINER_VECTOR, "vector->list", "a vector")) break;
        if (!is_valid_heap_ptr(vm, vec_val.as.ptr) ||
            vm->heap.objects[vec_val.as.ptr]->type != HEAP_VECTOR) {
            vm_raise_error_msg(vm, "vector->list: expected a vector");
            break;
        }
        VmVector* vec = (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr;
        Value result = NIL_VAL;
        if (vec) {
            for (int i = vec->len - 1; i >= 0; i--) {
                int32_t p = heap_alloc(&vm->heap);
                if (p < 0) { vm->error = 1; break; }
                vm->heap.objects[p]->type = HEAP_CONS;
                vm->heap.objects[p]->cons.car = vec->items[i];
                vm->heap.objects[p]->cons.cdr = result;
                result = PAIR_VAL(p);
            }
        }
        if (!vm->error) vm_push(vm, result);
        break;
    }

    case 227: { /* list->vector: (list->vector lst) → #(elts...)
                 * Native id 227: previously the name table aliased
                 * list->vector to id 139 (memq), so it silently returned #f. */
        Value lst = vm_pop(vm);
        int n = 0;
        for (Value cur = lst; cur.type == VAL_PAIR; cur = vm->heap.objects[cur.as.ptr]->cons.cdr) n++;
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_VECTOR;
        VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!v) { vm->error = 1; break; }
        v->len = n; v->cap = n;
        v->items = n ? (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value)) : NULL;
        if (n && !v->items) { vm->error = 1; break; }
        int i = 0;
        for (Value cur = lst; cur.type == VAL_PAIR; cur = vm->heap.objects[cur.as.ptr]->cons.cdr)
            v->items[i++] = vm->heap.objects[cur.as.ptr]->cons.car;
        vm->heap.objects[p]->opaque.ptr = v;
        vm_push(vm, (Value){VAL_VECTOR, {.ptr = p}});
        break;
    }

    case 229: vm_exec_set_car(vm); break; /* set-car! */
    case 230: vm_exec_set_cdr(vm); break; /* set-cdr! */

    case 228: { /* char-from-int: tag an integer codepoint as a VAL_CHAR.
                 * Emitted by the compiler for #\x literals so display/char?
                 * distinguish a character from its integer code point. */
        Value a = vm_pop(vm);
        vm_push(vm, (Value){.type = VAL_CHAR, .as.i = (int64_t)as_number(a)});
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Make-vector (260)
     * ══════════════════════════════════════════════════════════════════════ */
    case 260: {
        Value fill = vm_pop(vm);
        Value n_val = vm_pop(vm);
        (void)fill;
        int n = (int)as_number(n_val);
        if (n < 0) n = 0;
        if (n > 256) n = 256;
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        vm->heap.objects[ptr]->type = HEAP_VECTOR;
        vm_push(vm, (Value){.type = VAL_VECTOR, .as.ptr = ptr});
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Complex Number Operations (300-319)
     * ══════════════════════════════════════════════════════════════════════ */
    case 300: case 301: case 302: case 303: case 304: case 305: case 306:
    case 307: case 308: case 309: case 310: case 311: case 312: case 313:
    case 314: case 315: case 316: case 317: case 318: case 319: {
        if (vm->active_tape && ((AdTape*)vm->active_tape)->allow_complex_intermediates)
            vm_trace_complex_primitive(vm, fid, vm_complex_arity(fid));
        else
            vm_complex_native_value(vm, fid);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Native 128-bit Integer Operations (2100-2118)
     *
     * Distinct wrapping fixed-width type OFF the numeric tower. Shares the pure
     * arithmetic core in <eshkol/core/i128.h> with the native runtime. Fatal
     * vm->error on bad operand / div-by-zero / out-of-range shift, matching the
     * base VM's own integer-arithmetic error convention.
     * ══════════════════════════════════════════════════════════════════════ */
    case 2100: { /* (i128 x) / (int->i128 x): construct from a fixnum */
        Value x = vm_pop(vm);
        if (x.type == VAL_I128) { vm_push(vm, x); break; }
        if (x.type != VAL_INT) {
            fprintf(stderr, "ERROR: i128: argument must be an exact integer\n");
            vm->error = 1; break;
        }
        vm_push_i128(vm, (__int128)x.as.i);
        break;
    }
    case 2101: { /* (string->i128 s) */
        Value s = vm_pop(vm);
        VmString* str = vm_value_as_string(vm, s);
        __int128 v;
        if (!str || !eshkol_i128_parse(str->data, (size_t)str->byte_len, &v)) {
            fprintf(stderr, "ERROR: string->i128: not a valid 128-bit integer\n");
            vm->error = 1; break;
        }
        vm_push_i128(vm, v);
        break;
    }
    case 2102: { /* (i128? x) */
        Value x = vm_pop(vm);
        vm_push(vm, BOOL_VAL(x.type == VAL_I128));
        break;
    }
    case 2103: case 2104: case 2105: case 2106: case 2107: case 2119: { /* add/sub/mul/quot/rem/floor-rem */
        Value b = vm_pop(vm), a = vm_pop(vm);
        int oka = 0, okb = 0;
        __int128 x = vm_coerce_i128(vm, a, &oka);
        __int128 y = vm_coerce_i128(vm, b, &okb);
        if (!oka || !okb) {
            fprintf(stderr, "ERROR: i128 arithmetic: argument must be an i128\n");
            vm->error = 1; break;
        }
        __int128 r;
        switch (fid) {
            case 2103: r = eshkol_i128_add(x, y); break;
            case 2104: r = eshkol_i128_sub(x, y); break;
            case 2105: r = eshkol_i128_mul(x, y); break;
            case 2106:
                if (y == 0) { fprintf(stderr, "ERROR: i128-quotient: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_quotient(x, y); break;
            case 2107:
                if (y == 0) { fprintf(stderr, "ERROR: i128-remainder: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_remainder(x, y); break;
            default: /* 2119: generic modulo/floor-remainder */
                if (y == 0) { fprintf(stderr, "ERROR: i128-floor-remainder: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_floor_remainder(x, y); break;
        }
        vm_push_i128(vm, r);
    i128_arith_done:
        break;
    }
    case 2108: { /* (i128-neg n) */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128-neg: argument must be an i128\n"); vm->error = 1; break; }
        vm_push_i128(vm, eshkol_i128_neg(x));
        break;
    }
    case 2109: case 2110: case 2111: { /* shl / ashr / lshr */
        Value cnt = vm_pop(vm), a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128 shift: value must be an i128\n"); vm->error = 1; break; }
        if (cnt.type != VAL_INT || cnt.as.i < 0 || cnt.as.i > 127) {
            fprintf(stderr, "ERROR: i128 shift: count out of range [0,127]\n");
            vm->error = 1; break;
        }
        unsigned c = (unsigned)cnt.as.i;
        __int128 r = (fid == 2109) ? eshkol_i128_shl(x, c)
                   : (fid == 2110) ? eshkol_i128_ashr(x, c)
                                   : eshkol_i128_lshr(x, c);
        vm_push_i128(vm, r);
        break;
    }
    case 2112: case 2113: case 2114: case 2115: case 2116: { /* = < > <= >= */
        Value b = vm_pop(vm), a = vm_pop(vm);
        int oka = 0, okb = 0;
        __int128 x = vm_coerce_i128(vm, a, &oka);
        __int128 y = vm_coerce_i128(vm, b, &okb);
        if (!oka || !okb) {
            fprintf(stderr, "ERROR: i128 compare: argument must be an i128\n");
            vm->error = 1; break;
        }
        int c = eshkol_i128_cmp(x, y);
        int r = (fid == 2112) ? (c == 0)
              : (fid == 2113) ? (c < 0)
              : (fid == 2114) ? (c > 0)
              : (fid == 2115) ? (c <= 0)
                              : (c >= 0);
        vm_push(vm, BOOL_VAL(r));
        break;
    }
    case 2117: { /* (i128->string n) */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128->string: argument must be an i128\n"); vm->error = 1; break; }
        char buf[ESHKOL_I128_STR_MAX];
        size_t len = eshkol_i128_format(x, buf);
        VmString* str = vm_string_new(&vm->heap.regions, buf, (int)len);
        if (!str) { vm->error = 1; break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, str);
        break;
    }
    case 2118: { /* (i128->int n): narrow to fixnum, fatal if out of range */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128->int: argument must be an i128\n"); vm->error = 1; break; }
        if (x < (__int128)INT64_MIN || x > (__int128)INT64_MAX) {
            fprintf(stderr, "ERROR: i128->int: value does not fit in a fixnum\n");
            vm->error = 1; break;
        }
        vm_push(vm, INT_VAL((int64_t)x));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Rational Number Operations (330-349)
     * ══════════════════════════════════════════════════════════════════════ */
    case 330: case 331: case 332: case 333: case 334: case 335: case 336:
    case 337: case 338: case 339: case 340: case 341: case 342: case 343:
    case 344: case 345: case 346: case 347: case 348: case 349: {
        VmArena* rat_arena = vm_active_arena(&vm->heap.regions);
        switch (fid) {
        case 330: { Value denom = vm_pop(vm), num = vm_pop(vm);
            VmRational* r;
            if (num.type == VAL_BIGNUM || denom.type == VAL_BIGNUM) {
                /* SW-156: a `/`-syntax rational literal whose numerator or
                 * denominator overflows int64 (e.g. 1/123456789012345678901234567890)
                 * arrives here as a VAL_BIGNUM operand — as_number() only
                 * handles VAL_INT/FLOAT/CHAR and silently reads any other tag
                 * as 0.0, which used to clamp the bignum half to 0 (then to
                 * denominator 1) before it ever reached vm_rational_make's
                 * int64 pair. Build the exact bignum-backed rational instead,
                 * via the same normalize/reduce/demote path arithmetic
                 * results already use (vm_rational_alloc_bn, SW-18). */
                VmRegionStack* rs = &vm->heap.regions;
                VmBignum* num_bn = (num.type == VAL_BIGNUM)
                    ? (VmBignum*)vm->heap.objects[num.as.ptr]->opaque.ptr
                    : bignum_from_int64(rs, (int64_t)as_number(num));
                VmBignum* den_bn = (denom.type == VAL_BIGNUM)
                    ? (VmBignum*)vm->heap.objects[denom.as.ptr]->opaque.ptr
                    : bignum_from_int64(rs, (int64_t)as_number(denom));
                r = (num_bn && den_bn) ? vm_rational_alloc_bn(rs, num_bn, den_bn) : NULL;
            } else {
                r = vm_rational_make(rat_arena, (int64_t)as_number(num), (int64_t)as_number(denom));
            }
            if (!r) { vm_push(vm, NIL_VAL); break; }
            /* Canonical push (SW-18's vm_push_rational_norm), same as every
             * arithmetic result: a reduced-to-denominator-1 rational collapses
             * to a plain integer (fixnum or bignum) instead of staying a
             * VAL_RATIONAL box. Without this, a `/`-literal like
             * 246913578024691357802469135780/2 (which reduces to the bignum
             * 123456789012345678901234567890/1) printed "…/1" — the bignum
             * arm of print_value_mode's VAL_RATIONAL case only ever sees a
             * genuinely-reduced fraction from every OTHER exact-rational
             * producer, which all already funnel through this same helper. */
            vm_push_rational_norm(vm, r);
            break; }
        case 331: case 332: case 333: case 334: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* Classify by the operands' RUNTIME TAGS before entering the exact
             * int64 rational domain.  The `(int64_t)as_number(...)` seed below
             * can only represent an exact fixnum, so every other tag has to be
             * routed first:
             *
             *   FLOAT  — R7RS 6.2.2 inexact contagion: the whole operation is
             *            inexact.  Truncating the flonum into a numerator threw
             *            it away, so (* 0.5493061443340549 1/3) evaluated
             *            (* 0 1/3) and answered the exact 0 — and (+ 0.5 1/3)
             *            answered 1/3.  Every mixed flonum/ratnum + - * / was
             *            wrong this way, in both operand orders.
             *   BIGNUM — exact, and now carried EXACTLY: the rational
             *            substrate is bignum-capable (SW-18/ESH-0105), so a
             *            bignum operand stays on the exact path instead of
             *            taking the correctly-rounded inexact fallback this
             *            branch used to apply.  Reading it as a numerator
             *            answered 0, which also made `(/ 1/3 <bignum>)` a
             *            spurious DIVIDE BY ZERO.
             *            Pinned: tests/vm_parity/found/bignum_exact_rational.esk. */
            if (a_val.type == VAL_FLOAT || b_val.type == VAL_FLOAT) {
                double x = as_number_vm(vm, a_val), y = as_number_vm(vm, b_val);
                double r = (fid == 331) ? x + y : (fid == 332) ? x - y
                         : (fid == 333) ? x * y : x / y;
                vm_push(vm, FLOAT_VAL(r)); break;
            }
            /* Both operands are EXACT (fixnum, bignum or rational).  R7RS
             * 6.2.2: the result must be exact too — never a double. */
            VmRational a_scratch, b_scratch;
            const VmRational* a_r = vm_coerce_rational(vm, a_val, &a_scratch);
            const VmRational* b_r = vm_coerce_rational(vm, b_val, &b_scratch);
            if (!a_r || !b_r) { vm->error = 1; break; }
            /* Exact division by an exact zero is a catchable language error,
             * matching the native backend and allowing `guard` to handle it.
             * Reject it before rational arithmetic so `(/ 1/2 0)` cannot
             * silently produce an inexact value. */
            if (fid == 334 &&
                (b_r->is_big ? bignum_is_zero(b_r->big_num) : b_r->num == 0)) {
                vm_raise_error_msg(vm, VM_EXACT_DIV_ZERO); break;
            }
            char rop = (fid == 331) ? '+' : (fid == 332) ? '-'
                     : (fid == 333) ? '*' : '/';
            VmRational* result =
                vm_rational_arith_exact(&vm->heap.regions, a_r, b_r, rop);
            /* NULL can no longer mean "too big" — the exact path has no size
             * ceiling — so it is a genuine allocation failure. */
            vm_push_rational_norm(vm, result);
            break; }
        case 335: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_neg_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, number_val_contagious1(v, -as_number_vm(vm, v))); break; }
        case 336: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_abs_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, number_val_contagious1(v, fabs(as_number_vm(vm, v)))); break; }
        case 337: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_inv_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, FLOAT_VAL(1.0 / as_number(v))); break; }
        case 338: case 339: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* Same tag routing as 331-334: a FLOAT or BIGNUM operand cannot be
             * seeded into an int64 numerator, and truncating it there compared
             * the wrong value (`(rational<? 0.2 1/3)` compared 0 against 1/3). */
            if (a_val.type == VAL_FLOAT || b_val.type == VAL_FLOAT) {
                double x = as_number_vm(vm, a_val), y = as_number_vm(vm, b_val);
                if (fid == 338) vm_push(vm, INT_VAL(x < y ? -1 : x > y ? 1 : 0));
                else vm_push(vm, BOOL_VAL(x == y));
                break;
            }
            /* SW-18: a BIGNUM operand used to be compared through doubles, so
             * two exact values differing by less than one ULP of their
             * magnitude compared EQUAL.  Exact operands compare exactly. */
            VmRational a_scratch, b_scratch;
            const VmRational* a_r = vm_coerce_rational(vm, a_val, &a_scratch);
            const VmRational* b_r = vm_coerce_rational(vm, b_val, &b_scratch);
            if (!a_r || !b_r) { vm->error = 1; break; }
            if (fid == 338)
                vm_push(vm, INT_VAL(vm_rational_compare_exact(&vm->heap.regions, a_r, b_r)));
            else vm_push(vm, BOOL_VAL(vm_rational_equal_exact(a_r, b_r)));
            break; }
        case 340: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(vm_rational_to_double(r))); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 341: { Value v = vm_pop(vm);
            VmRational* r = vm_rational_from_int(rat_arena, (int64_t)as_number(v));
            if (!r) { vm_push(vm, NIL_VAL); break; }
            int32_t ptr = heap_alloc(&vm->heap); if (ptr < 0) { vm->error = 1; break; }
            vm->heap.objects[ptr]->type = HEAP_RATIONAL; vm->heap.objects[ptr]->opaque.ptr = r;
            vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr}); break; }
        case 342: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_floor_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_floor(r))); }
            else vm_push(vm, INT_VAL((int64_t)floor(as_number(v)))); break; }
        case 343: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_ceil_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_ceil(r))); }
            else vm_push(vm, INT_VAL((int64_t)ceil(as_number(v)))); break; }
        case 344: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_truncate_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_truncate(r))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 345: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_round_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_round(r))); }
            else vm_push(vm, INT_VAL((int64_t)vm_round_half_even(as_number(v)))); break; }
        case 346: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: a big rational's half is a bignum, not an int64. */
                if (r->is_big) vm_push_bignum_norm(vm, r->big_num);
                else vm_push(vm, INT_VAL(vm_rational_numerator(r))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 347: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: a big rational's half is a bignum, not an int64. */
                if (r->is_big) vm_push_bignum_norm(vm, r->big_den);
                else vm_push(vm, INT_VAL(vm_rational_denominator(r))); }
            else vm_push(vm, INT_VAL(1)); break; }
        case 348: { Value b_v = vm_pop(vm), a_v = vm_pop(vm);
            vm_push(vm, INT_VAL(vm_rational_gcd((int64_t)as_number(a_v), (int64_t)as_number(b_v)))); break; }
        case 349: {
            Value tol = vm_pop(vm), x = vm_pop(vm);
            const double xf = x.type == VAL_FLOAT ? x.as.f : 0.0;
            const double ef = tol.type == VAL_FLOAT ? tol.as.f : 0.0;
            if (!isfinite(xf) || !isfinite(ef)) {
                vm_push(vm, FLOAT_VAL(isfinite(xf) && isinf(ef) ? 0.0 :
                                      isinf(xf) && isfinite(ef) ? xf : NAN));
                break;
            }
            VmRational xs, ts;
            const VmRational* value = vm_taylor_exact_primal(vm, x, x.type == VAL_DUAL ? (VmDual*)vm->heap.objects[x.as.ptr]->opaque.ptr : NULL, &xs);
            const VmRational* epsilon = vm_taylor_exact_primal(vm, tol, tol.type == VAL_DUAL ? (VmDual*)vm->heap.objects[tol.as.ptr]->opaque.ptr : NULL, &ts);
            VmRational* r = vm_rationalize_exact(&vm->heap.regions, value, epsilon);
            if (r && (x.type == VAL_FLOAT || tol.type == VAL_FLOAT))
                vm_push(vm, FLOAT_VAL(vm_rational_to_double(r)));
            else
                vm_push_rational_norm(vm, r);
            break;
        }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bignum Operations (350-369)
     * ══════════════════════════════════════════════════════════════════════ */
    case 350: case 351: case 352: case 353: case 354: case 355: case 356:
    case 357: case 358: case 359: case 360: case 361: case 362: case 363:
    case 364: case 365: case 366: case 367: case 368: case 369: {
        VmRegionStack* bn_rs = &vm->heap.regions;
        switch (fid) {
        case 350: { Value v = vm_pop(vm); VmBignum* b = bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b); break; }
        case 351: { Value v = vm_pop(vm);
            /* SW-155: a VAL_STRING's heap object stores a VmString* (byte_len/
             * char_len/data), not a raw C string — the previous cast read the
             * struct's first bytes as text instead of following ->data, so
             * this call (now reachable from bignum integer-literal codegen)
             * fed bignum_from_string() garbage instead of the digit text. */
            const char* s = "0";
            if (v.type == VAL_STRING && vm->heap.objects[v.as.ptr]->opaque.ptr) {
                VmString* vs = (VmString*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                if (vs->data) s = vs->data;
            }
            VmBignum* b = bignum_from_string(bn_rs, s);
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b); break; }
        case 352: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) {
                VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                char* s = bignum_to_string(bn_rs, b);
                if (!s) { vm->error = 1; break; }
                VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
            } else {
                char buf[32]; snprintf(buf, sizeof(buf), "%lld", (long long)(int64_t)as_number(v));
                char* s = (char*)vm_alloc(bn_rs, strlen(buf)+1); if (s) strcpy(s, buf);
                if (!s) { vm->error = 1; break; }
                VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
            } break; }
        case 353: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) { VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(bignum_to_double(b))); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 354: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) { VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr; int ov=0; vm_push(vm, INT_VAL(bignum_to_int64(b, &ov))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 355: case 356: case 357: case 358: case 359: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            if ((fid == 358 || fid == 359) && bignum_is_zero(b_bn)) {
                vm_raise_error_msg(vm, fid == 358 ? VM_QUOTIENT_DIV_ZERO : VM_REMAINDER_DIV_ZERO);
                break;
            }
            VmBignum* result = NULL;
            switch (fid) { case 355: result=bignum_add(bn_rs,a_bn,b_bn); break; case 356: result=bignum_sub(bn_rs,a_bn,b_bn); break;
                case 357: result=bignum_mul(bn_rs,a_bn,b_bn); break; case 358: result=bignum_div(bn_rs,a_bn,b_bn); break; case 359: result=bignum_mod(bn_rs,a_bn,b_bn); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 360: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_neg(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 361: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_abs_val(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 362: { Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmBignum* base_bn = (base_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[base_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(base_val));
            if (!base_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_pow(bn_rs, base_bn, (uint64_t)(int64_t)as_number(exp_val));
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 363: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            vm_push(vm, INT_VAL(bignum_compare(a_bn, b_bn))); break; }
        case 364: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_gcd(bn_rs, a_bn, b_bn);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 365: case 366: case 367: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = NULL;
            switch (fid) { case 365: result=bignum_bitwise_and(bn_rs,a_bn,b_bn); break; case 366: result=bignum_bitwise_or(bn_rs,a_bn,b_bn); break; case 367: result=bignum_bitwise_xor(bn_rs,a_bn,b_bn); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 368: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_bitwise_not(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 369: { Value shift_val = vm_pop(vm), v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            int shift = (int)as_number(shift_val);
            VmBignum* result = (shift >= 0) ? bignum_shift_left(bn_rs, b, shift) : bignum_shift_right(bn_rs, b, -shift);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Dual Number Operations (370-389)
     * ══════════════════════════════════════════════════════════════════════ */
    case 370: case 371: case 372: case 373: case 374: case 375: case 376:
    case 377: case 378: case 379: case 380: case 381: case 382: case 383:
    case 384: case 385: case 386: case 387: case 388: case 389: {
        VmRegionStack* dual_rs = &vm->heap.regions;
        vm->heap.regions.dual_error = NULL;
        switch (fid) {
        case 370: { Value tangent = vm_pop(vm), primal = vm_pop(vm);
            VmDual* d = vm_dual_make(dual_rs, as_number_vm(vm, primal), as_number_vm(vm, tangent));   /* ESH-0410 */
            if (!d) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, d); break; }
        case 371: { Value v = vm_pop(vm);
            if (v.type == VAL_DUAL) { VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(d->primal)); }
            else vm_push(vm, FLOAT_VAL(as_number_vm(vm, v))); break; }   /* ESH-0410 */
        case 372: { Value v = vm_pop(vm);
            if (v.type == VAL_DUAL) { VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(d->tangent)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 373: case 374: case 375: case 376: {
            /* ESH-0410: as_number() knows only the IMMEDIATE tags, so a
             * VAL_RATIONAL / VAL_BIGNUM operand meeting a live dual silently
             * became 0.0 and `(derivative (lambda (s) (* 1/2 s s)) 0.4)`
             * answered a plausible, wrong number. as_number_vm() is the VM's
             * heap-aware coercion (ESH-0393 already switched the AD point reads
             * to it); the dual arithmetic was simply inconsistent with it. */
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* vm_dual_operand() IS the heap-aware coercion this comment asks
             * for, and additionally carries the operand's exact rational. */
            VmDual a_d = vm_dual_operand(vm, a_val);
            VmDual b_d = vm_dual_operand(vm, b_val);
            VmDual* result = NULL;
            switch (fid) { case 373: result=vm_dual_add(dual_rs,&a_d,&b_d); break; case 374: result=vm_dual_sub(dual_rs,&a_d,&b_d); break;
                case 375: result=vm_dual_mul(dual_rs,&a_d,&b_d); break; case 376: result=vm_dual_div(dual_rs,&a_d,&b_d); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 377: case 378: case 379: case 380: case 381:
        case 383: case 384: case 385: case 386: case 387: {
            Value v = vm_pop(vm);
            /* First-class transcendental closures use the dual entry IDs
             * (377..), but a nested complex derivative must stay on the
             * complex carrier path instead of vm_dual_operand's scalar
             * coercion.  Inline opcode dispatch already handles this case;
             * mirror it here for the first-class/native closure route. */
            if (v.type == VAL_COMPLEX) {
                VmComplex z = *(VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                VmComplex* cz = NULL;
                switch (fid) {
                    case 377: cz = vm_complex_sin(&vm->heap.regions, &z); break;
                    case 378: cz = vm_complex_cos(&vm->heap.regions, &z); break;
                    case 379: cz = vm_complex_exp(&vm->heap.regions, &z); break;
                    case 380: cz = vm_complex_log(&vm->heap.regions, &z); break;
                    case 381: cz = vm_complex_sqrt(&vm->heap.regions, &z); break;
                    default: break;
                }
                vm_push_complex_result(vm, cz);
                break;
            }
            VmDual a_d = vm_dual_operand(vm, v);   /* ESH-0410: heap-aware */
            VmDual* result = NULL;
            switch (fid) { case 377: result=vm_dual_sin(dual_rs,&a_d); break; case 378: result=vm_dual_cos(dual_rs,&a_d); break;
                case 379: result=vm_dual_exp(dual_rs,&a_d); break; case 380: result=vm_dual_log(dual_rs,&a_d); break;
                case 381: result=vm_dual_sqrt(dual_rs,&a_d); break; case 383: result=vm_dual_abs(dual_rs,&a_d); break;
                case 384: result=vm_dual_neg(dual_rs,&a_d); break; case 385: result=vm_dual_relu(dual_rs,&a_d); break;
                case 386: result=vm_dual_sigmoid(dual_rs,&a_d); break; case 387: result=vm_dual_tanh(dual_rs,&a_d); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 382: { Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmDual a_d = vm_dual_operand(vm, base_val);   /* ESH-0410 */
            VmDual b_d = vm_dual_operand(vm, exp_val);
            VmDual* result = vm_dual_pow_active(dual_rs, &a_d, &b_d);
            if (!result) { vm_raise_error_msg(vm, "expt: carrier allocation failed"); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 388: { Value v = vm_pop(vm);
            VmDual* d = vm_dual_from_double(dual_rs, as_number_vm(vm, v));   /* ESH-0410 */
            if (!d) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, d); break; }
        case 389: { Value dual_val = vm_pop(vm), scalar_val = vm_pop(vm);
            VmDual a_d = { .primal = as_number_vm(vm, dual_val), .tangent = 0.0 };   /* ESH-0410 */
            if (dual_val.type == VAL_DUAL) a_d = *(VmDual*)vm->heap.objects[dual_val.as.ptr]->opaque.ptr;
            VmDual* result = vm_dual_scale(dual_rs, as_number_vm(vm, scalar_val), &a_d);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        /* SW-219: an operation with no value (exact division by exact zero,
         * at any depth of a carrier) raises; its placeholder result is
         * discarded. */
        if (vm->heap.regions.dual_error) {
            const char* msg = vm->heap.regions.dual_error;
            vm->heap.regions.dual_error = NULL;
            (void)vm_pop(vm);
            vm_raise_error_msg(vm, msg);
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Hyper-Dual Numbers (1900-1921) — exact second derivatives
     * ══════════════════════════════════════════════════════════════════════ */
    case 1900: case 1901: case 1902: case 1903: case 1904:
    case 1905: case 1906: case 1907: case 1908: case 1909:
    case 1910: case 1911: case 1912: case 1913: case 1914:
    case 1915: case 1916: case 1917: case 1918: case 1919:
    case 1920: case 1921: {
        VmRegionStack* hd_rs = &vm->heap.regions;
        switch (fid) {
        case 1900: { /* make-hyper-dual(f, f1, f2, f12) */
            Value f12v = vm_pop(vm), f2v = vm_pop(vm), f1v = vm_pop(vm), fv = vm_pop(vm);
            VmHyperDual* h = vm_hd_make(hd_rs, as_number(fv), as_number(f1v), as_number(f2v), as_number(f12v));
            if (!h) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, h); break; }
        case 1901: { Value v = vm_pop(vm); /* f component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f)); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 1902: { Value v = vm_pop(vm); /* f1 component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f1)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1903: { Value v = vm_pop(vm); /* f2 component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f2)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1904: { Value v = vm_pop(vm); /* f12 — the second derivative */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f12)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1905: case 1906: case 1907: case 1908: { /* binary: add/sub/mul/div */
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmHyperDual a_h = {as_number(a_val), 0, 0, 0}, b_h = {as_number(b_val), 0, 0, 0};
            if (a_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[a_val.as.ptr]->opaque.ptr;
            if (b_val.type == VAL_HYPER_DUAL) b_h = *(VmHyperDual*)vm->heap.objects[b_val.as.ptr]->opaque.ptr;
            VmHyperDual* result = NULL;
            switch (fid) {
                case 1905: result = vm_hd_add(hd_rs, &a_h, &b_h); break;
                case 1906: result = vm_hd_sub(hd_rs, &a_h, &b_h); break;
                case 1907: result = vm_hd_mul(hd_rs, &a_h, &b_h); break;
                case 1908: result = vm_hd_div(hd_rs, &a_h, &b_h); break;
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1909: case 1910: case 1911: case 1912: case 1913:
        case 1914: case 1916: case 1917: case 1918: case 1919: { /* unary */
            Value v = vm_pop(vm);
            VmHyperDual a_h = {as_number(v), 0, 0, 0};
            if (v.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            VmHyperDual* result = NULL;
            switch (fid) {
                case 1909: result = vm_hd_neg(hd_rs, &a_h); break;
                case 1910: result = vm_hd_sin(hd_rs, &a_h); break;
                case 1911: result = vm_hd_cos(hd_rs, &a_h); break;
                case 1912: result = vm_hd_exp(hd_rs, &a_h); break;
                case 1913: result = vm_hd_log(hd_rs, &a_h); break;
                case 1914: result = vm_hd_sqrt(hd_rs, &a_h); break;
                case 1916: result = vm_hd_abs(hd_rs, &a_h); break;
                case 1917: result = vm_hd_relu(hd_rs, &a_h); break;
                case 1918: result = vm_hd_sigmoid(hd_rs, &a_h); break;
                case 1919: result = vm_hd_tanh(hd_rs, &a_h); break;
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1915: { /* pow(base, exp) */
            Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmHyperDual a_h = {as_number_vm(vm, base_val), 0, 0, 0};
            if (base_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[base_val.as.ptr]->opaque.ptr;
            VmHyperDual* result;
            if (exp_val.type == VAL_HYPER_DUAL) {
                VmHyperDual b_h = *(VmHyperDual*)vm->heap.objects[exp_val.as.ptr]->opaque.ptr;
                result = vm_hd_pow_hd(hd_rs, &a_h, &b_h);
            } else {
                result = vm_hd_pow(hd_rs, &a_h, as_number_vm(vm, exp_val));
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1920: { /* from-double */
            Value v = vm_pop(vm);
            VmHyperDual* h = vm_hd_from_double(hd_rs, as_number(v));
            if (!h) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, h); break; }
        case 1921: { /* scale(scalar, hd) */
            Value hd_val = vm_pop(vm), scalar_val = vm_pop(vm);
            VmHyperDual a_h = {as_number(hd_val), 0, 0, 0};
            if (hd_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[hd_val.as.ptr]->opaque.ptr;
            VmHyperDual* result = vm_hd_scale(hd_rs, as_number(scalar_val), &a_h);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * AD Operations (390-409) — reverse-mode tape + forward-mode derivative
     * ══════════════════════════════════════════════════════════════════════ */
    case 2082: { /* ad-reset-counters! */
        vm->ad_primal_calls = 0;
        vm->ad_reverse_passes = 0;
        vm->ad_tape_allocations = 0;
        vm->ad_tape_nodes = 0;
        vm->ad_scalar_ad_nodes = 0;
        vm->ad_tensor_ad_nodes = 0;
        vm->ad_finite_difference_evals = 0;
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2083: { vm_push(vm, INT_VAL((int64_t)vm->ad_primal_calls)); break; }
    case 2084: { vm_push(vm, INT_VAL((int64_t)vm->ad_reverse_passes)); break; }
    case 2085: { vm_push(vm, INT_VAL((int64_t)vm->ad_tape_allocations)); break; }
    case 2089: { vm_push(vm, INT_VAL((int64_t)vm->ad_scalar_ad_nodes)); break; }
    case 2090: { vm_push(vm, INT_VAL((int64_t)vm->ad_tensor_ad_nodes)); break; }
    case 2086: { vm_push(vm, INT_VAL((int64_t)vm->ad_finite_difference_evals)); break; }
    case 2088: { /* ad-note-finite-difference! — report ONE FD perturbation eval */
        vm->ad_finite_difference_evals++;
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2087: { /* ad-counters -> ordered seven-entry association list */
        Value result = NIL_VAL;
        result = vm_cons_value(vm, vm_alist_entry(vm, "finite-difference-evals",
                               INT_VAL((int64_t)vm->ad_finite_difference_evals)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tape-nodes",
                               INT_VAL((int64_t)vm->ad_tape_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tensor-ad-nodes",
                               INT_VAL((int64_t)vm->ad_tensor_ad_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "scalar-ad-nodes",
                               INT_VAL((int64_t)vm->ad_scalar_ad_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tape-allocations",
                               INT_VAL((int64_t)vm->ad_tape_allocations)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "reverse-passes",
                               INT_VAL((int64_t)vm->ad_reverse_passes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "primal-calls",
                               INT_VAL((int64_t)vm->ad_primal_calls)), result);
        vm_push(vm, result);
        break;
    }
    case 390: { /* ad-tape-new */
        AdTape* tape = ad_tape_new(&vm->heap.regions);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_AD_TAPE, VAL_AD_TAPE, tape);
        break;
    }
    case 391: { /* ad-const(tape, value) */
        Value val = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_const(tape, as_number(val))));
        break;
    }
    case 392: { /* ad-var(tape, value) */
        Value val = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_var(tape, as_number(val))));
        break;
    }
    case 393: { /* derivative: (derivative f x) → f'(x) using forward-mode dual numbers */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        /* SW-06: `diff` compiles to this same native call (see
         * the retired compiler's historical "diff" entry, both aliased to fid 393), so
         * `(diff '(* x x) 'x)` — a QUOTED s-expression, not a callable —
         * reaches here as f_val. vm_ad_call_closure() -> vm_call_closure_
         * from_native() silently returns NIL_VAL for anything that isn't
         * VAL_CLOSURE, which then falls into "non-dual result = constant
         * function" below and pushes a fabricated 0 — indistinguishable
         * from a correct zero derivative. Symbolic differentiation of
         * already-quoted data is not implemented (v1.3.5 tracker); raise
         * instead of guessing. */
        if (f_val.type != VAL_CLOSURE) {
            vm_raise_error_msg(vm,
                "derivative: the first argument must be a callable function; "
                "symbolic differentiation of a quoted expression (e.g. "
                "(diff '(* x x) 'x)) is not yet implemented on the VM");
            break;
        }
        /* ADR-0027: inside a live pass, or at a point that is already a
         * carrier (a curried `(derivative (derivative f))`, a nested
         * holomorphic derivative), the pass runs as an order-1 level. This
         * replaces the refusal ESH-0369 had to raise for a flat carrier. */
        if (vm_ad_runs_as_level(vm, x_val)) {
            Value d = vm_derivative_level(vm, f_val, x_val);
            if (!vm->error) vm_push(vm, d);
            break;
        }
        /* SW-191: seed a complex evaluation point with the holomorphic unit
         * tangent dz=1, then return the complex tangent of the result. */
        if (x_val.type == VAL_COMPLEX) {
            VmComplex *z = (VmComplex*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
            VmComplex *seed = vm_complex_new_d(&vm->heap.regions,
                                               z->real, z->imag, 1.0, 0.0);
            if (!seed) { vm_push(vm, NIL_VAL); break; }
            Value complex_arg = vm_complex_value(vm, seed);
            Value result = vm_ad_call_closure(vm, f_val, &complex_arg, 1);
            if (result.type != VAL_COMPLEX || result.as.ptr < 0) {
                vm_raise_error_msg(vm, "derivative: complex function did not return a complex value");
                break;
            }
            Value dz = vm_ad_level_read(vm, result, 0, 1, 1, 0);
            if (!vm->error) vm_push(vm, dz);
            break;
        }
        /* Create dual number: x + 1ε
         *
         * ESH-0393: seeded via as_number_vm(), not as_number(). as_number()
         * knows only the IMMEDIATE tags, so a VAL_RATIONAL point silently
         * became 0.0 and `(derivative (lambda (x) (* x x)) 1/3)` answered 0 on
         * the VM where the native backend answers 0.666…. as_number_vm() is
         * the VM's own heap-aware coercion (it unwraps rationals and duals) and
         * was already what the gradient primitive used — the AD natives here
         * were simply inconsistent with it. Same change applies to the
         * jacobian/hessian/divergence/curl/laplacian/directional-derivative
         * point and direction reads below. */
        /* SW-85: seed EXACTLY when the point is exact. An exact point through
         * exactness-preserving arithmetic must give an exact derivative on
         * every substrate — native's Taylor-tower exact tier (ESH-0394) has
         * answered 2/3 here since #393 while the VM answered
         * 0.6666666666666666, numerically equal and silently less exact.
         * An inexact point takes the unchanged double path below. */
        VmDual* d = NULL;
        VmRational* xr = vm_exact_rational_of(vm, x_val);
        if (xr) d = vm_dual_make_exact_seed(&vm->heap.regions, xr);
        if (!d) d = vm_dual_make(&vm->heap.regions, as_number_vm(vm, x_val), 1.0);
        if (!d) { vm_push(vm, FLOAT_VAL(0)); break; }
        int32_t dptr = heap_alloc(&vm->heap);
        if (dptr < 0) { vm->error = 1; break; }
        vm->heap.objects[dptr]->type = HEAP_DUAL;
        vm->heap.objects[dptr]->opaque.ptr = d;
        Value dual_arg = (Value){.type = VAL_DUAL, .as.ptr = dptr};
        /* Call f(dual) via closure bridge */
        Value result = vm_ad_call_closure(vm, f_val, &dual_arg, 1);
        /* Extract tangent = derivative. An exact tangent survived every
         * operation the function applied, so it is pushed as an exact Value;
         * the moment any transcendental ran, the exact halves are gone and
         * this falls back to the double — R7RS contagion, decided by the
         * carrier rather than re-derived here. */
        {
            Value dv = vm_ad_level_read(vm, result, 0, 1, 1, xr != NULL);
            if (!vm->error) vm_push(vm, dv);
        }
        break;
    }
    case 394: case 395: case 396: case 397: { /* ad-add, ad-sub, ad-mul, ad-div(tape, left, right) */
        Value right = vm_pop(vm), left = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        int result = -1;
        switch (fid) {
            case 394: result = ad_add(tape, (int)left.as.i, (int)right.as.i); break;
            case 395: result = ad_sub(tape, (int)left.as.i, (int)right.as.i); break;
            case 396: result = ad_mul(tape, (int)left.as.i, (int)right.as.i); break;
            case 397: result = ad_div(tape, (int)left.as.i, (int)right.as.i); break;
        }
        vm_push(vm, INT_VAL(result));
        break;
    }
    case 398: case 399: case 400: case 401: case 402:
    case 403: case 404: case 405: case 406: case 407: { /* ad unary ops(tape, node) */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        int result = -1;
        int idx = (int)node.as.i;
        switch (fid) {
            case 398: result = ad_sin(tape, idx); break;
            case 399: result = ad_cos(tape, idx); break;
            case 400: result = ad_exp(tape, idx); break;
            case 401: result = ad_log(tape, idx); break;
            case 402: result = ad_sqrt(tape, idx); break;
            case 403: result = ad_neg(tape, idx); break;
            case 404: result = ad_abs(tape, idx); break;
            case 405: result = ad_relu(tape, idx); break;
            case 406: result = ad_sigmoid(tape, idx); break;
            case 407: result = ad_tanh(tape, idx); break;
        }
        vm_push(vm, INT_VAL(result));
        break;
    }
    case 408: { /* ad-backward(tape, output_node) */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        ad_backward(tape, (int)node.as.i);
        vm_push(vm, NIL_VAL); /* backward is side-effectful */
        break;
    }
    case 409: { /* ad-gradient(tape, node) → gradient value */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, FLOAT_VAL(0.0)); break; }
        int idx = (int)node.as.i;
        if (idx >= 0 && idx < tape->len) {
            vm_push(vm, FLOAT_VAL(tape->nodes[idx].gradient));
        } else {
            vm_push(vm, FLOAT_VAL(0.0));
        }
        break;
    }
    case 1841: { /* ad-tape-release(tape) - VM arena-backed logical release */
        Value tape_val = vm_pop(vm);
        if (tape_val.type == VAL_AD_TAPE && is_heap_type(vm, tape_val, HEAP_AD_TAPE)) {
            vm->heap.objects[tape_val.as.ptr]->opaque.ptr = NULL;
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 1842: { /* ad-node-value/ad-value(tape, node) → forward value */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, FLOAT_VAL(0.0)); break; }
        vm_push(vm, FLOAT_VAL(ad_get_value(tape, (int)node.as.i)));
        break;
    }
    case 1843: { /* ad-tape-length(tape) */
        Value tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        vm_push(vm, INT_VAL(tape ? tape->len : 0));
        break;
    }
    case 1844: { /* ad-pow(tape, base_node, exponent_node) */
        Value exponent = vm_pop(vm), base = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_pow(tape, (int)base.as.i, (int)exponent.as.i)));
        break;
    }
    case 1849: { /* dual? */
        Value value = vm_pop(vm);
        vm_push(vm, BOOL_VAL(value.type == VAL_DUAL));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Tensor Core Operations (410-420)
     * ══════════════════════════════════════════════════════════════════════ */
    /* ── (tensor ...) constructor (fids 473/474) ───────────────────────────
     *
     * `tensor` is NOT make-tensor. The language spells it variadically, either
     * as leading exact-integer DIMS followed by exactly product(dims) values —
     * (tensor 2 2 1.0 2.0 3.0 4.0) is the 2x2 matrix — or as a bare list of
     * values, (tensor 1.3 -0.7), or as a single rectangular nested collection.
     * The VM's BUILTINS table aliased the name to make-tensor's 2-arg native
     * (fid 410), so it read only the FIRST TWO arguments and every form was
     * silently wrong: (tensor 2 2 1.0 2.0 3.0 4.0) built the 2-element tensor
     * #(2 2), (tensor 4 0.5 -1.0 2.0 1.5) built four copies of 0.5, and a
     * nested list produced (). PARITY.tsv nonetheless claimed vm-supported.
     *
     * Dims-vs-values is resolved exactly as the native path does: take the
     * LONGEST prefix of leading exact integers whose product equals the number
     * of remaining arguments. Nothing matching means the arguments are a flat
     * vector of values. (tensor 1 2) is therefore shape (1) holding 2, while
     * (tensor 2 3) is the flat #(2 3) — 2*3 != 0 and 2 != 1.
     */
    case 473: case 474: {
        /* 473: the (tensor a b c ...) special form passes its arguments as a
         *      list, built by the compiler.
         * 474: the first-class `tensor` closure passes ONE value, which is
         *      treated as that single argument. */
        Value arg_src = vm_pop(vm);
        /* The argument list is sized from the CALL: a variadic constructor's
         * arity must be governed by how many arguments were written, not by a
         * fixed `Value args[N]` (which clamped the walk and silently dropped
         * every argument past N). */
        int n_args = 0;
        Value* args = NULL;
        if (fid == 473) {
            int64_t n_avail = 0;
            for (Value c = arg_src; c.type == VAL_PAIR && is_valid_heap_ptr(vm, c.as.ptr);
                 c = vm->heap.objects[c.as.ptr]->cons.cdr) n_avail++;
            args = vm_ad_arg_slots(vm, n_avail);
            if (n_avail > 0 && !args) { vm_raise_error_msg(vm, "tensor: allocation failed"); break; }
            Value cur = arg_src;
            while (cur.type == VAL_PAIR && n_args < (int)n_avail) {
                args[n_args++] = vm->heap.objects[cur.as.ptr]->cons.car;
                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            }
        } else {
            args = vm_ad_arg_slots(vm, 1);
            if (!args) { vm_raise_error_msg(vm, "tensor: allocation failed"); break; }
            args[n_args++] = arg_src;
        }
        if (n_args == 0 || !args) {
            vm_raise_error_msg(vm, "tensor: needs at least one argument");
            break;
        }

        /* A single collection argument is a nested-collection literal. */
        if (n_args == 1 && vm_tensor_collection_len(vm, args[0]) >= 0) {
            const char* nest_err = NULL;
            VmTensor* nested = vm_tensor_from_nested(vm, args[0], &nest_err);
            if (!nested) {
                vm_raise_error_msg(vm, nest_err ? nest_err
                    : "tensor: not a rectangular nested collection");
                break;
            }
            VM_PUSH_TENSOR(vm, nested);
            break;
        }

        /* Longest leading run of exact integers that can serve as dims. */
        int max_dims = n_args - 1;
        if (max_dims > VM_TENSOR_MAX_DIMS) max_dims = VM_TENSOR_MAX_DIMS;
        int n_leading = 0;
        while (n_leading < max_dims && args[n_leading].type == VAL_INT
               && args[n_leading].as.i > 0)
            n_leading++;

        int64_t shape[VM_TENSOR_MAX_DIMS];
        int n_dims = 0, first_value = 0;
        for (int k = n_leading; k >= 1 && n_dims == 0; k--) {
            int64_t product = 1;
            for (int i = 0; i < k; i++) {
                if (product > INT64_MAX / args[i].as.i) { product = -1; break; }
                product *= args[i].as.i;
            }
            if (product != (int64_t)(n_args - k)) continue;
            for (int i = 0; i < k; i++) shape[i] = args[i].as.i;
            n_dims = k;
            first_value = k;
        }
        if (n_dims == 0) { /* flat vector of values */
            shape[0] = n_args; n_dims = 1; first_value = 0;
        }

        VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, n_dims);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        /* Every element goes through the slot store boundary: a derivative
         * carrier is kept whole instead of being read as its primal (SW-197),
         * and a value that is not a number is refused rather than stored as
         * the 0.0 as_number_vm answers for it. */
        int stored = 1, derivative_stored = 1;
        Value cell = arg_src;
        if (vm->active_tape && fid == 473)
            for (int j = 0; j < first_value; ++j)
                cell = vm->heap.objects[cell.as.ptr]->cons.cdr;
        for (int64_t i = 0; i < t->total && stored; i++) {
            stored = vm_tensor_store_value(vm, t, i, args[first_value + i]);
            if (stored && vm->active_tape) {
                int node = fid == 473
                    ? heap_ad_pair_field_node(&vm->heap, cell.as.ptr, vm->ad_tape_generation, 0)
                    : vm->ad_node_map[vm->sp];
                derivative_stored = vm_tensor_write_node(vm, t, i, node);
                if (!derivative_stored) break;
                if (fid == 473) cell = vm->heap.objects[cell.as.ptr]->cons.cdr;
            }
        }
        if (!derivative_stored) break;
        if (!stored) {
            vm_raise_error_msg(vm, "tensor: value has no representation in a numeric tensor slot");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 410: { /* make-tensor(shape, fill) */
        Value fill = vm_pop(vm), shape_val = vm_pop(vm);
        int n_dims = 0;
        /* MS-04 / SW-166: as_number_vm (not the heap-blind as_number) so a
         * fill value that is an exact rational or bignum, e.g.
         * (make-tensor (list 2 2) 1/2), converts to its correctly-rounded
         * double rather than silently reading as 0.0. */
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n_dims);
        if (!shape || n_dims == 0) {
            vm_raise_error_msg(vm, "make-tensor: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_fill(&vm->heap.regions, shape, n_dims, as_number_vm(vm, fill));
        if (!t) {
            vm_raise_error_msg(vm, "make-tensor: invalid or overflowing shape");
            break;
        }        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 478: { /* tensor-apply: ordinary callable invocation per scalar. */
        Value callable = vm_pop(vm), input = vm_pop(vm);
        /* Validate even an empty input. No spelling-based substitutions. */
        if (callable.type != VAL_CLOSURE && callable.type != VAL_PARAMETER_OBJ &&
            callable.type != VAL_CONTINUATION) {
            vm_raise_error_msg(vm, "tensor-apply: expected a callable"); break;
        }
        VmTensor* source = vm_tensor_operand_carrier(vm, input, "tensor-apply");
        if (!source) break;
        VmTensor* output = vm_tensor_new(&vm->heap.regions, source->shape, source->n_dims);
        if (!output) { vm_raise_error_msg(vm, "tensor-apply: allocation failed"); break; }
        for (int64_t i = 0; i < source->total && !vm->error; ++i) {
            Value element = vm_tensor_element_value(vm, source, i);
            if (vm->error) break;
            int elem_node = vm->active_tape
                ? vm_tensor_operand_node(vm, input, source, i)
                : -1;
            int mapped_node = -1;
            Value mapped = vm->active_tape
                ? vm_call_closure_from_native_traced_args(
                    vm, callable, &element, &elem_node, 1, &mapped_node)
                : vm_call_closure_from_native(vm, callable, &element, 1);
            if (vm->error) break;
            if (mapped.type == VAL_DUAL && !output->dual_data) {
                output->dual_data = (VmDual*)vm_alloc(&vm->heap.regions,
                    (size_t)source->total * sizeof(VmDual));
                if (!output->dual_data) {
                    vm_raise_error_msg(vm, "tensor-apply: allocation failed"); break;
                }
                memset(output->dual_data, 0, (size_t)source->total * sizeof(VmDual));
                for (int64_t j = 0; j < i; ++j)
                    output->dual_data[j].primal = output->data[j];
                output->dtype = VM_TENSOR_DTYPE_DUAL;
            }
            output->data[i] = as_number_vm(vm, mapped);
            if (output->dual_data) output->dual_data[i] = vm_dual_operand(vm, mapped);
            if (vm->active_tape && mapped_node >= 0) {
                if (!vm_tensor_write_node(vm, output, i, mapped_node)) break;
            }
        }
        if (!vm->error) VM_PUSH_TENSOR(vm, output);
        break;
    }
    case 411: { /* tensor-ref(tensor, indices) — flat or multi-dim access */
        Value idx_val = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-ref");
        if (!t) break;   /* raised: push nothing */
        /* Single int/float index: flat access; list: multi-dim */
        if (idx_val.type == VAL_INT || idx_val.type == VAL_FLOAT) {
            int64_t flat = (int64_t)as_number(idx_val);
            /* Parity contract: out of range is a catchable error (the native
             * codegen has always raised here; the VM used to fabricate 0.0). */
            if (flat < 0 || flat >= t->total) {
                vm_raise_error_msg(vm, "tensor-ref: index out of bounds");
                break;
            }
            vm_push_tensor_read(vm, t_val, t, flat);
        } else if (idx_val.type == VAL_PAIR || idx_val.type == VAL_VECTOR) {
            /* Multi-dim index, given as a list or a vector.  Same bounds
             * contract as the flat path above: vm_tensor_ref() answers 0.0 for
             * a bad rank or an out-of-range index, which fabricates a value.
             * The index vector is read at its own length, so indexing a
             * rank-N tensor works for every N. */
            int nd = 0;
            int64_t* indices = vm_extract_shape_dyn(vm, idx_val, &nd);
            if (!indices) { vm_raise_error_msg(vm, "tensor-ref: index must be an integer, list or vector"); break; }
            if (!vm_tensor_indices_in_range(t, indices, nd)) {
                vm_raise_error_msg(vm, "tensor-ref: index out of bounds");
                break;
            }
            int64_t flat = vm_tensor_flat_offset(t, indices, nd);
            vm_push_tensor_read(vm, t_val, t, flat);
        } else {
            /* Anything else is not an index — fabricating 0.0 hid the mistake. */
            vm_raise_error_msg(vm, "tensor-ref: index must be an integer, list or vector");
        }
        break;
    }
    case 412: { /* tensor-set!(tensor, indices, value) — mutates in place, so the
                 * operand must already be a real tensor: coercing a vector here
                 * would silently mutate a throwaway copy and drop the write. */
        int node = vm->active_tape && vm->sp > 0 ? vm->ad_node_map[vm->sp - 1] : -1;
        Value val = vm_pop(vm), idx_val = vm_pop(vm), t_val = vm_pop(vm);
        if (t_val.type != VAL_TENSOR) {
            fprintf(stderr, "ERROR: tensor-set!: expected a tensor operand\n");
            vm->error = 1; vm_push(vm, NIL_VAL); break;
        }
        VmTensor* t = vm_tensor_operand(vm, t_val, "tensor-set!");
        if (!t) break;   /* raised: push nothing */
        /* Sized from the index itself, so a rank-N index works for every N; a
         * bare scalar still becomes a rank-1 index inside the helper, which is
         * what the fixed `int64_t indices[8]` form did explicitly. */
        int n = 0;
        int64_t* indices = vm_extract_shape_dyn(vm, idx_val, &n);
        if (!indices || n == 0) {
            vm_raise_error_msg(vm, "tensor-set!: index must be an integer, list or vector");
            break;
        }
        /* ADR-0020 slot store boundary: exact tensors require an exact scalar
         * and refuse inexact values without mutating the slot. */
        VmRational* exact_slot = NULL;
        double slot = 0.0;
        if (t->dtype == VM_TENSOR_DTYPE_EXACT) {
            exact_slot = vm_exact_rational_of(vm, val);
            if (!exact_slot) {
                vm_raise_error_msg(vm, "tensor-set!: exact tensor requires an exact real value");
                break;
            }
            slot = vm_rational_to_double(exact_slot);
        } else {
            if (!vm_tensor_slot_value(vm, val, &slot)) {
                vm_raise_error_msg(vm, "tensor-set!: value has no representation in a numeric "
                                       "tensor slot (a tensor-backed vector holds real numbers only)");
                break;
            }
        }
        /* Bounds contract (#356): an out-of-range write is a catchable error on
         * every substrate.  vm_tensor_set() returns silently instead, so an
         * out-of-range tensor-set! was a NO-OP the program could not detect. */
        if (n == 1 && t->n_dims != 1) {
            /* Single index against a rank>1 tensor is flat addressing, matching
             * tensor-ref's flat path. */
            if (indices[0] < 0 || indices[0] >= t->total) {
                vm_raise_error_msg(vm, "tensor-set!: index out of bounds");
                break;
            }
            if (!vm_tensor_write_node(vm, t, indices[0], node)) break;
            t->data[indices[0]] = slot;
            if (exact_slot && t->exact_data) t->exact_data[indices[0]] = exact_slot;
            vm_push(vm, NIL_VAL);
            break;
        }
        if (!vm_tensor_indices_in_range(t, indices, n)) {
            vm_raise_error_msg(vm, "tensor-set!: index out of bounds");
            break;
        }
        int64_t flat_off = vm_tensor_flat_offset(t, indices, n);
        if (!vm_tensor_write_node(vm, t, flat_off, node)) break;
        vm_tensor_set(t, indices, n, slot);
        if (exact_slot && t->exact_data) t->exact_data[flat_off] = exact_slot;
        vm_push(vm, NIL_VAL);
        break;
    }
    case 413: { /* tensor-shape → list */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-shape");
        if (!t) break;   /* raised: push nothing */
        Value result = NIL_VAL;
        for (int i = t->n_dims - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = INT_VAL(t->shape[i]);
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 414: { /* tensor-data → flat list (for small tensors) */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-data");
        if (!t) break;   /* raised: push nothing */
        /* A VECTOR of the elements, matching native — this used to build a
         * LIST, so (tensor-data t) printed (1 2 3 4) against native's
         * #(1 2 3 4) and any vector-ref of the result failed on the VM only.
         * Also drops the silent 1024-element truncation: a large tensor
         * returned a short vector with no diagnostic. */
        int64_t count = t->total < 0 ? 0 : t->total;
        int32_t vp = heap_alloc(&vm->heap);
        if (vp < 0) { vm->error = 1; break; }
        VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!vec) { vm->error = 1; break; }
        vec->len = (int)count; vec->cap = (int)count;
        vec->items = (Value*)vm_alloc(&vm->heap.regions,
                                      (size_t)(count > 0 ? count : 1) * sizeof(Value));
        if (!vec->items) { vm->error = 1; break; }
        for (int64_t i = 0; i < count; i++)
            vec->items[i] = t->dual_data ? vm_make_taylor_val(vm, &t->dual_data[i])
                                         : FLOAT_VAL(t->data[i]);
        vm->heap.objects[vp]->type = HEAP_VECTOR;
        vm->heap.objects[vp]->opaque.ptr = vec;
        vm_push(vm, (Value){.type = VAL_VECTOR, .as.ptr = vp});
        break;
    }
    case 415: { /* reshape(tensor, new_shape) */
        Value shape_val = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "reshape");
        if (!t) break;   /* raised: push nothing */
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        VmTensor* out = shape ? vm_tensor_reshape(&vm->heap.regions, t, shape, n) : NULL;
        if (!out) {
            vm_raise_error_msg(vm, "reshape: invalid shape or element-count mismatch");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 416: { /* transpose */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand(vm, t_val, "transpose");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_gpu_try_transpose(&vm->heap.regions, t);
        if (!out) out = vm_tensor_transpose(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 417: { /* zeros(shape) */
        Value shape_val = vm_pop(vm);
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        if (!shape || n == 0) {
            vm_raise_error_msg(vm, "zeros: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, n);
        if (!t) {
            vm_raise_error_msg(vm, "zeros: invalid or overflowing shape");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 418: { /* ones(shape) */
        Value shape_val = vm_pop(vm);
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        if (!shape || n == 0) {
            vm_raise_error_msg(vm, "ones: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_ones(&vm->heap.regions, shape, n);
        if (!t) {
            vm_raise_error_msg(vm, "ones: invalid or overflowing shape");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 419: { /* arange(start, stop, step) */
        Value step = vm_pop(vm), stop = vm_pop(vm), start = vm_pop(vm);
        VmTensor* t = vm_tensor_arange(&vm->heap.regions, as_number(start), as_number(stop), as_number(step));
        if (!t) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 420: { /* flatten */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand(vm, t_val, "flatten");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_flatten(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 421: { /* tensor-dtype(tensor) -> symbol name */
        Value t_val = vm_pop(vm);
        if (!is_heap_type(vm, t_val, HEAP_TENSOR)) { vm_push(vm, NIL_VAL); break; }
        VmTensor* t = (VmTensor*)vm->heap.objects[t_val.as.ptr]->opaque.ptr;
        if (!t) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, vm_string_value(vm, vm_tensor_dtype_name(t->dtype), -1));
        break;
    }
    case 422: { /* tensor-cast(tensor-or-nested-collection, dtype) */
        Value dtype_val = vm_pop(vm), t_val = vm_pop(vm);
        VmString* dtype_name = vm_value_as_string(vm, dtype_val);
        if (!dtype_name) { vm_raise_error_msg(vm, "tensor-cast: invalid dtype"); break; }
        int target_dtype = vm_tensor_dtype_from_name(dtype_name->data);
        if (target_dtype == VM_TENSOR_DTYPE_EXACT && !is_heap_type(vm, t_val, HEAP_TENSOR)) {
            int64_t shape[VM_TENSOR_MAX_DIMS];
            int n_dims = 0;
            Value cur = t_val;
            while (cur.type == VAL_PAIR || cur.type == VAL_VECTOR) {
                if (n_dims >= VM_TENSOR_MAX_DIMS) {
                    vm_raise_error_msg(vm, "tensor-cast: rank exceeds limit");
                    goto done_422;
                }
                int64_t len = 0;
                Value first = NIL_VAL;
                if (cur.type == VAL_PAIR) {
                    Value p = cur;
                    first = vm->heap.objects[p.as.ptr]->cons.car;
                    while (p.type == VAL_PAIR && is_valid_heap_ptr(vm, p.as.ptr)) {
                        len++;
                        p = vm->heap.objects[p.as.ptr]->cons.cdr;
                    }
                } else {
                    VmVector* vec = (VmVector*)vm->heap.objects[cur.as.ptr]->opaque.ptr;
                    len = vec ? vec->len : 0;
                    if (len > 0) first = vec->items[0];
                }
                shape[n_dims++] = len;
                if (len == 0) break;
                cur = first;
            }
            if (n_dims == 0) {
                vm_raise_error_msg(vm, "tensor-cast: expected tensor, list, or vector");
                break;
            }
            VmTensor* out = vm_tensor_new_exact(&vm->heap.regions, shape, n_dims);
            if (!out) { vm_raise_error_msg(vm, "tensor-cast: allocation failed"); break; }
            Value stack_vals[VM_TENSOR_MAX_DIMS + 1];
            int64_t stack_idx[VM_TENSOR_MAX_DIMS + 1];
            int sp_nest = 0;
            stack_vals[0] = t_val;
            stack_idx[0] = 0;
            int64_t flat = 0;
            int ok_exact = 1;
            while (sp_nest >= 0 && ok_exact) {
                Value node = stack_vals[sp_nest];
                int64_t pos = stack_idx[sp_nest];
                if (sp_nest < n_dims) {
                    if (pos >= shape[sp_nest]) { sp_nest--; continue; }
                    Value elem = NIL_VAL;
                    if (node.type == VAL_PAIR) {
                        Value p = node;
                        for (int64_t k = 0; k < pos && p.type == VAL_PAIR; k++)
                            p = vm->heap.objects[p.as.ptr]->cons.cdr;
                        if (p.type != VAL_PAIR) { ok_exact = 0; break; }
                        elem = vm->heap.objects[p.as.ptr]->cons.car;
                    } else if (node.type == VAL_VECTOR) {
                        VmVector* vec = (VmVector*)vm->heap.objects[node.as.ptr]->opaque.ptr;
                        if (!vec || pos >= vec->len) { ok_exact = 0; break; }
                        elem = vec->items[pos];
                    } else { ok_exact = 0; break; }
                    stack_idx[sp_nest] = pos + 1;
                    if (sp_nest + 1 == n_dims) {
                        VmRational* r = vm_exact_rational_of(vm, elem);
                        if (!r && elem.type == VAL_FLOAT && isfinite(elem.as.f))
                            r = vm_rational_from_double_exact(&vm->heap.regions, elem.as.f);
                        if (!r || flat >= out->total) { ok_exact = 0; break; }
                        out->exact_data[flat] = r;
                        out->data[flat] = vm_rational_to_double(r);
                        flat++;
                    } else {
                        sp_nest++;
                        stack_vals[sp_nest] = elem;
                        stack_idx[sp_nest] = 0;
                    }
                } else {
                    sp_nest--;
                }
            }
            if (!ok_exact || flat != out->total) {
                vm_raise_error_msg(vm, "tensor-cast: cannot convert element to exact rational");
                break;
            }
            VM_PUSH_TENSOR(vm, out);
            done_422:
            break;
        }
        VmTensor* t = is_heap_type(vm, t_val, HEAP_TENSOR)
            ? (VmTensor*)vm->heap.objects[t_val.as.ptr]->opaque.ptr
            : vm_tensor_operand_carrier(vm, t_val, "tensor-cast");
        if (!t) break;
        VmTensor* out = vm_tensor_cast_dtype(&vm->heap.regions, t, target_dtype);
        if (!out) {
            vm_raise_error_msg(vm, "tensor-cast: conversion failed (non-finite element or allocation)");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 423: { /* make-tensor(shape, fill, dtype) */
        Value dtype_val = vm_pop(vm), fill = vm_pop(vm), shape_val = vm_pop(vm);
        int n_dims = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n_dims);
        VmString* dtype_name = vm_value_as_string(vm, dtype_val);
        if (!shape || n_dims == 0 || !dtype_name) { vm_raise_error_msg(vm, "make-tensor: invalid shape or dtype"); break; }
        int target_dtype = vm_tensor_dtype_from_name(dtype_name->data);
        if (target_dtype == VM_TENSOR_DTYPE_EXACT) {
            VmRational* exact_fill = vm_exact_rational_of(vm, fill);
            if (!exact_fill) {
                vm_raise_error_msg(vm, "make-tensor: exact dtype requires an exact fill value");
                break;
            }
            VmTensor* t = vm_tensor_new_exact(&vm->heap.regions, shape, n_dims);
            if (!t) { vm_raise_error_msg(vm, "make-tensor: invalid shape or allocation limit"); break; }
            double dfill = vm_rational_to_double(exact_fill);
            for (int64_t i = 0; i < t->total; i++) {
                t->exact_data[i] = exact_fill;
                t->data[i] = dfill;
            }
            VM_PUSH_TENSOR(vm, t);
            break;
        }
        VmTensor* t = vm_tensor_fill(&vm->heap.regions, shape, n_dims, as_number(fill));
        if (!t) { vm_raise_error_msg(vm, "make-tensor: invalid shape or allocation limit"); break; }
        t->dtype = target_dtype;
        for (int64_t i = 0; i < t->total; i++) {
            t->data[i] = vm_tensor_quantize_value(t->data[i], t->dtype);
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Tensor Operations (440-469)
     * ══════════════════════════════════════════════════════════════════════ */
    case 440: { /* matmul — GPU dispatch if tensor is large enough */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "matmul");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "matmul");
        if (!b) break;   /* raised: push nothing */
        vm_push_matmul(vm, a, b);
        break;
    }
    case 441: case 442: case 443: case 444: case 445: case 446: case 447: { /* tensor binary: +,-,*,/,pow,max,min */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "tensor-binary-op");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "tensor-binary-op");
        if (!b) break;   /* raised: push nothing */
        const int bin_tangent = vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b);
        int64_t broadcast_shape[16];
        int64_t broadcast_rank = 0;
        int64_t broadcast_total = 0;
        if (!eshkol_tensor_broadcast_shape(a->shape, a->n_dims, b->shape, b->n_dims,
                                           broadcast_shape, &broadcast_rank,
                                           &broadcast_total)) {
            vm_raise_error_msg(vm, "tensor-binary-op: incompatible or overflowing shapes");
            break;
        }
        (void)broadcast_rank;
        (void)broadcast_total;
        /* GPU dispatch for add/sub/mul/div (ops 0-3) */
        VmTensor* out = NULL;
        static const int gpu_binary_ops[] = {0,1,2,3,-1,-1,-1}; /* add,sub,mul,div,pow,max,min */
        int gpu_op = gpu_binary_ops[fid - 441];
        if (gpu_op >= 0) out = vm_gpu_try_binary(&vm->heap.regions, a, b, gpu_op);
        if (!out) switch (fid) {
            case 441: out = vm_tensor_add(&vm->heap.regions, a, b); break;
            case 442: out = vm_tensor_sub(&vm->heap.regions, a, b); break;
            case 443: out = vm_tensor_mul(&vm->heap.regions, a, b); break;
            case 444: out = vm_tensor_div(&vm->heap.regions, a, b); break;
            case 445: out = vm_tensor_pow(&vm->heap.regions, a, b); break;
            case 446: out = vm_tensor_maximum(&vm->heap.regions, a, b); break;
            case 447: out = vm_tensor_minimum(&vm->heap.regions, a, b); break;
        }
        if (!out) { vm_raise_error_msg(vm, "tensor operation: invalid shape or allocation limit"); break; }
        out->dtype = vm_tensor_promote_dtype(a, b);
        if (bin_tangent && (vm_tensor_has_series(a) || vm_tensor_has_series(b))) {
            /* ADR-0057: full nested/higher-order elementwise binary ops over VmDual carriers. */
            VmRegionStack* rs = &vm->heap.regions;
            if (!vm_tensor_init_dual_carrier(vm, out)) {
                vm_raise_error_msg(vm, "tensor-binary-op: could not allocate nested derivative carrier");
                break;
            }
            int ok_series = 1;
            for (int64_t idx = 0; idx < out->total; idx++) {
                int64_t ia = vm_tensor_broadcast_index(a, out->shape, out->n_dims, idx);
                int64_t ib = vm_tensor_broadcast_index(b, out->shape, out->n_dims, idx);
                VmDual da = vm_tensor_dual_elem(a, ia);
                VmDual db = vm_tensor_dual_elem(b, ib);
                VmDual* res = NULL;
                switch (fid) {
                    case 441: res = vm_dual_add(rs, &da, &db); break;
                    case 442: res = vm_dual_sub(rs, &da, &db); break;
                    case 443: res = vm_dual_mul(rs, &da, &db); break;
                    case 444: res = vm_dual_div(rs, &da, &db); break;
                    case 445: res = vm_dual_pow_active(rs, &da, &db); break;
                    case 446: res = (da.primal >= db.primal) ? &da : &db; break;
                    case 447: res = (da.primal <= db.primal) ? &da : &db; break;
                }
                if (!res) { ok_series = 0; break; }
                vm_tensor_store_dual(out, idx, res);
            }
            if (!ok_series) {
                vm_raise_error_msg(vm, "tensor-binary-op: could not propagate nested derivative");
                break;
            }
        } else if (bin_tangent && fid <= 444) {
            /* d(a+b) = da+db, d(a-b) = da-db, d(ab) = da b + a db,
             * d(a/b) = (da b - a db) / b^2, on the same broadcasting kernels. */
            VmRegionStack* rs = &vm->heap.regions;
            VmTensor* ta = vm_tensor_tangent_of(vm, a, "tensor-binary-op");
            VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "tensor-binary-op") : NULL;
            if (!ta || !tb) break;
            VmTensor* tout = NULL;
            switch (fid) {
                case 441: tout = vm_tensor_add(rs, ta, tb); break;
                case 442: tout = vm_tensor_sub(rs, ta, tb); break;
                case 443: {
                    VmTensor* l = vm_tensor_mul(rs, ta, b);
                    VmTensor* r = vm_tensor_mul(rs, a, tb);
                    tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
                    break;
                }
                case 444: {
                    VmTensor* l = vm_tensor_mul(rs, ta, b);
                    VmTensor* r = vm_tensor_mul(rs, a, tb);
                    VmTensor* num = (l && r) ? vm_tensor_sub(rs, l, r) : NULL;
                    VmTensor* den = vm_tensor_mul(rs, b, b);
                    tout = (num && den) ? vm_tensor_div(rs, num, den) : NULL;
                    break;
                }
            }
            if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
                vm_raise_error_msg(vm, "tensor-binary-op: could not propagate the derivative");
                break;
            }
        } else if (bin_tangent && fid >= 445) {
            out = vm_tensor_binary_special_tangent(vm, a, b, out, fid);
            if (!out) break;
        }
        if (!vm_tensor_binary_reverse(vm, a, b, out, fid)) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 448: { /* batch-matmul */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand(vm, a_val, "batch-matmul");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand(vm, b_val, "batch-matmul");
        if (!b) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_batch_matmul(&vm->heap.regions, a, b);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 449: { /* dot */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "tensor-dot");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "tensor-dot");
        if (!b) break;   /* raised: push nothing */
        if (a->n_dims != 1 || b->n_dims != 1) {
            char message[128];
            int rank = (a->n_dims != 1 && a->n_dims != 2) ? a->n_dims : b->n_dims;
            if (rank != 1 && rank != 2) {
                snprintf(message, sizeof message,
                         "tensor-dot: only supports 1D and 2D tensors (got %dD)", rank);
                vm_raise_error_msg(vm, message);
                break;
            }
            int64_t inner_a = a->shape[a->n_dims - 1];
            if (inner_a != b->shape[0]) {
                snprintf(message, sizeof message,
                         "tensor-dot: matmul inner dimensions mismatch (%lld vs %lld)",
                         (long long)inner_a, (long long)b->shape[0]);
                vm_raise_error_msg(vm, message);
                break;
            }
            vm_push_matmul(vm, a, b);
            break;
        }
        if (a->total != b->total) {
            int scheme_vector = a_val.type == VAL_VECTOR &&
                vm->heap.objects[a_val.as.ptr]->opaque.subtype != VM_SUBTYPE_TENSOR_LITERAL;
            vm_raise_error_msg(vm, scheme_vector
                ? "tensor-dot: Scheme vector lengths must match"
                : "tensor-dot: tensor ranks and extents must match");
            break;
        }
        double dot_value = vm_tensor_dot(a, b);
        if (vm->active_tape) {
            AdTape* tape = (AdTape*)vm->active_tape;
            int begin = tape->n_edges;
            int ok = 1;
            for (int64_t i = 0; i < a->total && ok; ++i) {
                int a_node = vm_tensor_operand_node(vm, a_val, a, i);
                int b_node = vm_tensor_operand_node(vm, b_val, b, i);
                ok = ad_append_weight(tape, a_node, b->data[i]) &&
                     ad_append_weight(tape, b_node, a->data[i]);
            }
            int result = -1;
            if (ok && begin != tape->n_edges) {
                result = ad_tape_push(tape, AD_WEIGHTED_PARENTS, dot_value,
                                      begin, tape->n_edges, 0.0);
                ok = result >= 0;
            }
            if (!ok) {
                tape->n_edges = begin;
                vm_raise_error_msg(vm, "tensor-dot: could not record reduction on derivative tape");
                break;
            }
            if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = result;
        }
        if (vm_tensor_has_series(a) || vm_tensor_has_series(b)) {
            /* ADR-0057: full nested/higher-order tensor-dot over VmDual carriers. */
            VmRegionStack* rs = &vm->heap.regions;
            VmDual* acc = vm_dual_make(rs, 0.0, 0.0);
            for (int64_t i = 0; i < a->total && acc; i++) {
                VmDual da = vm_tensor_dual_elem(a, i);
                VmDual db = vm_tensor_dual_elem(b, i);
                VmDual* prod = vm_dual_mul(rs, &da, &db);
                acc = prod ? vm_dual_add(rs, acc, prod) : NULL;
            }
            if (!acc) { vm_raise_error_msg(vm, "tensor-dot: nested derivative allocation failed"); break; }
            vm_push(vm, vm_make_taylor_val(vm, acc));
        } else if (vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b)) {
            /* d(a . b) = da . b + a . db */
            VmTensor* ta = vm_tensor_tangent_of(vm, a, "tensor-dot");
            VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "tensor-dot") : NULL;
            if (!ta || !tb) break;
            vm_push(vm, vm_real_result(vm, dot_value, vm_tensor_dot(ta, b) + vm_tensor_dot(a, tb)));
        } else {
            vm_push(vm, FLOAT_VAL(dot_value));
        }
        break;
    }
    case 450: case 451: case 452: case 453: case 454: case 455: { /* tensor unary: neg,abs,sqrt,exp,log,sin,cos */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-unary-op");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = NULL;
        switch (fid) {
            case 450: out = vm_tensor_neg(&vm->heap.regions, t); break;
            case 451: out = vm_tensor_abs(&vm->heap.regions, t); break;
            case 452: out = vm_tensor_sqrt_op(&vm->heap.regions, t); break;
            case 453: out = vm_tensor_exp_op(&vm->heap.regions, t); break;
            case 454: out = vm_tensor_log_op(&vm->heap.regions, t); break;
            case 455: out = vm_tensor_sin_op(&vm->heap.regions, t); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-unary-op: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 456: { /* scale(tensor, scalar) */
        int scalar_node = vm->active_tape && vm->sp > 0 ? vm->ad_node_map[vm->sp - 1] : -1;
        Value scalar = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-scale");
        if (!t) break;   /* raised: push nothing */
        VmDual sd_probe = (scalar.type == VAL_DUAL) ? vm_dual_operand(vm, scalar) : (VmDual){0};
        int scalar_is_series = (scalar.type == VAL_DUAL && vm_dual_is_series(&sd_probe));
        if (scalar_is_series || vm_tensor_has_series(t)) {
            VmRegionStack* rs = &vm->heap.regions;
            VmDual sd;
            memset(&sd, 0, sizeof(sd));
            if (scalar.type == VAL_DUAL) {
                sd = sd_probe;
            } else {
                double sv0 = 0.0, dsv0 = 0.0;
                if (!vm_real_with_tangent(vm, scalar, &sv0, &dsv0, "tensor-scale")) break;
                sd.primal = sv0;
                sd.tangent = dsv0;
            }
            VmTensor* out = vm_tensor_new(rs, t->shape, t->n_dims);
            if (!out || !vm_tensor_init_dual_carrier(vm, out)) {
                vm_raise_error_msg(vm, "tensor-scale: could not allocate nested derivative carrier");
                break;
            }
            for (int64_t i = 0; i < t->total; i++) {
                VmDual td = vm_tensor_dual_elem(t, i);
                VmDual* prod = vm_dual_mul(rs, &td, &sd);
                if (!prod) {
                    vm_raise_error_msg(vm, "tensor-scale: could not propagate nested derivative");
                    out = NULL;
                    break;
                }
                vm_tensor_store_dual(out, i, prod);
            }
            if (!out) break;
            VM_PUSH_TENSOR(vm, out);
            break;
        }
        double sv, dsv;
        if (!vm_real_with_tangent(vm, scalar, &sv, &dsv, "tensor-scale")) break;
        VmTensor* out = vm_tensor_scale(&vm->heap.regions, t, sv);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        if (dsv != 0.0 || vm_tensor_has_tangent(t)) {
            /* d(s t) = s dt + ds t */
            VmRegionStack* rs = &vm->heap.regions;
            VmTensor* tt = vm_tensor_tangent_of(vm, t, "tensor-scale");
            if (!tt) break;
            VmTensor* l = vm_tensor_scale(rs, tt, sv);
            VmTensor* r = vm_tensor_scale(rs, t, dsv);
            VmTensor* tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
            if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
                vm_raise_error_msg(vm, "tensor-scale: could not propagate the derivative");
                break;
            }
        }
        if (vm->active_tape) {
            int ok = 1;
            for (int64_t i = 0; ok && i < t->total; ++i)
                ok = vm_ad_tensor_element(vm, out, i, vm_tensor_read_node(vm, t, i), sv,
                                           scalar_node, t->data[i]);
            if (!ok) break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 457: case 458: case 459: case 460: { /* reduce: sum,mean,max,min (tensor, axis list) */
        Value axis_arg = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-reduce");
        if (!t) break;   /* raised: push nothing */
        /* The second operand is the wrappers' optional-argument list (the
         * prelude's tensor-sum/-mean/-max/-min and gpu-reduce): '() means no
         * axis, a FULL reduction to a number, as on native; (axis ...) carries
         * the axis the program wrote, negative ones counted from the last.
         * Because "no axis" is the shape of the list and never a value, every
         * value a program can write -- #f and the unspecified value included
         * -- is an axis operand and is checked as one. A bare value (a direct
         * call of the private name) is taken as the axis itself. */
        int full = axis_arg.type == VAL_NIL;
        Value axis_val = axis_arg;
        if (axis_arg.type == VAL_PAIR && is_valid_heap_ptr(vm, axis_arg.as.ptr)) {
            HeapObject* cell = vm->heap.objects[axis_arg.as.ptr];
            if (cell && cell->type == HEAP_CONS) axis_val = cell->cons.car;
        }
        /* The axis is structural: an exact integer selects it. Any other
         * value is a type error, as on the native engines, never a truncated
         * or ignored axis. */
        if (!full && axis_val.type != VAL_INT) {
            /* The native engines' message: operation, expectation, and the
             * operand's type in the runtime's error vocabulary. */
            char msg[160];
            snprintf(msg, sizeof msg,
                     "Type error in tensor-reduce-axis: expected integer axis, got %s",
                     vm_error_operand_type_word(axis_val));
            vm_raise_error_msg(vm, msg);
            break;
        }
        int64_t axis64 = full ? -1 : axis_val.as.i;
        if (!full && axis64 < 0) axis64 += t->n_dims;
        if (!full && (axis64 < 0 || axis64 >= t->n_dims)) {
            char msg[160];
            snprintf(msg, sizeof msg,
                     "tensor-reduce-axis: axis %lld out of range for rank-%lld tensor",
                     (long long)axis64, (long long)t->n_dims);
            vm_raise_error_msg(vm, msg);
            break;
        }
        int axis = (int)axis64;
        if (!full && t->shape[axis] == 0) {
            vm_raise_error_msg(vm, "tensor-reduce: cannot reduce a zero-length axis");
            break;
        }
        if (vm_tensor_has_tangent(t) && !(fid == 457 || fid == 458)) {
            vm_raise_error_msg(vm, "tensor-reduce: a derivative can pass through tensor-sum or tensor-mean only on the VM; use the native backend");
            break;
        }
        /* Higher-order mapping can produce dual tensor elements even from a
         * plain input (a differentiable closure capture). Both full and axis
         * sum/mean reductions retain their complete VmDual carrier (ADR-0057). */
        if (t->dual_data && (fid == 457 || fid == 458)) {
            if (full) {
                VmDual* acc = vm_dual_make(&vm->heap.regions, 0.0, 0.0);
                for (int64_t i = 0; i < t->total && acc; ++i)
                    acc = vm_dual_add(&vm->heap.regions, acc, &t->dual_data[i]);
                if (fid == 458 && acc) {
                    VmDual count = {0}; count.primal = (double)t->total;
                    acc = vm_dual_div(&vm->heap.regions, acc, &count);
                }
                if (!acc) { vm_raise_error_msg(vm, "tensor-reduce: allocation failed"); break; }
                vm_push(vm, vm_make_taylor_val(vm, acc));
                break;
            }
            /* Axis sum/mean reduction preserving nested VmDual carriers. */
            int64_t out_shape[16];
            int out_ndim = 0;
            for (int d = 0; d < t->n_dims && out_ndim < 16; ++d) {
                if (d != axis) out_shape[out_ndim++] = t->shape[d];
            }
            if (out_ndim == 0) { out_shape[0] = 1; out_ndim = 1; }
            VmTensor* out = vm_tensor_zeros(&vm->heap.regions, out_shape, out_ndim);
            if (!out || !vm_tensor_init_dual_carrier(vm, out)) {
                vm_raise_error_msg(vm, "tensor-reduce: allocation failed");
                break;
            }
            int64_t outer = 1, inner = 1;
            for (int d = 0; d < axis; ++d) outer *= t->shape[d];
            for (int d = axis + 1; d < t->n_dims; ++d) inner *= t->shape[d];
            int64_t axis_len = t->shape[axis];
            int ok = 1;
            for (int64_t o = 0; o < outer && ok; ++o) {
                for (int64_t in = 0; in < inner && ok; ++in) {
                    VmDual* acc = vm_dual_make(&vm->heap.regions, 0.0, 0.0);
                    for (int64_t k = 0; k < axis_len && acc; ++k) {
                        int64_t src_idx = (o * axis_len + k) * inner + in;
                        VmDual elem = vm_tensor_dual_elem(t, src_idx);
                        acc = vm_dual_add(&vm->heap.regions, acc, &elem);
                    }
                    if (fid == 458 && acc) {
                        VmDual count = {0}; count.primal = (double)axis_len;
                        acc = vm_dual_div(&vm->heap.regions, acc, &count);
                    }
                    if (!acc) { ok = 0; break; }
                    vm_tensor_store_dual(out, o * inner + in, acc);
                }
            }
            if (!ok) { vm_raise_error_msg(vm, "tensor-reduce: allocation failed"); break; }
            VM_PUSH_TENSOR(vm, out);
            break;
        }
        static const int gpu_reduce_ops[] = {0, 4, 3, 2}; /* sum=0, mean=4, max=3, min=2 */
        if (full) {
            static const VmReduceOp cpu_reduce_ops[] = {VM_REDUCE_SUM, VM_REDUCE_MEAN,
                                                        VM_REDUCE_MAX, VM_REDUCE_MIN};
            double r = vm_gpu_try_reduce(t, gpu_reduce_ops[fid - 457]);
            if (isnan(r)) r = vm_tensor_reduce_all(t, cpu_reduce_ops[fid - 457]);
            if (vm->active_tape && (fid == 457 || fid == 458)) {
                AdTape* tape = (AdTape*)vm->active_tape;
                int begin = tape->n_edges, result;
                double weight = fid == 458 && t->total ? 1.0 / (double)t->total : 1.0;
                int ok = 1;
                for (int64_t i = 0; ok && i < t->total; ++i)
                    ok = ad_append_weight(tape, vm_tensor_read_node(vm, t, i), weight);
                if (!ok) {
                    tape->n_edges = begin;
                    vm_raise_error_msg(vm, "tensor reduction: derivative tape allocation failed");
                    break;
                }
                if (!vm_ad_finish_weights(vm, begin, r, &result)) break;
                if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = result;
            }
            vm_push(vm, FLOAT_VAL(r));
            break;
        }
        /* SW-243: an explicit axis goes to the GPU only when that axis covers
         * every element (every other extent is 1), so the GPU never changes
         * which reduction is computed. The GPU path used to treat axis -1 as
         * "all axes" while vm_tensor_reduce reads it as the last axis. */
        VmTensor* out = NULL;
        int covers_all = 1;
        for (int d = 0; covers_all && d < t->n_dims; d++)
            if (d != axis && t->shape[d] != 1) covers_all = 0;
        if (covers_all) {
            double gpu_result = vm_gpu_try_reduce(t, gpu_reduce_ops[fid - 457]);
            if (!isnan(gpu_result)) {
                /* Same shape as vm_tensor_reduce: the axis removed, or [1]. */
                int64_t shape[16];
                int rank = 0;
                for (int d = 0; d < t->n_dims && rank < 16; d++)
                    if (d != axis) shape[rank++] = t->shape[d];
                if (rank == 0) shape[rank++] = 1;
                out = (t->n_dims <= 17) ? vm_tensor_zeros(&vm->heap.regions, shape, rank) : NULL;
                if (out) {
                    out->data[0] = gpu_result;
                    out->dtype = t->dtype;
                }
            }
        }
        if (!out) switch (fid) {
            case 457: out = vm_tensor_sum(&vm->heap.regions, t, axis); break;
            case 458: out = vm_tensor_mean(&vm->heap.regions, t, axis); break;
            case 459: out = vm_tensor_max(&vm->heap.regions, t, axis); break;
            case 460: out = vm_tensor_min(&vm->heap.regions, t, axis); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 461: { /* cos tensor */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-cos");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_cos_op(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-cos: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 462: case 463: case 464: case 465: case 466: case 467: case 468: { /* activations: relu,sigmoid,tanh,leaky_relu,elu,gelu,swish */
        Value t_val = vm_pop(vm);
        if (t_val.type == VAL_DUAL && (fid == 462 || fid == 464)) {
            VmDual* input = (VmDual*)vm->heap.objects[t_val.as.ptr]->opaque.ptr;
            VmDual* output = (fid == 462)
                ? vm_dual_relu(&vm->heap.regions, input)
                : vm_dual_sigmoid(&vm->heap.regions, input);
            if (!output) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, output);
            break;
        }
        /* Scalar fallback: tensors now have dedicated VAL_TENSOR type.
         * Plain VAL_INT and VAL_FLOAT are genuine scalars. */
        int is_tensor_or_vector = (t_val.type == VAL_TENSOR || t_val.type == VAL_VECTOR);
        if (!is_tensor_or_vector && (t_val.type == VAL_INT || t_val.type == VAL_FLOAT)) {
            double x = as_number(t_val);
            double r;
            switch (fid) {
                case 462: r = x > 0 ? x : 0; break;            /* relu */
                case 464: r = 1.0 / (1.0 + exp(-x)); break;    /* sigmoid */
                case 465: r = x > 0 ? x : 0.01 * x; break;     /* leaky_relu */
                case 463: case 466: case 467: case 468:
                default:  r = x; break;
            }
            vm_push(vm, (Value){.type = VAL_FLOAT, .as.f = r});
            break;
        }
        if (!is_tensor_or_vector) { vm_push(vm, NIL_VAL); break; }
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-activation");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = NULL;
        /* GPU dispatch for softmax */
        if (fid == 463) out = vm_gpu_try_softmax(&vm->heap.regions, t);
        if (!out) switch (fid) {
            case 462: out = vm_tensor_relu(&vm->heap.regions, t); break;
            case 463: out = vm_tensor_softmax(&vm->heap.regions, t, t->n_dims - 1); break;
            case 464: out = vm_tensor_sigmoid(&vm->heap.regions, t); break;
            case 465: out = vm_tensor_tanh_act(&vm->heap.regions, t); break;
            case 466: out = vm_tensor_leaky_relu(&vm->heap.regions, t); break;
            case 467: out = vm_tensor_elu(&vm->heap.regions, t); break;
            case 468: out = vm_tensor_gelu(&vm->heap.regions, t); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        if (fid == 463)
            out = vm_tensor_softmax_with_tangent(vm, t, out);
        else
            out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-activation: could not propagate the derivative");
        if (!out) break;
        out->dtype = t->dtype;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 469: { /* swish */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "swish");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_swish(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "swish: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 470: { /* gpu-elementwise(fn, a, b) */
        Value b = vm_pop(vm), a = vm_pop(vm), fn = vm_pop(vm);
        int native_id = vm_closure_native_id(vm, fn);
        int target = -1;
        switch (native_id) {
            case 142: case 441: target = 441; break;
            case 143: case 442: target = 442; break;
            case 144: case 443: target = 443; break;
            case 145: case 444: target = 444; break;
        }
        if (target < 0) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, a);
        vm_push(vm, b);
        vm_dispatch_native(vm, target);
        break;
    }
    case 471: { /* gpu-reduce(fn, tensor) */
        Value t = vm_pop(vm), fn = vm_pop(vm);
        int native_id = vm_closure_native_id(vm, fn);
        int target = -1;
        switch (native_id) {
            case 457: target = 457; break;
            case 458: target = 458; break;
            case 459: target = 459; break;
            case 460: target = 460; break;
        }
        if (target < 0) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, t);
        vm_push(vm, BOOL_VAL(0));   /* no axis: a full reduction (SW-202) */
        vm_dispatch_native(vm, target);
        break;
    }

    case 475: { /* layer-norm(tensor, gamma, beta, epsilon) */
        Value eps_val = vm_pop(vm), beta_val = vm_pop(vm), gamma_val = vm_pop(vm);
        Value input_val = vm_pop(vm);
        VmTensor* input = vm_tensor_operand_carrier(vm, input_val, "layer-norm");
        if (!input) break;
        /* The kernel carries the input's tangent; a derivative in the scalar
         * parameters has no rule here and is refused, not read as its primal. */
        if (gamma_val.type == VAL_DUAL || beta_val.type == VAL_DUAL || eps_val.type == VAL_DUAL ||
            gamma_val.type == VAL_HYPER_DUAL || beta_val.type == VAL_HYPER_DUAL || eps_val.type == VAL_HYPER_DUAL) {
            vm_raise_error_msg(vm, "layer-norm: a derivative with respect to gamma, beta or epsilon cannot pass through layer-norm on the VM; use the native backend");
            break;
        }
        VmTensor* out = vm_tensor_layer_norm_scalar(&vm->heap.regions, input,
            as_number_vm(vm, gamma_val), as_number_vm(vm, beta_val),
            as_number_vm(vm, eps_val));
        if (!out) { vm_raise_error_msg(vm, "layer-norm: failed to allocate result"); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 477: { /* scaled-dot-attention(Q, K, V) */
        Value v_val = vm_pop(vm), k_val = vm_pop(vm), q_val = vm_pop(vm);
        VmTensor* q = vm_tensor_operand_carrier(vm, q_val, "scaled-dot-attention");
        if (!q) break;
        VmTensor* k = vm_tensor_operand_carrier(vm, k_val, "scaled-dot-attention");
        if (!k) break;
        VmTensor* v = vm_tensor_operand_carrier(vm, v_val, "scaled-dot-attention");
        if (!v) break;
        VmTensor* out = vm_tensor_scaled_dot_attention(&vm->heap.regions,
                                                       q, k, v, NULL);
        if (!out) {
            vm_raise_error_msg(vm,
                "scaled-dot-attention: expected matching rank-2 Q/K/V tensors");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 472: { /* linear-solve(A, b) -> x, portable pivoted f64 VM solver */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* A = vm_tensor_operand(vm, a_val, "linear-solve");
        if (!A) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand(vm, b_val, "linear-solve");
        if (!b) break;   /* raised: push nothing */
        if (A->n_dims != 2 || !A->shape || A->shape[0] <= 0 ||
            A->shape[0] != A->shape[1]) {
            vm_raise_error_msg(vm,
                "linear-solve: A must be a non-empty square rank-2 tensor");
            break;
        }
        const int64_t n = A->shape[0];
        if (n > INT64_MAX / n || (uint64_t)n > SIZE_MAX / (uint64_t)n / sizeof(double)) {
            vm_raise_error_msg(vm, "linear-solve: matrix size overflow");
            break;
        }
        const int64_t matrix_count = n * n;
        if (A->total != matrix_count || !A->data || b->n_dims <= 0 ||
            !b->shape || !b->data) {
            vm_raise_error_msg(vm,
                "linear-solve: expected a non-empty RHS tensor with N elements");
            break;
        }
        int64_t rhs_count = 1;
        int bad_rhs_shape = 0;
        for (int i = 0; i < b->n_dims; ++i) {
            if (b->shape[i] < 0 ||
                (b->shape[i] != 0 && rhs_count > INT64_MAX / b->shape[i])) {
                bad_rhs_shape = 1;
                break;
            }
            rhs_count *= b->shape[i];
        }
        if (bad_rhs_shape || rhs_count != n || b->total != n) {
            vm_raise_error_msg(vm,
                "linear-solve: dimension mismatch (b must contain N elements)");
            break;
        }
        if ((uint64_t)n > SIZE_MAX / sizeof(double)) {
            vm_raise_error_msg(vm, "linear-solve: solution size overflow");
            break;
        }
        double* x = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
        if (!x) {
            vm_raise_error_msg(vm, "linear-solve: allocation failed");
            break;
        }
        const int status = eshkol_linear_solve_portable(A->data, b->data, x, n);
        if (status != ESHKOL_LINEAR_SOLVE_PORTABLE_OK) {
            const char* msg =
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_SINGULAR
                    ? "linear-solve: matrix is singular" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_NONFINITE
                    ? "linear-solve: inputs or computed solution must be finite" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_OUT_OF_MEMORY
                    ? "linear-solve: workspace allocation failed" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_SIZE_OVERFLOW
                    ? "linear-solve: matrix size overflow" :
                      "linear-solve: invalid solver arguments";
            vm_raise_error_msg(vm, msg);
            break;
        }
        int64_t shape[1] = { n };
        VmTensor* out = vm_tensor_from_data(&vm->heap.regions, x, shape, 1);
        if (!out) {
            vm_raise_error_msg(vm, "linear-solve: result allocation failed");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 479: { /* tensor-inverse(A): checked pivoted elimination, f64 matrix */
        Value av = vm_pop(vm);
        VmTensor* a = vm_tensor_operand(vm, av, "tensor-inverse");
        if (!a) break;
        if (a->n_dims != 2 || a->shape[0] != a->shape[1] || a->shape[0] <= 0) {
            vm_raise_error_msg(vm, "tensor-inverse: expected a non-empty square matrix");
            break;
        }
        int64_t n = a->shape[0];
        if ((uint64_t)n > SIZE_MAX / (uint64_t)n / sizeof(double)) {
            vm_raise_error_msg(vm, "tensor-inverse: matrix size overflow");
            break;
        }
        size_t count = (size_t)n * (size_t)n;
        double* work = (double*)vm_alloc(&vm->heap.regions, count * sizeof(double));
        if (!work) {
            vm_raise_error_msg(vm, "tensor-inverse: allocation failed");
            break;
        }
        int64_t shape[2] = { n, n };
        VmTensor* out = vm_tensor_new(&vm->heap.regions, shape, 2);
        if (!out) {
            vm_raise_error_msg(vm, "tensor-inverse: allocation failed");
            break;
        }
        int status = eshkol_tensor_inverse_checked(a->data, work, out->data, n);
        if (status != ESHKOL_TENSOR_INVERSE_OK) {
            const char* message = status == ESHKOL_TENSOR_INVERSE_SINGULAR
                ? "tensor-inverse: matrix is singular"
                : status == ESHKOL_TENSOR_INVERSE_NONFINITE
                    ? "tensor-inverse: matrix or result is non-finite"
                    : status == ESHKOL_TENSOR_INVERSE_SIZE
                        ? "tensor-inverse: matrix size overflow"
                        : "tensor-inverse: invalid matrix";
            vm_raise_error_msg(vm, message);
            goto tensor_inverse_done;
        }
        VM_PUSH_TENSOR(vm, out);
tensor_inverse_done:
        break;
    }

    case 480: { /* cross-entropy-loss(logits, targets) */
        Value targets_val = vm_pop(vm), logits_val = vm_pop(vm);
        VmTensor* logits = vm_tensor_operand(vm, logits_val, "cross-entropy-loss");
        if (!logits) break;
        VmTensor* targets = vm_tensor_operand(vm, targets_val, "cross-entropy-loss");
        if (!targets) break;
        double loss = 0.0;
        int status = eshkol_cross_entropy_forward(
            logits->data, (const uint64_t*)logits->shape, (uint64_t)logits->n_dims,
            targets->data, (const uint64_t*)targets->shape, (uint64_t)targets->n_dims,
            0, &loss);
        if (status != ESHKOL_CROSS_ENTROPY_OK) {
            vm_raise_error_msg(vm, eshkol_cross_entropy_status_message(status));
            break;
        }
        vm_push(vm, FLOAT_VAL(loss));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Model I/O (800-803)
     * ══════════════════════════════════════════════════════════════════════ */
    case 800: { /* model-save(path, entries) */
        Value entries = vm_pop(vm), path = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_model_save_model_file(vm, path, entries)));
        break;
    }
    case 801: { /* model-load(path) */
        vm_model_model_load(vm);
        break;
    }
    case 802: { /* tensor-save(path, tensor) */
        Value tensor = vm_pop(vm), path = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_model_save_tensor_file(vm, path, tensor)));
        break;
    }
    case 803: { /* tensor-load(path) */
        vm_model_tensor_load(vm);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Logic Operations (500-512)
     * ══════════════════════════════════════════════════════════════════════ */
    case 500: { /* make-logic-var(name) → the `?name` logic variable */
        Value name_val = vm_pop(vm);
        const char* text = NULL;
        int len = 0, kind = 0;
        if (vm_logic_text_of(vm, name_val, &text, &len, &kind) && len > 0) {
            char buf[64];
            int off = (text[0] == '?') ? 0 : 1;
            int n = len < (int)sizeof(buf) - 1 - off ? len : (int)sizeof(buf) - 1 - off;
            if (off) buf[0] = '?';
            memcpy(buf + off, text, (size_t)n);
            buf[off + n] = '\0';
            vm_make_logic_var(buf); /* register the name up front */
            vm_push(vm, vm_logic_value_from_text(vm, buf, VM_TERM_KIND_SYMBOL));
        } else {
            vm_push(vm, NIL_VAL);
        }
        break;
    }
    case 501: { /* logic-var? — THE shared predicate (see vm_value_is_logic_var) */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_value_is_logic_var(vm, v)));
        break;
    }
    case 502: { /* unify(a, b, subst) → extended substitution, or () on failure */
        Value s_val = vm_pop(vm), b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmSubstitution* subst = NULL;
        if (is_heap_type(vm, s_val, HEAP_SUBST))
            subst = (VmSubstitution*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
        if (!subst) subst = vm_make_substitution(&vm->heap.regions, 8);

        VmValue t1 = vm_logic_term_from_value(vm, a_val, 0);
        VmValue t2 = vm_logic_term_from_value(vm, b_val, 0);
        vm_logic_push_subst(vm,
            vm_unify(&vm->heap.regions, &t1, &t2, subst));
        break;
    }
    case 505: { /* make-substitution */
        VmSubstitution* s = vm_make_substitution(&vm->heap.regions, 16);
        if (!s) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_SUBST, VAL_SUBST, s);
        break;
    }
    case 506: { /* substitution? */
        Value v = vm_pop(vm);
        int is_subst = (is_heap_type(vm, v, HEAP_SUBST));
        vm_push(vm, BOOL_VAL(is_subst));
        break;
    }
    case 509: { /* make-kb */
        VmKnowledgeBase* kb = vm_make_kb(&vm->heap.regions);
        if (!kb) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_KB, VAL_KB, kb);
        break;
    }
    case 510: { /* kb? */
        Value v = vm_pop(vm);
        int is_kb = (is_heap_type(vm, v, HEAP_KB));
        vm_push(vm, BOOL_VAL(is_kb));
        break;
    }
    case 503: { /* walk(term, subst) — shallow dereference through the chain */
        Value subst_val = vm_pop(vm), term_val = vm_pop(vm);
        if (!is_heap_type(vm, subst_val, HEAP_SUBST)) { vm_push(vm, term_val); break; }
        VmSubstitution* s = (VmSubstitution*)vm->heap.objects[subst_val.as.ptr]->opaque.ptr;
        VmValue term = vm_logic_term_from_value(vm, term_val, 0);
        VmValue walked = vm_walk(&term, s);
        /* An unbound variable walks to itself; hand back the caller's own
         * value so `(walk ?z s)` is `?z`, not a freshly built copy. */
        if (walked.type == VM_VAL_LOGIC_VAR && term.type == VM_VAL_LOGIC_VAR &&
            walked.data.int_val == term.data.int_val) {
            vm_push(vm, term_val);
        } else {
            vm_push(vm, vm_logic_value_from_term(vm, &walked, 0));
        }
        break;
    }
    case 504: { /* walk-deep(term, subst) — resolve variables inside structure too */
        Value subst_val = vm_pop(vm), term_val = vm_pop(vm);
        if (!is_heap_type(vm, subst_val, HEAP_SUBST)) { vm_push(vm, term_val); break; }
        VmSubstitution* s = (VmSubstitution*)vm->heap.objects[subst_val.as.ptr]->opaque.ptr;
        VmValue term = vm_logic_term_from_value(vm, term_val, 0);
        VmValue walked = vm_walk_deep_full(&vm->heap.regions, &term, s, 0);
        if (walked.type == VM_VAL_LOGIC_VAR && term.type == VM_VAL_LOGIC_VAR &&
            walked.data.int_val == term.data.int_val) {
            vm_push(vm, term_val);
        } else {
            vm_push(vm, vm_logic_value_from_term(vm, &walked, 0));
        }
        break;
    }
    case 507: { /* make-fact(datum) — store a list/value as a fact */
        Value datum = vm_pop(vm);
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        vm->heap.objects[ptr]->type = HEAP_FACT;
        vm->heap.objects[ptr]->cons.car = datum;
        vm->heap.objects[ptr]->cons.cdr = NIL_VAL;
        vm_push(vm, (Value){.type = VAL_PAIR, .as.ptr = ptr});
        break;
    }
    case 508: { /* fact? */
        Value v = vm_pop(vm);
        int is_fact = (is_heap_type(vm, v, HEAP_FACT));
        vm_push(vm, BOOL_VAL(is_fact));
        break;
    }
    case 511: { /* kb-assert!(kb, fact) — store fact in the KB */
        Value fact_val = vm_pop(vm), kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb_obj = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            Value datum;
            if (kb_obj && vm_kb_extract_fact_datum(vm, fact_val, &datum) &&
                datum.type == VAL_PAIR && is_valid_heap_ptr(vm, datum.as.ptr)) {
                /* Build the unification term form ONCE, here, so a KB scan
                 * does not re-intern every ground argument on every query. */
                VmFact* f = vm_logic_fact_from_datum(vm, datum, 0);
                if (f) {
                    /* Keep the original Scheme list alongside the term form:
                     * kb-retract!/kb-count-predicate and `display` work on the
                     * datum, unification works on the terms. */
                    f->has_datum = 1;
                    f->datum_ptr = datum.as.ptr;
                    /* vm_kb_assert() owns the growth (doubling), the same as
                     * native eshkol_kb_assert().  This dispatch used to guard
                     * on `n_facts < capacity` with no growth of its own, so a
                     * knowledge base stopped accepting facts at 16 and dropped
                     * every later assert without a word. */
                    vm_kb_assert(&vm->heap.regions, kb_obj, f);
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 512: { /* kb-query(kb, pattern) -> list of unifying substitutions
                 *
                 * Matches the native engine (eshkol_kb_query): one
                 * substitution per fact that unifies with the pattern, in
                 * KB insertion order.  `?`-prefixed pattern elements bind;
                 * ground elements must unify structurally.  The empty list
                 * means no match. */
        Value pattern = vm_pop(vm), kb_val = vm_pop(vm);
        Value pattern_datum;
        if (!vm_kb_extract_fact_datum(vm, pattern, &pattern_datum))
            pattern_datum = pattern;

        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb_obj =
                (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            VmFact* pat = vm_logic_fact_from_datum(vm, pattern_datum, 0);
            if (kb_obj && pat) {
                /* The scan itself lives in vm_logic.c's vm_kb_query() — the
                 * same engine native eshkol_kb_query() mirrors — so there is
                 * one implementation of predicate/arity filtering and
                 * argument unification, not a second copy here.  All this
                 * dispatch does is lift the resulting term-level cons list
                 * into VM heap values. */
                VmValue solutions = vm_kb_query(&vm->heap.regions, kb_obj, pat, NULL);

                /* vm_kb_query prepends while scanning the KB forward, so its
                 * list runs last-match-first.  Prepending each entry onto the
                 * VM list therefore lands them in KB INSERTION order — no
                 * reversal buffer, and so no cap on how many solutions a
                 * query may return. */
                Value result = NIL_VAL;
                for (VmValue cur = solutions;
                     cur.type == VM_VAL_HEAP_PTR && cur.data.ptr_val; ) {
                    VmConsPair* cell = (VmConsPair*)(uintptr_t)cur.data.ptr_val;
                    VmSubstitution* subst =
                        (VmSubstitution*)(uintptr_t)cell->car.data.ptr_val;
                    cur = cell->cdr;

                    int32_t sp = heap_alloc(&vm->heap);
                    if (sp < 0) break;
                    vm->heap.objects[sp]->type = HEAP_SUBST;
                    vm->heap.objects[sp]->opaque.ptr = subst;
                    Value sv; sv.type = VAL_SUBST; sv.as.ptr = sp;

                    int32_t p = heap_alloc(&vm->heap);
                    if (p < 0) break;
                    vm->heap.objects[p]->type = HEAP_CONS;
                    vm->heap.objects[p]->cons.car = sv;
                    vm->heap.objects[p]->cons.cdr = result;
                    result = PAIR_VAL(p);
                }
                vm_push(vm, result);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Inference Operations (520-526)
     * ══════════════════════════════════════════════════════════════════════ */
    case 520: { /* make-factor-graph(num_vars, var_dims) */
        Value dims_val = vm_pop(vm), nvars_val = vm_pop(vm);
        /* Admission matches eshkol_make_factor_graph_tagged() in
         * lib/core/inference.cpp: a positive integer variable count, one
         * positive integer state count per variable (a bare number gives
         * every variable that many states), each condition catchable. */
        double count = as_number_vm(vm, nvars_val);
        if (!isfinite(count) || count != floor(count) || count < 1 || count > INT_MAX) {
            vm_raise_error_msg(vm, "make-factor-graph: variable count must be a positive integer");
            break;
        }
        int nv = (int)count;
        /* var-dims is read by the one factor-graph sequence reader, so the
         * documented `#(2 2 2)` literal (a VECTOR in the VM, a TENSOR
         * natively), a `(2 2 2)` list and a bare scalar all mean the same
         * thing. */
        int dseq_n = 0;
        const double* dseq = vm_fg_seq_doubles(vm, dims_val, &dseq_n);
        int broadcast = dseq_n == 1 && vm_tensor_collection_len(vm, dims_val) < 0;
        if (!dseq || (dseq_n < nv && !broadcast)) {
            vm_raise_error_msg(vm, "make-factor-graph: supply one dimension per variable");
            break;
        }
        int* var_dims = (int*)vm_alloc(&vm->heap.regions, (size_t)nv * sizeof(int));
        if (!var_dims) {
            vm_raise_error_msg(vm, "make-factor-graph: allocation failed");
            break;
        }
        int valid_dims = 1;
        for (int i = 0; i < nv; ++i) {
            double extent = dseq[broadcast ? 0 : i];
            if (!isfinite(extent) || extent != floor(extent) || extent < 1 || extent > INT_MAX) {
                valid_dims = 0;
                break;
            }
            var_dims[i] = (int)extent;
        }
        if (!valid_dims) {
            vm_raise_error_msg(vm, "make-factor-graph: state counts must be positive integers");
            break;
        }
        VmFactorGraph* fg = vm_make_factor_graph(&vm->heap.regions, nv, var_dims);
        if (!fg) {
            vm_raise_error_msg(vm, "make-factor-graph: allocation failed");
            break;
        }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_FACTOR_GRAPH, VAL_FACTOR_GRAPH, fg);
        break;
    }
    case 521: { /* factor-graph? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(is_heap_type(vm, v, HEAP_FACTOR_GRAPH)));
        break;
    }
    case 522: { /* fg-add-factor!(fg, var_indices, cpt) */
        Value cpt = vm_pop(vm), vars = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Var indices and CPT both go through the one factor-graph
                 * sequence reader, so the documented `#(0 1)` / `#(0.9 0.1)`
                 * literals (VECTORs in the VM), `(vector ...)` values, lists
                 * and tensors are all read identically.  The tensor-or-list
                 * reader this replaces silently dropped every factor added
                 * with the documented literal form (n_vars stayed 0), which
                 * left beliefs uniform and free-energy at -0.0. */
                int var_idx[VM_FACTOR_MAX_ARITY], n_vars = 0;
                int vseq_n = 0;
                const double* vseq = vm_fg_seq_doubles(vm, vars, &vseq_n);
                if (vseq_n > VM_FACTOR_MAX_ARITY) {
                    vm_raise_error_msg(vm, "fg-add-factor!: supports at most 32 variables per factor");
                    break;
                }
                for (int i = 0; i < vseq_n; ++i) {
                    double index = vseq[i];
                    if (!isfinite(index) || index != floor(index) || index < 0 || index >= fg->num_vars)
                        break;
                    var_idx[n_vars++] = (int)index;
                }
                if (n_vars != vseq_n) {
                    vm_raise_error_msg(vm, "fg-add-factor!: invalid variable index");
                    break;
                }

                int cpt_n = 0;
                const double* cpt_data = vm_fg_seq_doubles(vm, cpt, &cpt_n);

                if (n_vars > 0 && cpt_data) {
                    /* Build dims array from factor graph's var_dims */
                    int dims[VM_FACTOR_MAX_ARITY];
                    int need = 1;
                    for (int i = 0; i < n_vars; i++) {
                        int vi = var_idx[i];
                        if (need > INT_MAX / fg->var_dims[vi]) {
                            need = 0;
                            break;
                        }
                        dims[i] = fg->var_dims[vi];
                        need *= dims[i];
                    }
                    /* vm_make_factor() copies exactly `need` doubles out of
                     * the CPT, so a table shorter than the factor's
                     * configuration space would read past the operand.  The
                     * native runtime requires the length to match EXACTLY and
                     * reports the mismatch without aborting the program
                     * (lib/core/inference.cpp, eshkol_fg_add_factor_tagged);
                     * mirror both halves of that contract. */
                    if (need == 0) {
                        vm_raise_error_msg(vm, "fg-add-factor!: invalid variables or configuration count");
                        break;
                    }
                    if (cpt_n == need) {
                        VmFactor* factor = vm_make_factor(&vm->heap.regions, var_idx, n_vars, cpt_data, dims);
                        if (factor) vm_fg_add_factor(&vm->heap.regions, fg, factor);
                    } else {
                        fprintf(stderr,
                            "ERROR: fg-add-factor!: tensor has %d elements but factor expects %d\n",
                            cpt_n, need);
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 523: { /* fg-infer!(fg, max_iters, tolerance) */
        Value tol = vm_pop(vm), iters = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                vm_fg_infer(&vm->heap.regions, fg, (int)as_number(iters), as_number(tol));
                /* fg-infer! ANSWERS the converged beliefs: a rank-1 tensor of
                 * every variable's per-state probability, var-major, in
                 * probability space (exp of the log-space beliefs) — the same
                 * contract as eshkol_fg_infer_tagged() natively.  The VM used
                 * to answer a bare convergence flag instead, so
                 * `(display (fg-infer! fg 20))` printed #t/#f here and the
                 * belief vector natively.  A tensor stays truthy, so code that
                 * only tested the old flag still takes the same branch. */
                int total_beliefs = 0;
                for (int v = 0; v < fg->num_vars; v++) total_beliefs += fg->var_dims[v];
                if (total_beliefs > 0) {
                    int64_t shape[1] = { total_beliefs };
                    VmTensor* bt = vm_tensor_new(&vm->heap.regions, shape, 1);
                    if (bt) {
                        int idx = 0;
                        for (int v = 0; v < fg->num_vars; v++)
                            for (int s = 0; s < fg->var_dims[v]; s++)
                                bt->data[idx++] = exp(fg->beliefs[v][s]);
                        VM_PUSH_TENSOR(vm, bt);
                        break;
                    }
                }
                vm_push(vm, NIL_VAL);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 524: { /* fg-update-cpt!(fg, factor_idx, new_cpt_tensor) */
        Value cpt = vm_pop(vm), idx = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Same reader as fg-add-factor!: `#(...)`, `(vector ...)`, a
                 * list or a tensor are all a CPT.  vm_fg_update_cpt() rejects
                 * a length that does not match the factor's table. */
                int cpt_n = 0;
                const double* cpt_data = vm_fg_seq_doubles(vm, cpt, &cpt_n);
                if (cpt_data) vm_fg_update_cpt(fg, (int)as_number(idx), cpt_data, cpt_n);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 525: { /* free-energy(fg, observations) */
        Value obs = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Observations are a FLAT `#(v0 s0 v1 s1 ...)` sequence —
                 * `#()` means no evidence — read by the one factor-graph
                 * sequence reader, so the documented literal (a VECTOR in the
                 * VM), a `(vector ...)`, a flat list and a tensor all work.
                 * A list of (var . state) pairs stays supported for
                 * back-compat and is flattened to the same layout.
                 *
                 * vm_free_energy() takes a flat DOUBLE array of 2*num_obs
                 * elements (identical to eshkol_free_energy() natively).  The
                 * previous call built an `int obs_pairs[32][2]` and passed it
                 * as `const double*`: a strict-aliasing violation that also
                 * mis-strided the buffer (8-byte int pairs read as 16-byte
                 * double pairs), so clamping consumed reinterpreted integer
                 * bit patterns — denormals that truncate to 0 — on every
                 * platform.  Building real doubles removes both faults. */
                const double* obs_data = NULL;
                int n_vals = 0;

                int is_pair_list = 0;
                if (obs.type == VAL_PAIR && is_valid_heap_ptr(vm, obs.as.ptr))
                    is_pair_list = (vm->heap.objects[obs.as.ptr]->cons.car.type == VAL_PAIR);

                if (is_pair_list) {
                    int n_pairs = vm_tensor_collection_len(vm, obs);
                    if (n_pairs > 0) {
                        double* flat = (double*)vm_alloc(&vm->heap.regions,
                            (size_t)n_pairs * 2 * sizeof(double));
                        if (flat) {
                            Value cur = obs;
                            while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
                                Value pair = vm->heap.objects[cur.as.ptr]->cons.car;
                                if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr) &&
                                    n_vals + 1 < n_pairs * 2) {
                                    Value car = vm->heap.objects[pair.as.ptr]->cons.car;
                                    Value cdr = vm->heap.objects[pair.as.ptr]->cons.cdr;
                                    /* both `(var . state)` and `(var state)` */
                                    if (cdr.type == VAL_PAIR && is_valid_heap_ptr(vm, cdr.as.ptr))
                                        cdr = vm->heap.objects[cdr.as.ptr]->cons.car;
                                    flat[n_vals++] = as_number_vm(vm, car);
                                    flat[n_vals++] = as_number_vm(vm, cdr);
                                }
                                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
                            }
                            obs_data = flat;
                        }
                    }
                } else {
                    obs_data = vm_fg_seq_doubles(vm, obs, &n_vals);
                }

                /* num_obs counts PAIRS, matching eshkol_free_energy_tagged(). */
                double fe = vm_free_energy(fg, obs_data, n_vals / 2);
                vm_push(vm, FLOAT_VAL(fe));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 528: { /* free-energy-bethe(fg, observations) */
        Value obs = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                const double* obs_data = NULL;
                int n_vals = 0;

                int is_pair_list = 0;
                if (obs.type == VAL_PAIR && is_valid_heap_ptr(vm, obs.as.ptr))
                    is_pair_list = (vm->heap.objects[obs.as.ptr]->cons.car.type == VAL_PAIR);

                if (is_pair_list) {
                    int n_pairs = vm_tensor_collection_len(vm, obs);
                    if (n_pairs > 0) {
                        double* flat = (double*)vm_alloc(&vm->heap.regions,
                            (size_t)n_pairs * 2 * sizeof(double));
                        if (flat) {
                            Value cur = obs;
                            while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
                                Value pair = vm->heap.objects[cur.as.ptr]->cons.car;
                                if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr) &&
                                    n_vals + 1 < n_pairs * 2) {
                                    Value car = vm->heap.objects[pair.as.ptr]->cons.car;
                                    Value cdr = vm->heap.objects[pair.as.ptr]->cons.cdr;
                                    if (cdr.type == VAL_PAIR && is_valid_heap_ptr(vm, cdr.as.ptr))
                                        cdr = vm->heap.objects[cdr.as.ptr]->cons.car;
                                    flat[n_vals++] = as_number_vm(vm, car);
                                    flat[n_vals++] = as_number_vm(vm, cdr);
                                }
                                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
                            }
                            obs_data = flat;
                        }
                    }
                } else {
                    obs_data = vm_fg_seq_doubles(vm, obs, &n_vals);
                }

                double fe = vm_free_energy_bethe(fg, obs_data, n_vals / 2);
                vm_push(vm, FLOAT_VAL(fe));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 526: { /* expected-free-energy(fg, action_var, action_state) */
        Value state = vm_pop(vm), var = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                double efe = vm_expected_free_energy(&vm->heap.regions, fg, (int)as_number(var), (int)as_number(state));
                vm_push(vm, FLOAT_VAL(efe));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }

    case 527: { /* fg-observe!(fg, var_id, observed_state)
                 * Clamps a variable to an observed state for evidence injection.
                 * After observing, re-run fg-infer! to propagate the evidence.
                 * Ref: Standard factor graph evidence clamping (Kschischang et al. 2001). */
        Value state_val = vm_pop(vm), var_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                int var_id = (int)as_number(var_val);
                int obs_state = (int)as_number(state_val);
                if (var_id >= 0 && var_id < fg->num_vars &&
                    obs_state >= 0 && obs_state < fg->var_dims[var_id]) {
                    /* Clamp beliefs: set observed state to probability 1, others to 0 */
                    int dim = fg->var_dims[var_id];
                    for (int s = 0; s < dim; s++) {
                        fg->beliefs[var_id][s] = (s == obs_state) ? 0.0 : -1e30;
                    }
                    /* Mark variable as observed (skip during belief update in fg-infer!).
                     * Allocated via VM arena — lives as long as the factor graph. */
                    if (!fg->observed) {
                        fg->observed = (bool*)vm_alloc(&vm->heap.regions, fg->num_vars * sizeof(bool));
                        if (fg->observed) memset(fg->observed, 0, fg->num_vars * sizeof(bool));
                    }
                    if (fg->observed) {
                        fg->observed[var_id] = true;
                    }
                    vm_push(vm, BOOL_VAL(true));
                    break;
                }
            }
        }
        vm_push(vm, BOOL_VAL(false));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Workspace Operations (540-547)
     * ══════════════════════════════════════════════════════════════════════ */
    case 540: { /* make-workspace(dim, max_modules) */
        Value max_m = vm_pop(vm), dim_val = vm_pop(vm);
        VmWorkspace* ws = vm_ws_new(&vm->heap.regions, (int)as_number(dim_val), (int)as_number(max_m));
        if (!ws) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_WORKSPACE, VAL_WORKSPACE, ws);
        break;
    }
    case 541: { /* workspace? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(is_heap_type(vm, v, HEAP_WORKSPACE)));
        break;
    }
    case 542: { /* ws-register!(ws, name, closure) */
        Value closure = vm_pop(vm), name_val = vm_pop(vm), ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws) {
                const char* name = "module";
                if (name_val.type == VAL_STRING && vm->heap.objects[name_val.as.ptr]->opaque.ptr) {
                    VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
                    name = ns->data;
                }
                /* Allocate stable Value on arena so pointer survives past this scope */
                Value* stable_closure = (Value*)vm_alloc(&vm->heap.regions, sizeof(Value));
                if (stable_closure) {
                    *stable_closure = closure;
                    vm_ws_register(ws, name, stable_closure);
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 543: { /* ws-step!(ws) — invoke module closures via closure bridge */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws && ws->content) {
                /* Build content tensor */
                int64_t shape[1] = {ws->dim};
                VmTensor* ct = vm_tensor_from_data(&vm->heap.regions, ws->content, shape, 1);
                int32_t tptr = heap_alloc(&vm->heap);
                if (tptr < 0 || !ct) { vm_push(vm, NIL_VAL); break; }
                vm->heap.objects[tptr]->type = HEAP_TENSOR;
                vm->heap.objects[tptr]->opaque.ptr = ct;
                Value content_val = (Value){.type = VAL_TENSOR, .as.ptr = tptr};

                /* Call each module's closure, collect salience + proposal */
                int n_mod = ws->n_modules;
                if (n_mod > 256) n_mod = 256;
                double* saliences = (double*)vm_alloc(&vm->heap.regions, n_mod * sizeof(double));
                Value* proposals = (Value*)vm_alloc(&vm->heap.regions, n_mod * sizeof(Value));
                if (!saliences || !proposals) { vm_push(vm, NIL_VAL); break; }
                memset(saliences, 0, n_mod * sizeof(double));
                memset(proposals, 0, n_mod * sizeof(Value));
                for (int i = 0; i < n_mod; i++) {
                    Value* closure_ptr = (Value*)ws->modules[i].process_fn;
                    if (closure_ptr && closure_ptr->type == VAL_CLOSURE) {
                        Value result = vm_call_closure_from_native(vm, *closure_ptr, &content_val, 1);
                        if (result.type == VAL_PAIR) {
                            saliences[i] = as_number(vm->heap.objects[result.as.ptr]->cons.car);
                            proposals[i] = vm->heap.objects[result.as.ptr]->cons.cdr;
                        } else {
                            saliences[i] = as_number(result);
                            proposals[i] = content_val;
                        }
                    } else {
                        saliences[i] = 0;
                        proposals[i] = content_val;
                    }
                }
                /* Softmax competition: highest salience wins */
                int winner = 0;
                for (int i = 1; i < n_mod; i++)
                    if (saliences[i] > saliences[winner]) winner = i;
                ws->step_count++;
                Value winner_proposal = proposals[winner];
                vm_push(vm, winner_proposal);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 544: { /* ws-get-content */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws && ws->content) {
                /* Return content as tensor */
                int64_t shape[1] = {ws->dim};
                VmTensor* t = vm_tensor_from_data(&vm->heap.regions, ws->content, shape, 1);
                if (t) {
                    int32_t ptr = heap_alloc(&vm->heap);
                    if (ptr >= 0) {
                        vm->heap.objects[ptr]->type = HEAP_TENSOR;
                        vm->heap.objects[ptr]->opaque.ptr = t;
                        vm_push(vm, (Value){.type = VAL_TENSOR, .as.ptr = ptr});
                        break;
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 545: { /* ws-set-content!(ws, tensor) */
        Value tensor_val = vm_pop(vm), ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE) &&
            is_heap_type(vm, tensor_val, HEAP_TENSOR)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            if (ws && t && t->data) {
                int copy_dim = (t->total < ws->dim) ? (int)t->total : ws->dim;
                if (copy_dim > 0) memcpy(ws->content, t->data, (size_t)copy_dim * sizeof(double));
                for (int i = copy_dim; i < ws->dim; i++) ws->content[i] = 0.0;
                vm_push(vm, NIL_VAL);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 546: { /* ws-get-dim */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ws ? ws->dim : 0));
        } else {
            vm_push(vm, INT_VAL(0));
        }
        break;
    }
    case 547: { /* ws-get-step-count */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ws ? ws->step_count : 0));
        } else {
            vm_push(vm, INT_VAL(0));
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * String Operations (550-570) — real VmString dispatch
     * ══════════════════════════════════════════════════════════════════════ */
    case 550: vm_exec_str_len(vm); break; /* string-length */
    case 551: vm_exec_str_ref(vm); break; /* string-ref(str, idx) */
    case 552: { /* string-set!(str, idx, char) → new string */
        Value ch = vm_pop(vm), idx = vm_pop(vm), s_val = vm_pop(vm);
        if (!vm_require_container(vm, s_val, VM_CONTAINER_STRING, "string-set!", "a string")) break;
        if (s_val.type == VAL_STRING && vm->heap.objects[s_val.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            VmString* result = vm_string_set(&vm->heap.regions, s, (int)as_number(idx), (int)as_number(ch));
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
            else vm_push(vm, NIL_VAL);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 553: { /* substring(str, start [, end]) */
        Value end = vm_pop(vm), start = vm_pop(vm), s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING && vm->heap.objects[s_val.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            /* `(substring s start)` — the documented two-argument call — runs
             * to the end of the string, which is what the native lowering
             * does for the same call (string_io_codegen.cpp). */
            int end_index = vm_native_absent(end) ? s->char_len : (int)as_number(end);
            VmString* result = vm_string_substring(&vm->heap.regions, s, (int)as_number(start), end_index);
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
            else vm_push(vm, NIL_VAL);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 554: { /* string-append */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        if (a && b) {
            VmString* result = vm_string_append(&vm->heap.regions, a, b);
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 555: { /* string-contains(str, substr) */
        Value sub_val = vm_pop(vm), s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        VmString* sub = (sub_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[sub_val.as.ptr]->opaque.ptr : NULL;
        int index = vm_string_contains(s, sub);
        if (index < 0) vm_push(vm, BOOL_VAL(false));
        else vm_push(vm, INT_VAL(index));
        break;
    }
    case 556: { /* make-string(n, char) */
        Value ch = vm_pop(vm), n = vm_pop(vm);
        double n_d = as_number(n);
        if (!isfinite(n_d) || n_d < 0.0 || n_d > (double)(64 * 1024 * 1024)) {
            vm_raise_error_msg(vm, "make-string: size out of range");
            break;
        }
        VmString* result = vm_string_make(&vm->heap.regions, (int)n_d, (int)as_number(ch));
        if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
        else { vm_raise_error_msg(vm, "make-string: allocation failed or size out of range"); }
        break;
    }
    case 557: { /* string-upcase */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_upcase(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 558: { /* string-downcase */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_downcase(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 559: { /* string-contains (duplicate of 555 for compat) */
        Value sub_val = vm_pop(vm), s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        VmString* sub = (sub_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[sub_val.as.ptr]->opaque.ptr : NULL;
        int index = vm_string_contains(s, sub);
        if (index < 0) vm_push(vm, BOOL_VAL(false));
        else vm_push(vm, INT_VAL(index));
        break;
    }
    case 560: { /* string=? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, BOOL_VAL(vm_string_eq(a, b)));
        break;
    }
    case 561: { /* string<? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, BOOL_VAL(vm_string_lt(a, b)));
        break;
    }
    case 562: { /* string-ci=? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        /* Full Unicode casefold, including expansion (U+00DF -> "ss").
         * Keep the legacy ID on the same path as the extended comparison
         * family so VM equality cannot silently remain ASCII-only. */
        vm_push(vm, BOOL_VAL(vm_cse_string_cmp(a, b, 1) == 0));
        break;
    }
    case 563: case 564: { /* string->number / number->string */
        if (fid == 563) { /* string->number */
            vm_string_to_number_value(vm, vm_pop(vm), 10);
        } else { /* number->string */
            Value n = vm_pop(vm);
            VmString* r = vm_number_value_to_string(vm, n);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
            else vm_push(vm, NIL_VAL);
        }
        break;
    }
    case 565: vm_exec_string_to_list(vm); break; /* string->list */
    case 566: { /* string-copy */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_copy(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 567: { /* list->string — convert list of character codepoints to string */
        Value lst = vm_pop(vm);
        vm_push(vm, vm_list_to_string_value(vm, lst));
        break;
    }
    case 568: { /* string->number (alt ID) */
        vm_string_to_number_value(vm, vm_pop(vm), 10);
        break;
    }
    case 569: { /* number->string (alt ID) */
        Value n = vm_pop(vm);
        VmString* r = vm_number_value_to_string(vm, n);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
        else vm_push(vm, NIL_VAL);
        break;
    }
    case 570: { /* string-hash */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, INT_VAL(s ? (int64_t)vm_string_hash(s) : 0));
        break;
    }
    case 571: { /* string-byte-length */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, INT_VAL(s ? (int64_t)s->byte_len : 0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * I/O Operations (580-602) — port-based I/O
     * ══════════════════════════════════════════════════════════════════════ */
    case 580: { /* open-input-file(path) */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            VmPort* p = vm_port_open_input_file(&vm->heap.regions, s->data);
            if (p) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_PORT;
                    heap_note_object_type(&vm->heap, ptr, HEAP_PORT);
                    vm->heap.objects[ptr]->opaque.ptr = p;
                    vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_raise_error_msg(vm, "open-input-file: cannot open file");
        break;
    }
    case 581: { /* open-output-file(path) */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            VmPort* p = vm_port_open_output_file(&vm->heap.regions, s->data);
            if (p) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_PORT;
                    heap_note_object_type(&vm->heap, ptr, HEAP_PORT);
                    vm->heap.objects[ptr]->opaque.ptr = p;
                    vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 582: { /* close-port(port) */
        Value port_val = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_val);
        if (port) {
            vm_port_close(port);
        }
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 583: { /* read-char(port) */
        Value port_val = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_val);
        if (!port) port = vm_current_input(vm);
        int ch = vm_port_read_char(port);
        vm_push(vm, ch == EOF ? (Value){.type = VAL_EOF} :
                              (Value){.type = VAL_CHAR, .as.i = ch});
        break;
    }
    case 584: { /* write-char(char, port) */
        Value port_value = vm_pop(vm), ch = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port) port = vm_current_output(vm);
        vm_port_write_char(port, (int)as_number(ch));
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 585: { /* read-line([port]) */
        Value port_val = vm_pop(vm);
        /* `(read-line)` reads the current input port, as R7RS specifies and as
         * the native lowering does; only a port argument that is PRESENT and
         * wrong is an error. */
        VmPort* port = vm_native_absent(port_val) ? vm_current_input(vm)
                                                  : vm_value_as_port(vm, port_val);
        if ((!vm_native_absent(port_val) && port_val.type != VAL_PORT) ||
            !port || !port->is_open || port->dir != VM_PORT_INPUT) {
            vm_raise_error_msg(vm, "read-line: expected an open input port");
            break;
        }
        VmString* line = vm_port_read_line(&vm->heap.regions, port);
        if (line) {
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, line);
        } else {
            /* End of input is the EOF object, the same answer native gives
             * and the one `(eof-object? (read-line))` is written against. */
            vm_push(vm, (Value){.type = VAL_EOF});
        }
        break;
    }
    case 586: { /* write-char(char, port) — write to stdout if no port */
        Value ch = vm_pop(vm);
        vm_port_write_char(vm_current_output(vm), (int)as_number(ch));
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 587: { /* write-string(str, port) */
        Value port_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        VmString* str = (str_val.type == VAL_STRING &&
                         str_val.as.ptr >= 0 && str_val.as.ptr < vm->heap.next_free &&
                         vm->heap.objects[str_val.as.ptr]->type == HEAP_STRING)
            ? (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr
            : NULL;
        VmPort* port = vm_value_as_port(vm, port_val);
        if (!port) port = vm_current_output(vm);
        vm_port_write_string(port, str);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 588: { /* _read0 — complete datum reader over current input */
        vm_push(vm, vm_reader_from_port(vm, vm_current_input(vm)));
        break;
    }
    case 619: { /* _read1(port) — complete datum reader over explicit port */
        Value port_value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_INPUT) {
            fprintf(stderr, "ERROR: read requires an open input port\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        vm_push(vm, vm_reader_from_port(vm, port));
        break;
    }
    case 589: { /* write(datum) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 1);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 590: { /* display(datum) — print without quoting (same as write in this VM) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 0);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 591: { /* newline */
        vm_newline_current(vm); vm_push(vm, NIL_VAL); break;
    }
    case 592: { /* eof-object? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(v.type == VAL_EOF));
        break;
    }
    case 593: { /* current-input-port */
        vm_push(vm, NIL_VAL); break;
    }
    case 594: { /* current-output-port */
        vm_push(vm, NIL_VAL); break;
    }
    case 595: { /* current-error-port → just return a sentinel */
        vm_push(vm, INT_VAL(-3)); /* stderr sentinel */
        break;
    }
    case 596: { /* open-input-string */
        Value str = vm_pop(vm);
        VmString* src = (str.type == VAL_STRING && vm->heap.objects[str.as.ptr]->opaque.ptr)
            ? (VmString*)vm->heap.objects[str.as.ptr]->opaque.ptr : NULL;
        VmPort* p = vm_port_open_input_string(&vm->heap.regions, src);
        if (p) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_PORT;
                heap_note_object_type(&vm->heap, ptr, HEAP_PORT);
                vm->heap.objects[ptr]->opaque.ptr = p;
                vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 597: { /* open-output-string */
        VmPort* p = vm_port_open_output_string(&vm->heap.regions);
        if (p) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_PORT;
                heap_note_object_type(&vm->heap, ptr, HEAP_PORT);
                vm->heap.objects[ptr]->opaque.ptr = p;
                vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 598: { /* get-output-string */
        Value port_val = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, port_val);
        if (p) {
            VmString* s = vm_port_get_output_string(&vm->heap.regions, p);
            if (s) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_STRING;
                    vm->heap.objects[ptr]->opaque.ptr = s;
                    vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 599: { /* file-exists? */
        Value path = vm_pop(vm);
        int exists = 0;
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            exists = vm_port_file_exists(s->data);
        }
        vm_push(vm, BOOL_VAL(exists));
        break;
    }
    case 600: { /* delete-file */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            vm_port_delete_file(s->data);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 601: { /* directory-entries(path) → list of filename strings */
        Value path_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        vm_push(vm, NIL_VAL); break;
#else
        if (path_val.type != VAL_STRING) { vm_push(vm, NIL_VAL); break; }
        VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
        if (!ps) { vm_push(vm, NIL_VAL); break; }
        DIR* dir = opendir(ps->data);
        if (!dir) { vm_push(vm, NIL_VAL); break; }
        Value result601 = NIL_VAL;
        struct dirent* ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, ent->d_name);
            if (!s) continue;
            int32_t sp601 = heap_alloc(&vm->heap); if (sp601 < 0) continue;
            vm->heap.objects[sp601]->type = HEAP_STRING;
            vm->heap.objects[sp601]->opaque.ptr = s;
            int32_t cp601 = heap_alloc(&vm->heap); if (cp601 < 0) continue;
            vm->heap.objects[cp601]->type = HEAP_CONS;
            vm->heap.objects[cp601]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp601};
            vm->heap.objects[cp601]->cons.cdr = result601;
            result601 = PAIR_VAL(cp601);
        }
        closedir(dir);
        /* reverse to get alphabetical order */
        Value rev601 = NIL_VAL;
        while (result601.type == VAL_PAIR) {
            Value car601 = vm->heap.objects[result601.as.ptr]->cons.car;
            int32_t rp601 = heap_alloc(&vm->heap); if (rp601 < 0) break;
            vm->heap.objects[rp601]->type = HEAP_CONS;
            vm->heap.objects[rp601]->cons.car = car601;
            vm->heap.objects[rp601]->cons.cdr = rev601;
            rev601 = PAIR_VAL(rp601);
            result601 = vm->heap.objects[result601.as.ptr]->cons.cdr;
        }
        vm_push(vm, rev601);
        break;
#endif
    }
    case 602: { /* command-line → list of argv strings */
        Value result602 = NIL_VAL;
        for (int i = g_vm_argc - 1; i >= 0; i--) {
            const char* arg = (g_vm_argv && g_vm_argv[i]) ? g_vm_argv[i] : "";
            VmString* s = vm_string_from_cstr(&vm->heap.regions, arg);
            if (!s) continue;
            int32_t sp602 = heap_alloc(&vm->heap); if (sp602 < 0) continue;
            vm->heap.objects[sp602]->type = HEAP_STRING;
            vm->heap.objects[sp602]->opaque.ptr = s;
            int32_t cp602 = heap_alloc(&vm->heap); if (cp602 < 0) continue;
            vm->heap.objects[cp602]->type = HEAP_CONS;
            vm->heap.objects[cp602]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp602};
            vm->heap.objects[cp602]->cons.cdr = result602;
            result602 = PAIR_VAL(cp602);
        }
        vm_push(vm, result602);
        break;
    }
    case VM_NATIVE_EMERGENCY_EXIT:
    case 2097: { /* exit and emergency-exit share status conversion */
        Value code_value = vm_pop(vm);
        int status;
        if (code_value.type == VAL_FLOAT) {
            /* Match SystemCodegen::exitProgram: inexact statuses are clamped
             * to the documented libc range before termination. */
            double code = code_value.as.f;
            if (code < 0.0) code = 0.0;
            if (code > 255.0) code = 255.0;
            status = (int)code;
        } else if (code_value.type == VAL_INT) {
            /* Native LLVM truncates exact integers to i32 before libc applies
             * the host exit-status convention. */
            status = (int32_t)code_value.as.i;
        } else if (code_value.type == VAL_BOOL) {
            /* R7RS 6.11, matched by SystemCodegen::boolToExitCodeI32: #t =>
             * successful termination (0), #f => unsuccessful (1). Before this,
             * as_number_vm() answered 0.0 for EITHER boolean (no VAL_BOOL arm),
             * so `(exit #f)` silently exited 0 on the VM while native raised. */
            status = code_value.as.b ? 0 : 1;
        } else {
            /* LE-21: anything else (a pointer, a char, ...) is not a
             * documented exit-code shape. Native's unpackExitCode() raises a
             * catchable error for the same set of types instead of guessing a
             * status (the previous as_number_vm() fallback silently answered
             * 0.0), so mirror that here rather than terminate with an
             * unspecified status. */
            vm_raise_error_msg(vm, "exit: exit code must be an integer, flonum, or boolean");
            break;
        }
        /* `at-exit` is a VM-lifetime facility; explicit exit must drain it just
         * like the normal VM teardown path before libc terminates the process. */
        if (fid == VM_NATIVE_EMERGENCY_EXIT) _Exit(status);
        vm_run_exit_handlers(vm);
        exit(status);
        break; /* unreachable; keeps the dispatcher case structurally complete */
    }
    case 603: { /* term-cursor-pos → (row . col), or (0 . 0) off-TTY */
        int row = 0;
        int col = 0;
        (void)vm_query_terminal_cursor(&row, &col);
        vm_push(vm, vm_int_pair(vm, row, col));
        break;
    }
    case 1930: { /* term-set-scroll-region(top, bottom) → bool */
        Value bottom_val = vm_pop(vm), top_val = vm_pop(vm);
        int top = (int)as_number(top_val);
        int bottom = (int)as_number(bottom_val);
        if (top < 1) top = 1;
        if (bottom >= top) {
            vm_term_printf_tty("\033[%d;%dr", top, bottom);
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1931: { /* term-reset-scroll-region() → bool */
        vm_term_write_tty("\033[r");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1932: { /* term-enable-mouse() → bool */
        vm_term_write_tty("\033[?1000h\033[?1006h");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1933: { /* term-disable-mouse() → bool */
        vm_term_write_tty("\033[?1006l\033[?1000l");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1934: { /* term-read-mouse-event(timeout-ms) → (button x y modifiers type) or #f */
        Value timeout_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_term_stdin_is_tty()) {
            struct pollfd pfd;
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                char buf[64];
                int old_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
                if (old_flags >= 0 && fcntl(STDIN_FILENO, F_SETFL, old_flags | O_NONBLOCK) == 0) {
                    ssize_t n = read(STDIN_FILENO, buf, sizeof(buf) - 1);
                    (void)fcntl(STDIN_FILENO, F_SETFL, old_flags);
                    if (n > 0) {
                        buf[n] = '\0';
                        int b = 0, x = 0, y = 0;
                        char kind = '\0';
                        if (sscanf(buf, "\033[<%d;%d;%d%c", &b, &x, &y, &kind) == 4) {
                            const char* type = (kind == 'm') ? "release" : "press";
                            int button = b & 3;
                            int modifiers = b & (4 | 8 | 16);
                            Value result = NIL_VAL;
                            result = vm_cons_value(vm, vm_string_value(vm, type, -1), result);
                            result = vm_cons_value(vm, INT_VAL(modifiers), result);
                            result = vm_cons_value(vm, INT_VAL(y), result);
                            result = vm_cons_value(vm, INT_VAL(x), result);
                            result = vm_cons_value(vm, INT_VAL(button), result);
                            vm_push(vm, result);
                            break;
                        }
                    }
                }
            }
        }
#else
        (void)timeout_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1935: { /* term-enable-alternate-screen() → bool */
        vm_term_write_tty("\033[?1049h");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1936: { /* term-disable-alternate-screen() → bool */
        vm_term_write_tty("\033[?1049l");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1937: { /* term-clipboard-write(text) → bool */
        Value text_val = vm_pop(vm);
        VmString* text = vm_value_as_string(vm, text_val);
        if (!text || !text->data) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (vm_term_stdout_is_tty() && text->byte_len <= 4096) {
            static const char table[] =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            char encoded[5500];
            int pos = 0;
            for (int i = 0; i < text->byte_len; i += 3) {
                unsigned int a = (unsigned char)text->data[i];
                unsigned int b = (i + 1 < text->byte_len) ? (unsigned char)text->data[i + 1] : 0;
                unsigned int c = (i + 2 < text->byte_len) ? (unsigned char)text->data[i + 2] : 0;
                encoded[pos++] = table[(a >> 2) & 63];
                encoded[pos++] = table[((a & 3) << 4) | ((b >> 4) & 15)];
                encoded[pos++] = (i + 1 < text->byte_len) ? table[((b & 15) << 2) | ((c >> 6) & 3)] : '=';
                encoded[pos++] = (i + 2 < text->byte_len) ? table[c & 63] : '=';
            }
            encoded[pos] = '\0';
            fputs("\033]52;c;", stdout);
            fputs(encoded, stdout);
            fputs("\a", stdout);
            fflush(stdout);
        }
#endif
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1938: { /* term-clipboard-read() → string or #f */
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1939: { /* term-hyperlink(url, text) → string */
        Value text_val = vm_pop(vm), url_val = vm_pop(vm);
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* text = vm_value_as_string(vm, text_val);
        if (url && url->data && text && text->data) {
            size_t cap = strlen(url->data) + strlen(text->data) + 32;
            char* buf = (char*)malloc(cap);
            if (buf) {
                int n = snprintf(buf, cap, "\033]8;;%s\033\\%s\033]8;;\033\\",
                                 url->data, text->data);
                if (n >= 0 && (size_t)n < cap) {
                    vm_push(vm, vm_string_value(vm, buf, n));
                    free(buf);
                    break;
                }
                free(buf);
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1940: { /* term-detect-capabilities() → alist */
        int color_depth = 8;
        int unicode = 0;
        const char* colorterm = getenv("COLORTERM");
        const char* term = getenv("TERM");
        const char* lang = getenv("LANG");
        if (colorterm && (strstr(colorterm, "truecolor") || strstr(colorterm, "24bit")))
            color_depth = 24;
        else if (term && strstr(term, "256color"))
            color_depth = 8;
        if ((lang && (strstr(lang, "UTF-8") || strstr(lang, "utf8"))) ||
            (term && strstr(term, "utf")))
            unicode = 1;
        Value result = NIL_VAL;
        result = vm_cons_value(vm, vm_alist_entry(vm, "tty", BOOL_VAL(vm_term_stdout_is_tty())), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "unicode", BOOL_VAL(unicode)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "color-depth", INT_VAL(color_depth)), result);
        vm_push(vm, result);
        break;
    }
    case 1941: { /* term-bell() → bool */
        vm_term_write_tty("\a");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1942: { /* fs-watch-native(path, callback) → watcher or #f */
        Value callback_val = vm_pop(vm), path_val = vm_pop(vm);
        (void)callback_val;
        VmString* path = vm_value_as_string(vm, path_val);
        int handle = path ? vm_file_watch_start(vm, path->data, 0) : -1;
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1943: { /* fs-watch-recursive(path, callback) → watcher or #f */
        Value callback_val = vm_pop(vm), path_val = vm_pop(vm);
        (void)callback_val;
        VmString* path = vm_value_as_string(vm, path_val);
        int handle = path ? vm_file_watch_start(vm, path->data, 1) : -1;
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1944: { /* fs-watch-poll(watcher) → "event\tpath" or #f */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->fs_watchers) / sizeof(vm->fs_watchers[0])) &&
            vm->fs_watchers[handle].active) {
            int exists = 0;
            int64_t mtime_ns = 0;
            int64_t size = 0;
            vm_file_watch_signature(vm->fs_watchers[handle].path, &exists, &mtime_ns, &size);
            const char* event = NULL;
            if (vm->fs_watchers[handle].exists && !exists)
                event = "delete";
            else if (!vm->fs_watchers[handle].exists && exists)
                event = "create";
            else if (exists && (mtime_ns != vm->fs_watchers[handle].mtime_ns ||
                               size != vm->fs_watchers[handle].size))
                event = "change";

            vm->fs_watchers[handle].exists = exists;
            vm->fs_watchers[handle].mtime_ns = mtime_ns;
            vm->fs_watchers[handle].size = size;
            if (event) {
                char buf[1200];
                int n = snprintf(buf, sizeof(buf), "%s\t%s", event, vm->fs_watchers[handle].path);
                if (n > 0 && n < (int)sizeof(buf)) {
                    vm_push(vm, vm_string_value(vm, buf, n));
                    break;
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1945: { /* fs-unwatch(watcher) → bool */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->fs_watchers) / sizeof(vm->fs_watchers[0])) &&
            vm->fs_watchers[handle].active) {
            memset(&vm->fs_watchers[handle], 0, sizeof(vm->fs_watchers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1946: { /* ansi-strip(str) → string or #f */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_ansi_strip_value(vm, s));
        break;
    }
    case 1947: { /* string-display-width(str) → integer */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, INT_VAL(s ? vm_string_display_width_bytes(s->data, s->byte_len) : 0));
        break;
    }
    case 1948: { /* string-truncate-display(str, max, suffix) → string */
        Value suffix_val = vm_pop(vm);
        Value max_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        VmString* suffix = vm_value_as_string(vm, suffix_val);
        vm_push(vm, vm_string_truncate_display_value(vm, s, (int64_t)as_number(max_val), suffix));
        break;
    }
    case 1949: { /* executable-path(name) → string or #f */
        Value name_val = vm_pop(vm);
        VmString* name = vm_value_as_string(vm, name_val);
        vm_push(vm, vm_executable_path_value(vm, name ? name->data : NULL));
        break;
    }
    case 1950: { /* monotonic-time-ms() → integer */
        vm_push(vm, INT_VAL(vm_monotonic_time_ms()));
        break;
    }
    case 1951: { /* temp-directory() → string */
        const char* tmp = vm_temp_directory_path();
        vm_push(vm, vm_string_value(vm, tmp, -1));
        break;
    }
    case 1952: { /* prevent-sleep(reason) → handle or #f */
        Value reason_val = vm_pop(vm);
        (void)reason_val;
        int64_t handle = vm_prevent_sleep_start(vm);
        if (handle > 0) vm_push(vm, INT_VAL(handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1953: { /* allow-sleep(handle) → bool */
        Value handle_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_prevent_sleep_stop(vm, (int64_t)as_number(handle_val))));
        break;
    }
    case 1954: { /* url-encode(str) → string */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_encode_value(vm, s));
        break;
    }
    case 1955: { /* url-decode(str) → string */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_decode_value(vm, s));
        break;
    }
    case 1960: { /* url-parse(str) → alist or #f */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_parse_value(vm, s));
        break;
    }
    case 1961: { /* base64url-encode(data) → string */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64url_encode_value(vm, data_val));
        break;
    }
    case 1962: { /* base64url-decode(data) → string or #f */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64url_decode_value(vm, data_val));
        break;
    }
    case 2080: { /* base64-encode-string(data) → padded RFC 4648 string */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64_encode_value(vm, data_val));
        break;
    }
    case 2081: { /* base64-decode-string(data) → decoded string or #f */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64_decode_value(vm, data_val));
        break;
    }
    case 1963: { /* uuid-v4() → string */
        vm_push(vm, vm_uuid_v4_value(vm));
        break;
    }
    case 1964: { /* constant-time-equal?(a, b) → bool */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_constant_time_equal_value(vm, a_val, b_val));
        break;
    }
    case 1965: { /* sha256-file(path) → string or #f */
        Value path_val = vm_pop(vm);
        vm_push(vm, vm_sha256_file_value(vm, vm_value_as_string(vm, path_val)));
        break;
    }
    case 1966: { /* regex-compile(pattern) → handle or #f */
        Value pattern_val = vm_pop(vm);
        int handle = vm_regex_compile_handle(vm, vm_value_as_string(vm, pattern_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1967: { /* regex-free(handle) → bool */
        Value handle_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_regex_free_handle(vm, handle_val)));
        break;
    }
    case 1968: { /* regex-match(handle, subject) → string or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val), 0));
        break;
    }
    case 1969: { /* regex-match?(handle, subject) → bool */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val), 1));
        break;
    }
    case 1970: { /* regex-match-groups(handle, subject) → alist or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_groups_value(vm, vm_regex_get(vm, handle_val),
                                                vm_value_as_string(vm, subject_val)));
        break;
    }
    case 1971: { /* regex-split(handle, subject) → list or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_split_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val)));
        break;
    }
    case 1972: { /* current-timestamp() → seconds since epoch */
        vm_push(vm, FLOAT_VAL((double)vm_current_time_ns_now() / 1000000000.0));
        break;
    }
    case 1973: { /* current-time-ns() → integer nanoseconds since epoch */
        vm_push(vm, INT_VAL(vm_current_time_ns_now()));
        break;
    }
    case 1974: { /* format-iso8601(ns) → string */
        Value ns_val = vm_pop(vm);
        vm_push(vm, vm_format_iso8601_value(vm, ns_val));
        break;
    }
    case 1975: { /* parse-iso8601(str) → integer nanoseconds or #f */
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_parse_iso8601_value(vm, vm_value_as_string(vm, str_val)));
        break;
    }
    case 1976: { /* format-relative(seconds-ago) → string */
        Value seconds_val = vm_pop(vm);
        vm_push(vm, vm_format_relative_value(vm, (int64_t)as_number(seconds_val)));
        break;
    }
    case 1977: { /* local-timezone-offset() → seconds east of UTC */
        vm_push(vm, INT_VAL(vm_local_timezone_offset_seconds()));
        break;
    }
    case 1978: { /* diff-lines(old, new) → list of prefixed lines */
        Value new_val = vm_pop(vm), old_val = vm_pop(vm);
        vm_push(vm, vm_diff_lines_value(vm, vm_value_as_string(vm, old_val),
                                        vm_value_as_string(vm, new_val)));
        break;
    }
    case 1979: { /* fuzzy-match(pattern, candidates, key-fn, max) → ((score . candidate) ...) */
        Value max_val = vm_pop(vm), key_fn_val = vm_pop(vm);
        Value candidates_val = vm_pop(vm), pattern_val = vm_pop(vm);
        vm_push(vm, vm_fuzzy_match_value(vm, vm_value_as_string(vm, pattern_val),
                                         candidates_val, key_fn_val,
                                         (int)as_number(max_val)));
        break;
    }
    case 1980: { /* semver-parse(str) → alist or #f */
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_semver_parse_value(vm, vm_value_as_string(vm, str_val)));
        break;
    }
    case 1981: { /* semver-compare(a, b) → -1, 0, 1, or #f */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_semver_compare_value(vm, vm_value_as_string(vm, a_val),
                                            vm_value_as_string(vm, b_val)));
        break;
    }
    case 1982: { /* semver-satisfies?(version, range) → bool */
        Value range_val = vm_pop(vm), version_val = vm_pop(vm);
        vm_push(vm, vm_semver_satisfies_value(vm, vm_value_as_string(vm, version_val),
                                              vm_value_as_string(vm, range_val)));
        break;
    }
    case 1983: { /* make-pipe() → (read-fd . write-fd) or #f */
#if defined(ESHKOL_VM_WASM)
        int r = vm_guest_fd_alloc(vm), w = -1;
        /* Reserve the first slot before looking for the peer; otherwise the
         * allocator returns the same free slot twice and the pipe aliases one
         * writable endpoint (the read side can never become ready). */
        if (r >= 0) {
            vm->guest_fds[r].open = 1;
            w = vm_guest_fd_alloc(vm);
        }
        if (r >= 0 && w >= 0) {
            memset(&vm->guest_fds[r], 0, sizeof(vm->guest_fds[r]));
            memset(&vm->guest_fds[w], 0, sizeof(vm->guest_fds[w]));
            vm->guest_fds[r].open = vm->guest_fds[w].open = 1;
            vm->guest_fds[r].pipe = vm->guest_fds[w].pipe = r;
            vm->guest_fds[r].peer = w;
            vm->guest_fds[w].peer = r;
            vm->guest_fds[w].writable = 1;
            vm_push(vm, vm_cons_value(vm, INT_VAL(r), INT_VAL(w)));
            break;
        }
        if (r >= 0) vm->guest_fds[r].open = 0;
#elif !defined(_WIN32)
        int fds[2];
        if (pipe(fds) == 0) {
            Value pair = vm_cons_value(vm, INT_VAL((int64_t)fds[0]), INT_VAL((int64_t)fds[1]));
            vm_push(vm, pair);
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1984: { /* fd-write(fd, string-or-bytevector) → bytes or #f */
        Value data_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = (int)as_number(fd_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (fd >= 0 && data) {
            ssize_t n = write(fd, data, len);
            if (n >= 0) {
                vm_push(vm, INT_VAL((int64_t)n));
                break;
            }
        }
#elif defined(ESHKOL_VM_WASM)
        int fd = (int)as_number(fd_val);
        VmGuestFd* out = vm_guest_fd_valid(vm, fd) ? &vm->guest_fds[fd] : NULL;
        VmString* s = vm_value_as_string(vm, data_val);
        VmBytevector* bv = s ? NULL : vm_value_as_bytevector(vm, data_val);
        const unsigned char* src = s ? (const unsigned char*)s->data : (bv ? bv->data : NULL);
        size_t len = s ? (size_t)s->byte_len : (bv ? (size_t)bv->len : 0);
        if (out && out->writable && out->peer >= 0 &&
            vm_guest_fd_valid(vm, out->peer) && src) {
            VmGuestFd* in = &vm->guest_fds[out->peer];
            size_t avail = sizeof(in->data) - in->len;
            if (len > avail) len = avail;
            memcpy(in->data + in->len, src, len); in->len += len;
            vm_push(vm, INT_VAL((int64_t)len)); break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1985: { /* make-line-reader(fd, callback) → reader or #f */
        Value callback_val = vm_pop(vm), fd_val = vm_pop(vm);
        (void)callback_val;
        int handle = vm_line_reader_start(vm, (int)as_number(fd_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1986: { /* line-reader-poll(reader) → line string or #f */
        Value handle_val = vm_pop(vm);
        vm_push(vm, vm_line_reader_poll_value(vm, (int)as_number(handle_val)));
        break;
    }
    case 1987: { /* line-reader-close(reader) → bool */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->line_readers) / sizeof(vm->line_readers[0])) &&
            vm->line_readers[handle].active) {
            memset(&vm->line_readers[handle], 0, sizeof(vm->line_readers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1988: { /* fd-close(fd) → bool */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = (int)as_number(fd_val);
        if (fd >= 0 && close(fd) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#elif defined(ESHKOL_VM_WASM)
        int fd = (int)as_number(fd_val);
        if (vm_guest_fd_valid(vm, fd)) {
            vm->guest_fds[fd].open = 0;
            vm_guest_loop_forget_fd(vm, fd);
            vm_push(vm, BOOL_VAL(1)); break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    /* ═══════════════════════════════════════════════════════════════
     * ESH-0011 portable event loop — IDs 2220-2225.
     *
     * These forward straight to lib/core/event_loop.c, so handles, interest
     * bits, poll results and the error contract are byte-identical to the
     * JIT/AOT backends. The contract mirrored here:
     *   • make-event-loop → integer handle, or #f where no loop exists
     *   • use of a closed handle raises catchably (fails closed)
     *   • close of an already-closed handle → #f (observable, not fatal)
     *   • poll timeout → '(), not #f
     * ═══════════════════════════════════════════════════════════════ */
    case 2220: { /* make-event-loop(max-events) → handle or #f */
        Value max_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int requested = (int)as_number(max_val), slot = -1;
        if (requested <= 0 || requested > VM_GUEST_FD_MAX) {
            vm_raise_error_msg(vm, "make-event-loop: max-events out of range"); break;
        }
        for (int i = 0; i < VM_GUEST_LOOP_MAX; ++i)
            if (!vm->guest_loops[i].open) { slot = i; break; }
        if (slot < 0) { vm_push(vm, BOOL_VAL(0)); break; }
        const uint32_t generation = vm->guest_loops[slot].generation + 1u;
        memset(&vm->guest_loops[slot], 0, sizeof(vm->guest_loops[slot]));
        vm->guest_loops[slot].generation = generation ? generation : 1u;
        vm->guest_loops[slot].open = 1;
        vm->guest_loops[slot].max_fds = requested;
        vm->guest_loops[slot].n_fds = 0;
        vm_push(vm, INT_VAL(((int64_t)vm->guest_loops[slot].generation <<
                             VM_GUEST_LOOP_SLOT_BITS) | (slot + 1)));
#else
        int64_t requested = (int64_t)as_number(max_val);
        if (requested <= 0 || requested > ESHKOL_EVENT_LOOP_MAX_EVENTS) {
            vm_raise_error_msg(vm, "make-event-loop: max-events out of range");
            break;
        }
        int64_t handle = eshkol_event_loop_open_handle((int)requested);
        vm_push(vm, handle > 0 ? INT_VAL(handle) : BOOL_VAL(0));
#endif
        break;
    }
    case 2221: { /* event-loop-add-fd!(loop, fd, events) → #t */
        Value events_val = vm_pop(vm), fd_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val), fd = (int)as_number(fd_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop || !vm_guest_fd_valid(vm, fd) || (events_val.as.i & 3) == 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: invalid guest descriptor"); break;
        }
        int found = -1;
        for (int i = 0; i < loop->n_fds; ++i) if (loop->fds[i] == fd) found = i;
        if (found < 0) {
            if (loop->n_fds >= loop->max_fds) { vm_push(vm, BOOL_VAL(0)); break; }
            found = loop->n_fds++;
            loop->fds[found] = fd;
        }
        loop->events[found] = (int)as_number(events_val);
        vm_push(vm, BOOL_VAL(1));
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: not an open event loop");
            break;
        }
        int fd = (int)as_number(fd_val);
        int events = (int)as_number(events_val);
        if (fd < 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: not a file descriptor");
            break;
        }
        if ((events & ESHKOL_EVENT_ALL) == 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: interest mask must "
                                   "include 1 (read) and/or 2 (write)");
            break;
        }
        if (eshkol_event_loop_add(loop, fd, events, (uint64_t)fd)
                != ESHKOL_EVENT_LOOP_OK) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: the platform cannot "
                                   "watch that descriptor");
            break;
        }
        vm_push(vm, BOOL_VAL(1));
#endif
        break;
    }
    case 2222: { /* event-loop-remove-fd!(loop, fd) → #t or #f */
        Value fd_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val), fd = (int)as_number(fd_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop) { vm_raise_error_msg(vm, "event-loop-remove-fd!: not an open event loop"); break; }
        int found = -1;
        for (int i = 0; i < loop->n_fds; ++i) if (loop->fds[i] == fd) found = i;
        if (found < 0) { vm_push(vm, BOOL_VAL(0)); break; }
        loop->fds[found] = loop->fds[--loop->n_fds];
        loop->events[found] = loop->events[loop->n_fds];
        vm_push(vm, BOOL_VAL(1));
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-remove-fd!: not an open event loop");
            break;
        }
        int rc = eshkol_event_loop_remove(loop, (int)as_number(fd_val));
        /* ENOENT is an answer, not a failure: not-watched is the asked-for state. */
        vm_push(vm, BOOL_VAL(rc == ESHKOL_EVENT_LOOP_OK));
#endif
        break;
    }
    case 2223: { /* event-loop-poll(loop, timeout-ms) → ((fd . events) ...) */
        Value timeout_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop) { vm_raise_error_msg(vm, "event-loop-poll: not an open event loop"); break; }
        const int timeout_ms = (int)as_number(timeout_val);
        Value ready = vm_guest_ready_list(vm, loop);
        if (ready.type == VAL_NIL && timeout_ms > 0 && vm_guest_wait_ms_host(timeout_ms))
            ready = vm_guest_ready_list(vm, loop);
        vm_push(vm, ready);
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-poll: not an open event loop");
            break;
        }
        const eshkol_event_t* events = NULL;
        int n = 0;
        if (eshkol_event_loop_poll(loop, (int)as_number(timeout_val), &events, &n)
                != ESHKOL_EVENT_LOOP_OK) {
            vm_raise_error_msg(vm, "event-loop-poll: operating system error");
            break;
        }
        /* Built back-to-front so the list preserves the kernel's order. */
        Value list = NIL_VAL;
        for (int i = n - 1; i >= 0; --i) {
            Value entry = vm_cons_value(vm, INT_VAL((int64_t)events[i].fd),
                                        INT_VAL((int64_t)events[i].events));
            list = vm_cons_value(vm, entry, list);
        }
        vm_push(vm, list);
#endif
        break;
    }
    case 2224: { /* event-loop-close(loop) → #t, or #f if already closed */
        Value loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val);
        if (!vm_guest_loop_valid(vm, handle)) { vm_push(vm, BOOL_VAL(0)); break; }
        VmGuestLoop* loop = &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1];
        loop->n_fds = 0;
        memset(loop->fds, 0, sizeof(loop->fds));
        memset(loop->events, 0, sizeof(loop->events));
        loop->open = 0;
        vm_push(vm, BOOL_VAL(1));
#else
        vm_push(vm, BOOL_VAL(eshkol_event_loop_close_handle(
                                 (int64_t)as_number(loop_val))
                             == ESHKOL_EVENT_LOOP_OK));
#endif
        break;
    }
    case 2225: { /* event-loop-backend() → backend name string */
#ifdef ESHKOL_VM_WASM
        vm_push(vm, vm_string_value(vm, "guest", -1));
#else
        vm_push(vm, vm_string_value(vm, eshkol_event_loop_backend_name(), -1));
#endif
        break;
    }
    case 1989: { /* make-lru-cache(max-size) → cache or #f */
        Value max_val = vm_pop(vm);
        int handle = vm_lru_create(vm, (int)as_number(max_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1990: { /* lru-get(cache, key) → value or #f */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, vm_lru_get_value(vm, (int)as_number(cache_val), key_val));
        break;
    }
    case 1991: { /* lru-set!(cache, key, value) → bool */
        Value value_val = vm_pop(vm), key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_lru_set_value(vm, (int)as_number(cache_val), key_val, value_val)));
        break;
    }
    case 1992: { /* lru-has?(cache, key) → bool */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_lru_find_entry(vm, (int)as_number(cache_val), key_val) >= 0));
        break;
    }
    case 1993: { /* lru-delete!(cache, key) → bool */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        int idx = vm_lru_find_entry(vm, handle, key_val);
        if (idx >= 0) {
            memset(&vm->lru_caches[handle].entries[idx], 0, sizeof(vm->lru_caches[handle].entries[idx]));
            if (vm->lru_caches[handle].size > 0) vm->lru_caches[handle].size--;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1994: { /* lru-clear!(cache) → bool */
        Value cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        if (vm_lru_cache_valid(vm, handle)) {
            memset(vm->lru_caches[handle].entries, 0, sizeof(vm->lru_caches[handle].entries));
            vm->lru_caches[handle].size = 0;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1995: { /* lru-size(cache) → integer */
        Value cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        if (vm_lru_cache_valid(vm, handle))
            vm_push(vm, INT_VAL((int64_t)vm->lru_caches[handle].size));
        else
            vm_push(vm, INT_VAL(0));
        break;
    }
    case 1996: { /* _emit-event(emitter, event, args-list) → invoked-count or #f */
        Value args_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        int invoked = vm_event_emit(vm, (int)as_number(emitter_val), event_val, args_val);
        if (invoked >= 0) vm_push(vm, INT_VAL((int64_t)invoked));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1997: { /* make-event-emitter() → emitter or #f */
        int handle = vm_event_emitter_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1998: { /* on!(emitter, event, handler) → bool */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_event_listener_add(vm, (int)as_number(emitter_val),
                                                   event_val, handler_val, 0)));
        break;
    }
    case 1999: { /* once!(emitter, event, handler) → bool */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_event_listener_add(vm, (int)as_number(emitter_val),
                                                   event_val, handler_val, 1)));
        break;
    }
    case 2000: { /* off!(emitter, event, handler) → removed-count */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, INT_VAL((int64_t)vm_event_listener_remove(vm, (int)as_number(emitter_val),
                                                              event_val, handler_val)));
        break;
    }
    case 2001: { /* make-channel(capacity) → channel or #f */
        Value capacity_val = vm_pop(vm);
        int handle = vm_channel_create(vm, (int)as_number(capacity_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2002: { /* channel-send!(channel, value) → bool */
        Value value_val = vm_pop(vm), channel_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_channel_send_value(vm, (int)as_number(channel_val), value_val)));
        break;
    }
    case 2003: { /* channel-receive(channel, timeout-ms) → value or #f */
        Value timeout_val = vm_pop(vm), channel_val = vm_pop(vm);
        (void)timeout_val;
        vm_push(vm, vm_channel_receive_value(vm, (int)as_number(channel_val)));
        break;
    }
    case 2004: { /* channel-try-receive(channel) → value or #f */
        Value channel_val = vm_pop(vm);
        vm_push(vm, vm_channel_receive_value(vm, (int)as_number(channel_val)));
        break;
    }
    case 2005: { /* channel-close!(channel) → bool */
        Value channel_val = vm_pop(vm);
        int handle = (int)as_number(channel_val);
        if (vm_channel_valid(vm, handle)) {
            vm->channels[handle].closed = 1;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2006: { /* make-mutex() → mutex or #f */
        int handle = vm_mutex_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2007: { /* mutex-lock!(mutex) → bool */
        Value mutex_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_mutex_lock_handle(vm, (int)as_number(mutex_val))));
        break;
    }
    case 2008: { /* mutex-unlock!(mutex) → bool */
        Value mutex_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_mutex_unlock_handle(vm, (int)as_number(mutex_val))));
        break;
    }
    case 2009: { /* with-mutex(mutex, thunk) → value or #f */
        Value thunk_val = vm_pop(vm), mutex_val = vm_pop(vm);
        int handle = (int)as_number(mutex_val);
        if (thunk_val.type == VAL_CLOSURE && vm_mutex_lock_handle(vm, handle)) {
            Value result = vm_call_closure_from_native(vm, thunk_val, NULL, 0);
            (void)vm_mutex_unlock_handle(vm, handle);
            vm_push(vm, result);
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2010: { /* make-condition-variable() → cv or #f */
        int handle = vm_condvar_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2011: { /* condition-wait(cv, mutex) → bool */
        Value mutex_val = vm_pop(vm), cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        int mutex = (int)as_number(mutex_val);
        if (vm_condvar_valid(vm, cv) && vm_mutex_valid(vm, mutex)) {
            (void)vm_mutex_unlock_handle(vm, mutex);
            (void)vm_mutex_lock_handle(vm, mutex);
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2012: { /* condition-signal(cv) → bool */
        Value cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        if (vm_condvar_valid(vm, cv)) {
            vm->condvars[cv].signals++;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2013: { /* condition-broadcast(cv) → bool */
        Value cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        if (vm_condvar_valid(vm, cv)) {
            vm->condvars[cv].signals++;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2022: { /* make-timer(delay-ms, callback) → timer or #f */
        Value callback_val = vm_pop(vm), delay_val = vm_pop(vm);
        int handle = vm_timer_create(vm, (int64_t)as_number(delay_val), callback_val, 0);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2023: { /* timer-cancel!(timer) → bool */
        Value timer_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_timer_cancel(vm, (int)as_number(timer_val))));
        break;
    }
    case 2024: { /* make-interval(interval-ms, callback) → interval or #f */
        Value callback_val = vm_pop(vm), interval_val = vm_pop(vm);
        int handle = vm_timer_create(vm, (int64_t)as_number(interval_val), callback_val, 1);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2025: { /* interval-cancel!(interval) → bool */
        Value interval_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_timer_cancel(vm, (int)as_number(interval_val))));
        break;
    }
    case 2026: { /* timer-check(timer) → bool */
        Value timer_val = vm_pop(vm);
        int handle = (int)as_number(timer_val);
        if (vm_timer_valid(vm, handle) && vm->timers[handle].fired_count > 0) {
            vm->timers[handle].fired_count--;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2027: { /* db-transaction(db, thunk) → result or #f */
        Value thunk_val = vm_pop(vm), db_val = vm_pop(vm);
        VmSqliteExecFn exec_fn = vm_sqlite_exec_symbol();
        int64_t db = (int64_t)as_number(db_val);
        if (!exec_fn || thunk_val.type != VAL_CLOSURE || db < 0 ||
            exec_fn(db, "BEGIN") != 0) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        Value result = vm_call_closure_from_native(vm, thunk_val, NULL, 0);
        if (exec_fn(db, "COMMIT") != 0) {
            (void)exec_fn(db, "ROLLBACK");
            vm_push(vm, BOOL_VAL(0));
        } else {
            vm_push(vm, result);
        }
        break;
    }
    case 2028: { /* db-busy-timeout(db, ms) → bool */
        Value ms_val = vm_pop(vm), db_val = vm_pop(vm);
        VmSqliteExecFn exec_fn = vm_sqlite_exec_symbol();
        int64_t db = (int64_t)as_number(db_val);
        int64_t ms = (int64_t)as_number(ms_val);
        if (ms < 0) ms = 0;
        if (exec_fn && db >= 0) {
            char sql[96];
            snprintf(sql, sizeof(sql), "PRAGMA busy_timeout=%lld", (long long)ms);
            vm_push(vm, BOOL_VAL(exec_fn(db, sql) == 0));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2029: { /* db-last-insert-id(db) → integer or #f */
        Value db_val = vm_pop(vm);
        VmSqliteLastInsertIdFn fn = vm_sqlite_last_insert_id_symbol();
        if (fn) {
            int64_t rowid = fn((int64_t)as_number(db_val));
            if (rowid >= 0) {
                vm_push(vm, INT_VAL(rowid));
                break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2030: { /* db-changes(db) → integer or #f */
        Value db_val = vm_pop(vm);
        VmSqliteChangesFn fn = vm_sqlite_changes_symbol();
        if (fn) {
            int changes = fn((int64_t)as_number(db_val));
            if (changes >= 0) {
                vm_push(vm, INT_VAL((int64_t)changes));
                break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2031: { /* at-exit(thunk) → bool */
        Value thunk_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_exit_handler_add(vm, thunk_val)));
        break;
    }
    case 2032: { /* dlopen(path) → handle or #f */
        Value path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "ffi", "dlopen")) break;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data) {
            const char* cpath = (path->byte_len == 0) ? NULL : path->data;
            void* handle = dlopen(cpath, RTLD_LAZY | RTLD_LOCAL);
            int slot = vm_dlopen_store(vm, handle);
            if (slot > 0) {
                vm_push(vm, INT_VAL((int64_t)slot));
                break;
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2033: { /* dlsym(handle, name) → pointer-integer or #f */
        Value name_val = vm_pop(vm), handle_val = vm_pop(vm);
        if (vm_capability_denied(vm, "ffi", "dlsym")) break;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        int handle = (int)as_number(handle_val);
        VmString* name = vm_value_as_string(vm, name_val);
        if (vm_dlopen_valid(vm, handle) && name && name->data && name->byte_len > 0) {
            void* ptr = dlsym(vm->dynamic_libraries[handle].handle, name->data);
            if (ptr) {
                vm_push(vm, INT_VAL((int64_t)(intptr_t)ptr));
                break;
            }
        }
#else
        (void)name_val; (void)handle_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2034: { /* dlclose(handle) → bool */
        Value handle_val = vm_pop(vm);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        int handle = (int)as_number(handle_val);
        if (vm_dlopen_valid(vm, handle) &&
            dlclose(vm->dynamic_libraries[handle].handle) == 0) {
            vm->dynamic_libraries[handle].active = 0;
            vm->dynamic_libraries[handle].handle = NULL;
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)handle_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2035: { /* _format-list(fmt, args) → string or #f */
        Value args_val = vm_pop(vm), fmt_val = vm_pop(vm);
        vm_push(vm, vm_format_list_value(vm, vm_value_as_string(vm, fmt_val), args_val));
        break;
    }
    case 2036: { /* yoga-node-create() → node or #f */
        VmYogaCreateFn fn = (VmYogaCreateFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_create");
        int64_t handle = fn ? fn() : -1;
        if (handle > 0 && handle < (int64_t)(sizeof(vm->yoga_nodes) / sizeof(vm->yoga_nodes[0]))) {
            memset(&vm->yoga_nodes[handle], 0, sizeof(vm->yoga_nodes[handle]));
            vm->yoga_nodes[handle].active = 1;
            vm_push(vm, INT_VAL(handle));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2037: { /* yoga-node-set!(node, prop, value) → bool */
        Value value_val = vm_pop(vm), prop_val = vm_pop(vm), node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmString* prop = vm_value_as_string(vm, prop_val);
        VmYogaSetFloatFn set_float = (VmYogaSetFloatFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_set_float");
        VmYogaSetIntFn set_int = (VmYogaSetIntFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_set_int");
        int ok = vm_yoga_valid(vm, handle) && prop && prop->data && set_float && set_int;
        int float_prop = -1;
        int all_start = -1;
        if (ok && vm_yoga_string_eq(prop, "width")) float_prop = 0;
        else if (ok && vm_yoga_string_eq(prop, "height")) float_prop = 1;
        else if (ok && vm_yoga_string_eq(prop, "min-width")) float_prop = 2;
        else if (ok && vm_yoga_string_eq(prop, "min-height")) float_prop = 3;
        else if (ok && vm_yoga_string_eq(prop, "max-width")) float_prop = 4;
        else if (ok && vm_yoga_string_eq(prop, "max-height")) float_prop = 5;
        else if (ok && vm_yoga_string_eq(prop, "flex-grow")) float_prop = 6;
        else if (ok && vm_yoga_string_eq(prop, "flex-shrink")) float_prop = 7;
        else if (ok && vm_yoga_string_eq(prop, "flex-basis")) float_prop = 8;
        else if (ok && vm_yoga_string_eq(prop, "gap")) float_prop = 9;
        else if (ok && vm_yoga_string_eq(prop, "padding")) all_start = 10;
        else if (ok && vm_yoga_string_eq(prop, "padding-left")) float_prop = 10;
        else if (ok && vm_yoga_string_eq(prop, "padding-right")) float_prop = 11;
        else if (ok && vm_yoga_string_eq(prop, "padding-top")) float_prop = 12;
        else if (ok && vm_yoga_string_eq(prop, "padding-bottom")) float_prop = 13;
        else if (ok && vm_yoga_string_eq(prop, "margin")) all_start = 14;
        else if (ok && vm_yoga_string_eq(prop, "margin-left")) float_prop = 14;
        else if (ok && vm_yoga_string_eq(prop, "margin-right")) float_prop = 15;
        else if (ok && vm_yoga_string_eq(prop, "margin-top")) float_prop = 16;
        else if (ok && vm_yoga_string_eq(prop, "margin-bottom")) float_prop = 17;
        else if (ok && vm_yoga_string_eq(prop, "border")) all_start = 18;
        else if (ok && vm_yoga_string_eq(prop, "border-left")) float_prop = 18;
        else if (ok && vm_yoga_string_eq(prop, "border-right")) float_prop = 19;
        else if (ok && vm_yoga_string_eq(prop, "border-top")) float_prop = 20;
        else if (ok && vm_yoga_string_eq(prop, "border-bottom")) float_prop = 21;
        if (float_prop >= 0 || all_start >= 0) {
            double number = as_number(value_val);
            ok = isfinite(number);
            if (ok && all_start >= 0) {
                for (int i = 0; i < 4; ++i) set_float(handle, all_start + i, number);
            } else if (ok) {
                set_float(handle, float_prop, number);
            }
            vm_push(vm, BOOL_VAL(ok));
            break;
        }
        static const char* const flex_direction[] = {"column", "column-reverse", "row", "row-reverse"};
        static const char* const justify[] = {"flex-start", "center", "flex-end", "space-between", "space-around", "space-evenly"};
        static const char* const align[] = {"auto", "flex-start", "center", "flex-end", "stretch", "baseline", "space-between", "space-around", "space-evenly"};
        static const char* const position[] = {"static", "relative", "absolute"};
        static const char* const overflow[] = {"visible", "hidden", "scroll"};
        static const char* const display[] = {"flex", "none", "contents"};
        VmString* enum_string = vm_value_as_string(vm, value_val);
        int int_prop = -1;
        int enum_value = -1;
        if (ok && vm_yoga_string_eq(prop, "flex-direction")) {
            int_prop = 0; ok = vm_yoga_enum_value(enum_string, flex_direction, 4, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "justify-content")) {
            int_prop = 1; ok = vm_yoga_enum_value(enum_string, justify, 6, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-items")) {
            int_prop = 2; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-self")) {
            int_prop = 3; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-content")) {
            int_prop = 4; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "position-type")) {
            int_prop = 5; ok = vm_yoga_enum_value(enum_string, position, 3, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "overflow")) {
            int_prop = 6; ok = vm_yoga_enum_value(enum_string, overflow, 3, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "display")) {
            int_prop = 7; ok = vm_yoga_enum_value(enum_string, display, 3, &enum_value);
        } else {
            ok = 0;
        }
        if (ok) set_int(handle, int_prop, enum_value);
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2038: { /* yoga-node-add-child!(parent, child) → bool */
        Value child_val = vm_pop(vm), parent_val = vm_pop(vm);
        int parent = (int)as_number(parent_val);
        int child = (int)as_number(child_val);
        VmYogaAddChildFn fn = (VmYogaAddChildFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_add_child");
        int ok = fn && vm_yoga_valid(vm, parent) && vm_yoga_valid(vm, child) &&
                 parent != child && vm->yoga_nodes[child].parent == 0 &&
                 vm->yoga_nodes[parent].child_count < 511;
        if (ok) {
            for (int ancestor = parent; ancestor != 0;
                 ancestor = vm->yoga_nodes[ancestor].parent) {
                if (ancestor == child) { ok = 0; break; }
            }
        }
        if (ok) {
            int index = vm->yoga_nodes[parent].child_count;
            fn(parent, child, index);
            vm->yoga_nodes[parent].child_count++;
            vm->yoga_nodes[child].parent = parent;
        }
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2039: { /* yoga-node-calculate!(root, width, height) → bool */
        Value height_val = vm_pop(vm), width_val = vm_pop(vm), root_val = vm_pop(vm);
        int root = (int)as_number(root_val);
        VmYogaCalculateFn fn = (VmYogaCalculateFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_calculate");
        double width = as_number(width_val);
        double height = as_number(height_val);
        int ok = fn && vm_yoga_valid(vm, root) && isfinite(width) && isfinite(height) &&
                 width >= 0.0 && height >= 0.0;
        if (ok) fn(root, width, height);
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2040: { /* yoga-node-get-computed(node, prop) → number or #f */
        Value prop_val = vm_pop(vm), node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmString* prop = vm_value_as_string(vm, prop_val);
        VmYogaGetComputedFn fn = (VmYogaGetComputedFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_get_computed");
        int computed_prop = -1;
        if (vm_yoga_string_eq(prop, "left")) computed_prop = 0;
        else if (vm_yoga_string_eq(prop, "top")) computed_prop = 1;
        else if (vm_yoga_string_eq(prop, "width")) computed_prop = 2;
        else if (vm_yoga_string_eq(prop, "height")) computed_prop = 3;
        else if (vm_yoga_string_eq(prop, "padding-left")) computed_prop = 4;
        else if (vm_yoga_string_eq(prop, "padding-top")) computed_prop = 5;
        else if (vm_yoga_string_eq(prop, "padding-right")) computed_prop = 6;
        else if (vm_yoga_string_eq(prop, "padding-bottom")) computed_prop = 7;
        else if (vm_yoga_string_eq(prop, "margin-left")) computed_prop = 8;
        else if (vm_yoga_string_eq(prop, "margin-top")) computed_prop = 9;
        else if (vm_yoga_string_eq(prop, "margin-right")) computed_prop = 10;
        else if (vm_yoga_string_eq(prop, "margin-bottom")) computed_prop = 11;
        else if (vm_yoga_string_eq(prop, "border-left")) computed_prop = 12;
        else if (vm_yoga_string_eq(prop, "border-top")) computed_prop = 13;
        else if (vm_yoga_string_eq(prop, "border-right")) computed_prop = 14;
        else if (vm_yoga_string_eq(prop, "border-bottom")) computed_prop = 15;
        if (fn && vm_yoga_valid(vm, handle) && computed_prop >= 0)
            vm_push(vm, FLOAT_VAL(fn(handle, computed_prop)));
        else
            vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2041: { /* yoga-node-free!(node) → bool */
        Value node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmYogaFreeFn fn = (VmYogaFreeFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_free");
        if (fn && vm_yoga_valid(vm, handle)) {
            int parent = vm->yoga_nodes[handle].parent;
            if (vm_yoga_valid(vm, parent) && vm->yoga_nodes[parent].child_count > 0)
                vm->yoga_nodes[parent].child_count--;
            vm_yoga_clear_subtree(vm, handle);
            fn(handle);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2042: { /* http-server-create(port) → server or #f */
        Value port_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "http-server-create")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int requested_port = (int)as_number(port_val);
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0) {
            int opt = 1;
            (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, (socklen_t)sizeof(opt));
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = htons((uint16_t)requested_port);
            if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0 &&
                listen(fd, 8) == 0) {
                socklen_t addr_len = (socklen_t)sizeof(addr);
                if (getsockname(fd, (struct sockaddr*)&addr, &addr_len) == 0) {
                    int handle = vm_http_server_store(vm, fd, (int)ntohs(addr.sin_port));
                    if (handle > 0) {
                        vm_push(vm, INT_VAL((int64_t)handle));
                        break;
                    }
                }
            }
            close(fd);
        }
#else
        (void)port_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2043: { /* http-server-port(server) → integer or #f */
        Value server_val = vm_pop(vm);
        int handle = (int)as_number(server_val);
        if (vm_http_server_valid(vm, handle)) {
            vm_push(vm, INT_VAL((int64_t)vm->http_servers[handle].port));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2044: { /* http-server-accept(server, buffer-size, timeout-ms) → request string or #f */
        Value timeout_val = vm_pop(vm), buffer_val = vm_pop(vm), server_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(server_val);
        int buffer_size = (int)as_number(buffer_val);
        int timeout_ms = (int)as_number(timeout_val);
        if (buffer_size < 128) buffer_size = 128;
        if (buffer_size > 65536) buffer_size = 65536;
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_http_server_valid(vm, handle)) {
            struct pollfd pfd;
            pfd.fd = vm->http_servers[handle].listen_fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                int client_fd = accept(vm->http_servers[handle].listen_fd, NULL, NULL);
                if (client_fd >= 0) {
                    if (vm->http_servers[handle].client_fd >= 0)
                        close(vm->http_servers[handle].client_fd);
                    vm->http_servers[handle].client_fd = client_fd;
                    char* buf = (char*)malloc((size_t)buffer_size + 1);
                    if (buf) {
                        int total = 0;
                        while (total < buffer_size) {
                            ssize_t n = recv(client_fd, buf + total, (size_t)(buffer_size - total), 0);
                            if (n <= 0) break;
                            total += (int)n;
                            buf[total] = '\0';
                            if (strstr(buf, "\r\n\r\n") || strstr(buf, "\n\n")) break;
                        }
                        Value request = total > 0 ? vm_string_value(vm, buf, total) : BOOL_VAL(0);
                        free(buf);
                        vm_push(vm, request);
                        break;
                    }
                }
            }
        }
#else
        (void)timeout_val; (void)buffer_val; (void)server_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2045: { /* http-server-respond(server, status, content-type, body) → bool */
        Value body_val = vm_pop(vm), type_val = vm_pop(vm), status_val = vm_pop(vm), server_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(server_val);
        int status = (int)as_number(status_val);
        VmString* content_type = vm_value_as_string(vm, type_val);
        VmString* body = vm_value_as_string(vm, body_val);
        if (vm_http_server_valid(vm, handle) && vm->http_servers[handle].client_fd >= 0 &&
            body && body->data) {
            if (status <= 0) status = 200;
            const char* reason = status == 404 ? "Not Found" :
                                 status == 500 ? "Internal Server Error" :
                                 status == 400 ? "Bad Request" : "OK";
            const char* ctype = (content_type && content_type->data && content_type->byte_len > 0)
                ? content_type->data : "text/plain";
            char header[512];
            int hlen = snprintf(header, sizeof(header),
                                "HTTP/1.1 %d %s\r\n"
                                "Content-Type: %s\r\n"
                                "Content-Length: %lld\r\n"
                                "Connection: close\r\n\r\n",
                                status, reason, ctype, (long long)body->byte_len);
            if (hlen > 0 && hlen < (int)sizeof(header) &&
                send(vm->http_servers[handle].client_fd, header, (size_t)hlen, 0) == hlen &&
                send(vm->http_servers[handle].client_fd, body->data, (size_t)body->byte_len, 0) == body->byte_len) {
                close(vm->http_servers[handle].client_fd);
                vm->http_servers[handle].client_fd = -1;
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)body_val; (void)type_val; (void)status_val; (void)server_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2046: { /* http-server-close(server) → bool */
        Value server_val = vm_pop(vm);
        int handle = (int)as_number(server_val);
        if (vm_http_server_valid(vm, handle)) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
            if (vm->http_servers[handle].client_fd >= 0) close(vm->http_servers[handle].client_fd);
            if (vm->http_servers[handle].listen_fd >= 0) close(vm->http_servers[handle].listen_fd);
#endif
            memset(&vm->http_servers[handle], 0, sizeof(vm->http_servers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2047: { /* http-request(method, url, headers, body, timeout-ms) → (status headers body) or #f */
        Value timeout_val = vm_pop(vm), body_val = vm_pop(vm), headers_val = vm_pop(vm);
        Value url_val = vm_pop(vm), method_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "http-request")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* method = vm_value_as_string(vm, method_val);
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* headers = vm_value_as_string(vm, headers_val);
        VmString* body = vm_value_as_string(vm, body_val);
        char host[256];
        char path[2048];
        int port = 80;
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms <= 0) timeout_ms = 30000;
        /* The request line and the header block are decided against the
         * protocol grammar before a socket exists; the refusal is an ordinary
         * VM error naming the field that does not fit. */
        char method_text[64];
        if (!method || !method->data || method->byte_len <= 0 ||
            (size_t)method->byte_len >= sizeof(method_text)) {
            vm_raise_error_msg(vm, "http-request: method does not fit the protocol grammar");
            break;
        }
        memcpy(method_text, method->data, (size_t)method->byte_len);
        method_text[method->byte_len] = '\0';
        const char* header_block = (headers && headers->data) ? headers->data : "";
        const char* offending =
            eshkol_http_request_offending_field(method_text, NULL, header_block);
        if (offending) {
            char message[128];
            snprintf(message, sizeof(message),
                     "http-request: %s does not fit the protocol grammar", offending);
            vm_raise_error_msg(vm, message);
            break;
        }
        char rendered_headers[4096];
        if (!eshkol_http_render_header_block(header_block, rendered_headers,
                                             sizeof(rendered_headers), NULL)) {
            vm_raise_error_msg(vm, "http-request: header does not fit the protocol grammar");
            break;
        }
        if (vm_http_parse_url(url, host, sizeof(host), &port, path, sizeof(path))) {
            if (!eshkol_http_valid_request_target(path)) {
                vm_raise_error_msg(vm,
                    "http-request: request-target does not fit the protocol grammar");
                break;
            }
            if (!eshkol_http_valid_authority(host)) {
                vm_raise_error_msg(vm,
                    "http-request: Host header does not fit the protocol grammar");
                break;
            }
            int fd = vm_http_connect(host, port, timeout_ms);
            if (fd >= 0) {
                const char* body_data = (body && body->data) ? body->data : "";
                int64_t body_len = (body && body->data) ? body->byte_len : 0;
                char header[8192];
                int hlen = snprintf(header, sizeof(header),
                                    "%s %s HTTP/1.1\r\n"
                                    "Host: %s\r\n"
                                    "Connection: close\r\n"
                                    "%s"
                                    "Content-Length: %lld\r\n\r\n",
                                    method_text,
                                    path, host,
                                    rendered_headers,
                                    (long long)body_len);
                int ok = hlen > 0 && hlen < (int)sizeof(header);
                if (ok) {
                    ssize_t sent = send(fd, header, (size_t)hlen, 0);
                    ok = sent == hlen;
                }
                if (ok && body_len > 0) {
                    ssize_t sent = send(fd, body_data, (size_t)body_len, 0);
                    ok = sent == body_len;
                }
                if (ok) {
                    size_t cap = 65536;
                    size_t total = 0;
                    int oversized = 0;
                    char* response = (char*)malloc(cap + 1);
                    if (response) {
                        for (;;) {
                            if (total == cap) {
                                if (cap >= ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES) {
                                    char probe = 0;
                                    ssize_t extra = recv(fd, &probe, 1, 0);
                                    if (extra > 0) oversized = 1;
                                    break;
                                }
                                size_t next_cap = cap * 2;
                                if (next_cap > ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES)
                                    next_cap = ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES;
                                char* grown = (char*)realloc(response, next_cap + 1);
                                if (!grown) {
                                    free(response);
                                    response = NULL;
                                    break;
                                }
                                response = grown;
                                cap = next_cap;
                            }
                            ssize_t n = recv(fd, response + total, cap - total, 0);
                            if (n <= 0) break;
                            total += (size_t)n;
                        }
                        close(fd);
                        if (!response) {
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        if (oversized) {
                            free(response);
                            vm_raise_error_msg(vm,
                                "http-request: oversized HTTP response does not fit the protocol grammar");
                            break;
                        }
                        response[total] = '\0';
                        eshkol_http_parsed_response_t parsed;
                        const char* resp_offending = NULL;
                        if (!eshkol_http_parse_response(response, total, &parsed, &resp_offending)) {
                            char message[160];
                            snprintf(message, sizeof(message),
                                     "http-request: %s does not fit the protocol grammar",
                                     resp_offending ? resp_offending : "response");
                            free(response);
                            vm_raise_error_msg(vm, message);
                            break;
                        }
                        const char* body_ptr = response + parsed.body_offset;
                        size_t body_len = parsed.body_length;
                        char* decoded = NULL;
                        if (parsed.is_chunked) {
                            decoded = (char*)malloc(parsed.body_length + 1);
                            if (!decoded) {
                                free(response);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            size_t decoded_len = 0;
                            if (!eshkol_http_decode_chunked(body_ptr, parsed.body_length,
                                                            decoded, parsed.body_length,
                                                            &decoded_len)) {
                                free(decoded);
                                free(response);
                                vm_raise_error_msg(vm,
                                    "http-request: chunked response body does not fit the protocol grammar");
                                break;
                            }
                            decoded[decoded_len] = '\0';
                            body_ptr = decoded;
                            body_len = decoded_len;
                        }
                        Value result = vm_http_response_value(vm, parsed.status,
                                                              response, (int)parsed.header_length,
                                                              body_ptr, (int)body_len);
                        free(decoded);
                        free(response);
                        vm_push(vm, result);
                        break;
                    }
                }
                close(fd);
            }
        }
#else
        (void)timeout_val; (void)body_val; (void)headers_val; (void)url_val; (void)method_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2048: { /* websocket-connect(url, headers) → ws or #f */
        Value headers_val = vm_pop(vm), url_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "websocket-connect")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* headers = vm_value_as_string(vm, headers_val);
        char host[256];
        char path[2048];
        int port = 80;
        const char* ws_header_block = (headers && headers->data) ? headers->data : "";
        const char* ws_offending =
            eshkol_http_request_offending_field_ex("GET", NULL,
                                                   ws_header_block, 1);
        if (ws_offending) {
            char message[128];
            snprintf(message, sizeof(message),
                     "websocket-connect: %s does not fit the protocol grammar",
                     ws_offending);
            vm_raise_error_msg(vm, message);
            break;
        }
        char ws_rendered_headers[2048];
        if (!eshkol_http_render_header_block(ws_header_block, ws_rendered_headers,
                                             sizeof(ws_rendered_headers), NULL)) {
            vm_raise_error_msg(vm,
                "websocket-connect: header does not fit the protocol grammar");
            break;
        }
        if (vm_ws_parse_url(url, host, sizeof(host), &port, path, sizeof(path))) {
            if (!eshkol_http_valid_request_target(path)) {
                vm_raise_error_msg(vm,
                    "websocket-connect: request-target does not fit the protocol grammar");
                break;
            }
            if (!eshkol_http_valid_authority(host)) {
                vm_raise_error_msg(vm,
                    "websocket-connect: Host header does not fit the protocol grammar");
                break;
            }
            /* One key per handshake, from the operating system's
             * cryptographic source; the server's answer is checked against
             * it, so without a key there is no handshake to make. */
            char ws_key[ESHKOL_WS_KEY_CAPACITY];
            if (!eshkol_ws_generate_key(ws_key, sizeof(ws_key))) {
                vm_raise_error_msg(vm,
                    "websocket-connect: the cryptographic source for Sec-WebSocket-Key is unavailable");
                break;
            }
            int fd = vm_http_connect(host, port, 5000);
            if (fd >= 0) {
                char request[4096];
                int n = snprintf(request, sizeof(request),
                                 "GET %s HTTP/1.1\r\n"
                                 "Host: %s\r\n"
                                 "Upgrade: websocket\r\n"
                                 "Connection: Upgrade\r\n"
                                 "Sec-WebSocket-Version: 13\r\n"
                                 "Sec-WebSocket-Key: %s\r\n"
                                 "%s"
                                 "\r\n",
                                 path, host, ws_key, ws_rendered_headers);
                if (n > 0 && n < (int)sizeof(request) &&
                    vm_ws_send_all(fd, request, (size_t)n)) {
                    char response[4096];
                    ssize_t r = recv(fd, response, sizeof(response) - 1, 0);
                    if (r > 0) {
                        response[r] = '\0';
                        /* RFC 6455 section 4.1: 101, the Upgrade and
                         * Connection fields, and a Sec-WebSocket-Accept
                         * equal to the value derived from this key. */
                        if (eshkol_ws_handshake_refusal(response, (size_t)r,
                                                        ws_key) == NULL) {
                            int handle = vm_ws_store(vm, fd);
                            if (handle > 0) {
                                vm_push(vm, INT_VAL((int64_t)handle));
                                break;
                            }
                        }
                    }
                }
                close(fd);
            }
        }
#else
        (void)headers_val; (void)url_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2049: { /* websocket-send(ws, data) → bool */
        Value data_val = vm_pop(vm), ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        VmString* data = vm_value_as_string(vm, data_val);
        if (vm_ws_valid(vm, handle) && data && data->data) {
            vm_push(vm, BOOL_VAL(vm_ws_send_frame(vm->websocket_clients[handle].fd, 1,
                                                  data->data, (size_t)data->byte_len)));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2050: { /* websocket-send-binary(ws, data) → bool */
        Value data_val = vm_pop(vm), ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (vm_ws_valid(vm, handle) && data) {
            vm_push(vm, BOOL_VAL(vm_ws_send_frame(vm->websocket_clients[handle].fd, 2, data, len)));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2051: { /* websocket-receive(ws, timeout-ms) → (type . data) or #f */
        Value timeout_val = vm_pop(vm), ws_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(ws_val);
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_ws_valid(vm, handle)) {
            int fd = vm->websocket_clients[handle].fd;
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                unsigned char hdr[2];
                if (recv(fd, hdr, 2, MSG_WAITALL) != 2) {
                    vm_ws_fail_connection(vm, handle, 0);
                    vm_push(vm, BOOL_VAL(0));
                    break;
                }
                {
                    int fin = (hdr[0] & 0x80) != 0;
                    int opcode = hdr[0] & 0x0f;
                    uint64_t len = hdr[1] & 0x7f;
                    int short_read = 0;
                    if (len == 126) {
                        unsigned char ext[2];
                        if (recv(fd, ext, 2, MSG_WAITALL) != 2) short_read = 1;
                        else len = ((uint64_t)ext[0] << 8) | ext[1];
                    } else if (len == 127) {
                        unsigned char ext[8];
                        if (recv(fd, ext, 8, MSG_WAITALL) != 8) short_read = 1;
                        else {
                            len = 0;
                            for (int i = 0; i < 8; i++) len = (len << 8) | ext[i];
                        }
                    }
                    if (short_read) {
                        vm_ws_fail_connection(vm, handle, 0);
                        vm_push(vm, BOOL_VAL(0));
                        break;
                    }
                    /* Judged before a byte of payload is read; a refusal fails
                     * the connection rather than leaving the stream mid-frame
                     * with the next frame header under the peer's control. */
                    {
                        const int in_fragment =
                            vm->websocket_clients[handle].fragment_opcode != 0;
                        const eshkol_ws_frame_verdict verdict =
                            eshkol_ws_examine_frame(hdr[0], hdr[1], len,
                                                    in_fragment);
                        if (verdict != ESHKOL_WS_FRAME_OK) {
                            vm_ws_fail_connection(
                                vm, handle, eshkol_ws_frame_close_code(verdict));
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                    }
                    {
                        char* payload = (char*)malloc((size_t)len + 1);
                        if (!payload) {
                            vm_ws_fail_connection(vm, handle, 1011);
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        if (len > 0 &&
                            recv(fd, payload, (size_t)len, MSG_WAITALL) !=
                                (ssize_t)len) {
                            free(payload);
                            vm_ws_fail_connection(vm, handle, 0);
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        payload[len] = '\0';
                        if (opcode & 0x08) {
                            const char* control_type =
                                opcode == 9 ? "ping" :
                                opcode == 10 ? "pong" :
                                opcode == 8 ? "close" : "unknown";
                            if (opcode == 9)
                                (void)vm_ws_send_frame(fd, 10, payload,
                                                       (size_t)len);
                            if (opcode == 8)
                                vm->websocket_clients[handle].closed = 1;
                            {
                                Value control = vm_cons_value(vm,
                                    vm_string_value(vm, control_type, -1),
                                    vm_string_value(vm, payload, (int64_t)len));
                                free(payload);
                                vm_push(vm, control);
                            }
                            break;
                        }
                        {
                            int message_opcode =
                                opcode == 0
                                    ? vm->websocket_clients[handle].fragment_opcode
                                    : opcode;
                            size_t total =
                                vm->websocket_clients[handle].fragment_length +
                                (size_t)len;
                            char* gathered;
                            if (total > eshkol_ws_max_frame_bytes()) {
                                free(payload);
                                vm_ws_fail_connection(vm, handle, 1009);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            gathered = (char*)realloc(
                                vm->websocket_clients[handle].fragment_data,
                                total + 1);
                            if (!gathered) {
                                free(payload);
                                vm_ws_fail_connection(vm, handle, 1011);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            if (len > 0)
                                memcpy(gathered +
                                           vm->websocket_clients[handle]
                                               .fragment_length,
                                       payload, (size_t)len);
                            gathered[total] = '\0';
                            free(payload);
                            vm->websocket_clients[handle].fragment_data = gathered;
                            vm->websocket_clients[handle].fragment_length = total;
                            if (!fin) {
                                vm->websocket_clients[handle].fragment_opcode =
                                    message_opcode;
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            vm->websocket_clients[handle].fragment_opcode = 0;
                            vm->websocket_clients[handle].fragment_data = NULL;
                            vm->websocket_clients[handle].fragment_length = 0;
                            if (message_opcode == 1 &&
                                !eshkol_ws_valid_utf8(gathered, total)) {
                                free(gathered);
                                vm_ws_fail_connection(vm, handle, 1007);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            {
                                Value result = vm_cons_value(vm,
                                    vm_string_value(vm,
                                        message_opcode == 1 ? "text" : "binary",
                                        -1),
                                    vm_string_value(vm, gathered,
                                                    (int64_t)total));
                                free(gathered);
                                vm_push(vm, result);
                            }
                            break;
                        }
                    }
                }
            }
        }
#else
        (void)timeout_val; (void)ws_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2052: { /* websocket-close(ws) → bool */
        Value ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        if (vm_ws_valid(vm, handle)) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
            (void)vm_ws_send_frame(vm->websocket_clients[handle].fd, 8, "", 0);
            close(vm->websocket_clients[handle].fd);
            if (vm->websocket_clients[handle].fragment_data)
                free(vm->websocket_clients[handle].fragment_data);
#endif
            memset(&vm->websocket_clients[handle], 0, sizeof(vm->websocket_clients[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2053: { /* ts-parser-new(language) → parser or #f */
        Value language_val = vm_pop(vm);
        VmString* language = vm_value_as_string(vm, language_val);
        VmTsParserNewFn new_fn = (VmTsParserNewFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_parser_new");
        char* language_copy = vm_ts_string_copy(language);
        if (new_fn && language_copy) {
            int64_t handle = new_fn(language_copy);
            free(language_copy);
            if (handle > 0 &&
                handle < (int64_t)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0]))) {
                vm->ts_parsers[handle].active = 1;
                vm_push(vm, INT_VAL(handle));
                break;
            }
            if (handle > 0) {
                VmTsParserFreeFn free_fn = (VmTsParserFreeFn)(uintptr_t)
                    vm_ts_symbol("eshkol_ts_parser_free");
                if (free_fn) free_fn(handle);
            }
        } else {
            free(language_copy);
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2054: { /* ts-parser-free(parser) → bool */
        Value parser_val = vm_pop(vm);
        int handle = (int)as_number(parser_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0])) &&
            vm->ts_parsers[handle].active) {
            VmTsParserFreeFn free_fn = (VmTsParserFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_parser_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            memset(&vm->ts_parsers[handle], 0, sizeof(vm->ts_parsers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2055: { /* ts-parse(parser, source) → tree or #f */
        Value source_val = vm_pop(vm), parser_val = vm_pop(vm);
        int parser = (int)as_number(parser_val);
        VmString* source = vm_value_as_string(vm, source_val);
        if (parser > 0 && parser < (int)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0])) &&
            vm->ts_parsers[parser].active && source && source->data) {
            VmTsParseFn parse_fn = (VmTsParseFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_parse");
            if (parse_fn && source->byte_len <= INT32_MAX) {
                int64_t tree = parse_fn(parser, source->data, (int32_t)source->byte_len);
                if (tree > 0 &&
                    tree < (int64_t)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0]))) {
                    vm->ts_trees[tree].active = 1;
                    vm_push(vm, INT_VAL(tree));
                    break;
                }
                if (tree > 0) {
                    VmTsTreeFreeFn free_fn = (VmTsTreeFreeFn)(uintptr_t)
                        vm_ts_symbol("eshkol_ts_tree_free");
                    if (free_fn) free_fn(tree);
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2056: { /* ts-tree-free(tree) → bool */
        Value tree_val = vm_pop(vm);
        int handle = (int)as_number(tree_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) &&
            vm->ts_trees[handle].active) {
            VmTsTreeFreeFn free_fn = (VmTsTreeFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_tree_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            for (int i = 0; i < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])); i++) {
                if (vm->ts_nodes[i].active && vm->ts_nodes[i].tree == handle)
                    memset(&vm->ts_nodes[i], 0, sizeof(vm->ts_nodes[i]));
            }
            memset(&vm->ts_trees[handle], 0, sizeof(vm->ts_trees[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2057: { /* ts-node-type(node) → string or #f */
        Value node_val = vm_pop(vm);
        int node = (int)as_number(node_val);
        if (node > 0 && node < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])) &&
            vm->ts_nodes[node].active) {
            vm_push(vm, vm_string_value(vm, vm->ts_nodes[node].type, -1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2058: { /* ts-node-text(node, source) → string or #f */
        Value source_val = vm_pop(vm), node_val = vm_pop(vm);
        (void)source_val;
        int node = (int)as_number(node_val);
        if (node > 0 && node < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])) &&
            vm->ts_nodes[node].active) {
            VmTsNodeTextFn text_fn = (VmTsNodeTextFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_node_text");
            uint32_t start = vm->ts_nodes[node].start;
            uint32_t end = vm->ts_nodes[node].end;
            int tree = vm->ts_nodes[node].tree;
            int32_t required = text_fn ? text_fn(tree, start, end, NULL, 0) : -1;
            if (required >= 0) {
                char* buffer = (char*)malloc((size_t)required + 1u);
                if (buffer && text_fn(tree, start, end, buffer, required + 1) == required) {
                    Value text_value = vm_string_value(vm, buffer, required);
                    free(buffer);
                    vm_push(vm, text_value);
                    break;
                }
                free(buffer);
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2059: { /* ts-node-children(node) → list or #f */
        Value node_val = vm_pop(vm);
        vm_push(vm, vm_ts_node_children_value(vm, (int)as_number(node_val)));
        break;
    }
    case 2060: { /* ts-query-new(language, pattern) → query or #f */
        Value pattern_val = vm_pop(vm), language_val = vm_pop(vm);
        VmString* language = vm_value_as_string(vm, language_val);
        VmString* pattern = vm_value_as_string(vm, pattern_val);
        VmTsQueryNewFn new_fn = (VmTsQueryNewFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_query_new");
        char* language_copy = vm_ts_string_copy(language);
        char* pattern_copy = vm_ts_string_copy(pattern);
        if (new_fn && language_copy && pattern_copy) {
            int64_t query = new_fn(language_copy, pattern_copy);
            free(language_copy);
            free(pattern_copy);
            if (query > 0 &&
                query < (int64_t)(sizeof(vm->ts_queries) / sizeof(vm->ts_queries[0]))) {
                vm->ts_queries[query].active = 1;
                vm_push(vm, INT_VAL(query));
                break;
            }
            if (query > 0) {
                VmTsQueryFreeFn free_fn = (VmTsQueryFreeFn)(uintptr_t)
                    vm_ts_symbol("eshkol_ts_query_free");
                if (free_fn) free_fn(query);
            }
        } else {
            free(language_copy);
            free(pattern_copy);
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2061: { /* ts-query-matches(query, tree, source) → list or #f */
        Value source_val = vm_pop(vm), tree_val = vm_pop(vm), query_val = vm_pop(vm);
        (void)source_val;
        int query = (int)as_number(query_val);
        int tree = (int)as_number(tree_val);
        vm_push(vm, vm_ts_query_matches_value(vm, query, tree));
        break;
    }
    case 2062: { /* ts-query-free(query) → bool */
        Value query_val = vm_pop(vm);
        int handle = (int)as_number(query_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_queries) / sizeof(vm->ts_queries[0])) &&
            vm->ts_queries[handle].active) {
            VmTsQueryFreeFn free_fn = (VmTsQueryFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_query_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            memset(&vm->ts_queries[handle], 0, sizeof(vm->ts_queries[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2063: { /* ts-available() → bool */
        VmTsAvailableFn available_fn = (VmTsAvailableFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_available");
        vm_push(vm, BOOL_VAL(available_fn && available_fn() != 0));
        break;
    }
    case 2064: { /* ts-tree-root(tree) → node or #f */
        Value tree_val = vm_pop(vm);
        int tree = (int)as_number(tree_val);
        if (tree > 0 && tree < (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) &&
            vm->ts_trees[tree].active) {
            VmTsTreeRootFn root_fn = (VmTsTreeRootFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_tree_root");
            int32_t required = root_fn ? root_fn(tree, NULL, 0) : -1;
            if (required >= 0) {
                char* record = (char*)malloc((size_t)required + 1u);
                if (record && root_fn(tree, record, required + 1) == required) {
                    int node = vm_ts_store_node(vm, tree, 1, record);
                    free(record);
                    if (node > 0) {
                        vm_push(vm, INT_VAL((int64_t)node));
                        break;
                    }
                } else {
                    free(record);
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2065: { /* http-set-proxy(url) → bool */
        Value proxy_val = vm_pop(vm);
        VmString* proxy = vm_value_as_string(vm, proxy_val);
        if (proxy && proxy->data && proxy->byte_len < (int64_t)sizeof(vm->http_proxy_url)) {
            snprintf(vm->http_proxy_url, sizeof(vm->http_proxy_url),
                     "%.*s", (int)proxy->byte_len, proxy->data);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2066: { /* http-set-tls-client-cert(cert, key, ca) → bool */
        Value ca_val = vm_pop(vm), key_val = vm_pop(vm), cert_val = vm_pop(vm);
        VmString* cert = vm_value_as_string(vm, cert_val);
        VmString* key = vm_value_as_string(vm, key_val);
        VmString* ca = vm_value_as_string(vm, ca_val);
        if (cert && key && ca && cert->data && key->data && ca->data &&
            cert->byte_len < (int64_t)sizeof(vm->http_tls_cert) &&
            key->byte_len < (int64_t)sizeof(vm->http_tls_key) &&
            ca->byte_len < (int64_t)sizeof(vm->http_tls_ca)) {
            snprintf(vm->http_tls_cert, sizeof(vm->http_tls_cert),
                     "%.*s", (int)cert->byte_len, cert->data);
            snprintf(vm->http_tls_key, sizeof(vm->http_tls_key),
                     "%.*s", (int)key->byte_len, key->data);
            snprintf(vm->http_tls_ca, sizeof(vm->http_tls_ca),
                     "%.*s", (int)ca->byte_len, ca->data);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2067: { /* display-error(str) → bool */
        Value str_val = vm_pop(vm);
        VmString* str = vm_value_as_string(vm, str_val);
        if (str && str->data) {
            fwrite(str->data, 1, (size_t)str->byte_len, stderr);
            fflush(stderr);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2068: { /* open-binary-input-file(path) → port or #f */
        Value path_val = vm_pop(vm);
        VmString* path = vm_value_as_string(vm, path_val);
        VmPort* p = (path && path->data)
            ? vm_port_open_binary_input_file(&vm->heap.regions, path->data)
            : NULL;
        if (p) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, p); break; }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2069: { /* open-binary-output-file(path) → port or #f */
        Value path_val = vm_pop(vm);
        VmString* path = vm_value_as_string(vm, path_val);
        VmPort* p = (path && path->data)
            ? vm_port_open_binary_output_file(&vm->heap.regions, path->data)
            : NULL;
        if (p) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, p); break; }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2070: { /* read-u8([port]) → byte or eof */
        Value port_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_input(vm)
                                               : vm_value_as_port(vm, port_val);
        int b = vm_port_read_u8(p);
        /* END OF INPUT IS THE EOF OBJECT, not the empty list. `read-char`
         * (case 583) has always answered VAL_EOF, tests/io/binary_io_test.esk
         * checks `(eof-object? (read-u8 in))`, and the native engine passes
         * it; the VM answered `()`, so `eof-object?` said #f and a reader
         * loop written against the documented contract never terminated. */
        vm_push(vm, b < 0 ? (Value){.type = VAL_EOF} : INT_VAL(b));
        break;
    }
    case 2071: { /* write-u8(byte [, port]) → void */
        Value port_val = vm_pop(vm), byte_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_output(vm)
                                               : vm_value_as_port(vm, port_val);
        vm_port_write_u8(p, (int)as_number(byte_val));
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2072: { /* read-bytevector(k [, port]) → bytevector or eof */
        Value port_val = vm_pop(vm), k_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_input(vm)
                                               : vm_value_as_port(vm, port_val);
        int k = (int)as_number(k_val);
        if (!p || k < 0) { vm_push(vm, NIL_VAL); break; }
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, k, 0);
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        int n = 0;
        for (; n < k; n++) {
            int b = vm_port_read_u8(p);
            if (b < 0) break;
            bv->data[n] = (uint8_t)b;
        }
        /* R7RS: the eof object only when NO bytes could be read; a short
         * read answers the shorter bytevector. */
        if (n == 0 && k > 0) { vm_push(vm, (Value){.type = VAL_EOF}); break; }
        bv->len = n;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2073: { /* write-bytevector(bv [, port]) → void */
        Value port_val = vm_pop(vm), bv_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_output(vm)
                                               : vm_value_as_port(vm, port_val);
        VmBytevector* bv = vm_value_as_bytevector(vm, bv_val);
        if (p && bv) vm_port_write_bytevector(p, (const char*)bv->data, bv->len);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2014: { /* json-get-in(obj, path [, default]) → value; default #f */
        Value default_val = vm_pop(vm), path_val = vm_pop(vm), obj_val = vm_pop(vm);
        if (vm_native_absent(default_val)) default_val = BOOL_VAL(0);
        vm_push(vm, vm_json_get_in_value(vm, obj_val, path_val, default_val));
        break;
    }
    case 2015: { /* json-stringify-pretty(obj, indent) → string or #f */
        Value indent_val = vm_pop(vm), obj_val = vm_pop(vm);
        vm_push(vm, vm_json_stringify_pretty_value(vm, obj_val, (int)as_number(indent_val)));
        break;
    }
    case 2016: { /* json-merge(a, b) → merged alist */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_json_merge_value(vm, a_val, b_val));
        break;
    }
    case 2017: { /* compression-available() → bool */
        vm_push(vm, BOOL_VAL(vm_compression_available()));
        break;
    }
    case 2018: { /* deflate(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_deflate_alloc")));
        break;
    }
    default:
        vm_dispatch_native_ext(vm, fid);
        break;
    }
}
