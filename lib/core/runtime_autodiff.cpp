/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Automatic differentiation runtime helpers.
 */

#include "arena_memory.h"
#include "../../inc/eshkol/logger.h"
#include "../../inc/eshkol/core/rational.h"
#include "../../inc/eshkol/core/bignum.h"

#include <eshkol/core/scalar_adjoint.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>

extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type,
                                      const char* fmt, ...);

extern "C" {
double eshkol_ad_divisor_pullback(double upstream, double numerator, double denominator) {
    return eshkol_ad_divisor_contribution(upstream, numerator, denominator);
}


// Global tape pointer for AD operations.
// NOTE: Not thread_local — LLVM ExternalLinkage globals cannot link against
// C thread_local symbols portably (macOS ARM64 TLS ABI mismatch). Thread
// safety is ensured by the AD tape stack, which is thread_local.
// parallel-map workers don't perform AD internally; the main thread controls
// AD mode. If parallel AD is needed, use per-task tape allocation.
ad_tape_t* __current_ad_tape = nullptr;

// Global AD mode flag. It is intentionally shared so lambdas from one LLVM
// module can see AD mode set by another module in REPL/JIT workflows.
bool __ad_mode_active = false;

// ===== AD Phase A instrumentation counters =====
// Process-global (not thread_local): AD runs on the main thread and the Scheme
// reader builtins that expose these must observe the same object the emitted
// increments write. Kept plain so LLVM ExternalLinkage globals link portably.
static EshkolADCounters __eshkol_ad_counters = {0, 0, 0, 0, 0, 0, 0};

void eshkol_ad_counters_reset(void) {
    __eshkol_ad_counters.primal_calls = 0;
    __eshkol_ad_counters.reverse_passes = 0;
    __eshkol_ad_counters.tape_allocations = 0;
    __eshkol_ad_counters.tape_nodes = 0;
    __eshkol_ad_counters.scalar_ad_nodes = 0;
    __eshkol_ad_counters.tensor_ad_nodes = 0;
    __eshkol_ad_counters.finite_difference_evals = 0;
}
void eshkol_ad_counters_get(EshkolADCounters* out) {
    if (out) *out = __eshkol_ad_counters;
}
/** Increment the primal-call counter (see eshkol_ad_counter_primal_calls()). */
void eshkol_ad_count_primal(void)  { __eshkol_ad_counters.primal_calls++; }
/** Increment the reverse-pass counter (see eshkol_ad_counter_reverse_passes()). */
void eshkol_ad_count_reverse(void) { __eshkol_ad_counters.reverse_passes++; }
/** Increment the finite-difference-eval counter (see eshkol_ad_counter_finite_difference_evals()). */
void eshkol_ad_count_fd(void)      { __eshkol_ad_counters.finite_difference_evals++; }
void eshkol_ad_count_scalar_node(void) { __eshkol_ad_counters.scalar_ad_nodes++; }
void eshkol_ad_count_tensor_node(void) { __eshkol_ad_counters.tensor_ad_nodes++; }
uint64_t eshkol_ad_counter_primal_calls(void)  { return __eshkol_ad_counters.primal_calls; }
uint64_t eshkol_ad_counter_reverse_passes(void){ return __eshkol_ad_counters.reverse_passes; }
uint64_t eshkol_ad_counter_tape_allocations(void) { return __eshkol_ad_counters.tape_allocations; }
uint64_t eshkol_ad_counter_tape_nodes(void)    { return __eshkol_ad_counters.tape_nodes; }
uint64_t eshkol_ad_counter_scalar_ad_nodes(void) { return __eshkol_ad_counters.scalar_ad_nodes; }
uint64_t eshkol_ad_counter_tensor_ad_nodes(void) { return __eshkol_ad_counters.tensor_ad_nodes; }
// eshkol_ad_strict_enabled() reads an environment variable and therefore
// lives in lib/core/config.cpp (runtime-hosted), not here: runtime core
// sources must stay free of environment-variable and other hosted-only OS
// dependencies so they can
// build for freestanding/embedded targets (enforced by
// tests/toolchain/runtime_core_boundary_test.cpp).
uint64_t eshkol_ad_counter_finite_difference_evals(void) {
    return __eshkol_ad_counters.finite_difference_evals;
}

// Reverse-over-forward detector for the one-pass gradient guard (see header).
static uint64_t __eshkol_ad_mixed_record_count = 0;
uint64_t eshkol_ad_mixed_record_count(void) { return __eshkol_ad_mixed_record_count; }

/**
 * @brief Debug helper that logs the current global AD-mode flag to stderr.
 *
 * Intended for troubleshooting AD activation issues; has no effect on
 * program behavior beyond the diagnostic print.
 *
 * @param context Label identifying the call site, printed alongside the flag.
 */
void debug_print_ad_mode(const char* context) {
    std::fprintf(stderr, "[AD_MODE_DEBUG] %s: __ad_mode_active = %s\n",
                 context, __ad_mode_active ? "TRUE" : "FALSE");
}

/**
 * @brief Debug helper that logs a labeled pointer value to stderr.
 *
 * @param context Label identifying the call site.
 * @param ptr     Pointer to print (address and hex value).
 */
void debug_print_ptr(const char* context, void* ptr) {
    std::fprintf(stderr, "[PTR_DEBUG] %s: ptr = %p (0x%llx)\n",
                 context, ptr, (unsigned long long)(uintptr_t)ptr);
}

thread_local ad_tape_t* __ad_tape_stack[ESHKOL_ARENA_MAX_TAPE_DEPTH] = {nullptr};
thread_local uint64_t __ad_tape_depth = 0;

// ESH-0070: runtime forward-mode perturbation level (see codegen_context.h).
thread_local uint64_t __ad_pert_level = 0;

// ESH-0190 (P5): Taylor-tower differentiation context. __ad_tower_active is a
// depth counter (> 0 while a `derivative-n`/`taylor` tower pass is running); it
// is the fast gate that tells maybeJetLiftTapeOperand to freeze a reverse-tape
// AD node into a dual-tower (carrying its seed tangent) instead of letting the
// reverse tape swallow the tower. __ad_tower_order is the current innermost
// tower order, passed to eshkol_taylor_lift_ad_node as the lifted constant's
// order (a constant tower zero-extends, so best-effort order is sufficient).
// Codegen-only state (mirrors __ad_pert_level): written at the derivative-n
// call site, read in the lambda body — same module, so internal-linkage AOT
// globals stay consistent. Not thread-local: AD runs on the main thread and
// LLVM external globals link more portably as plain symbols (see note above).
uint64_t __ad_tower_active = 0;
uint64_t __ad_tower_order = 0;

thread_local void* __outer_ad_node_storage = nullptr;
thread_local void* __outer_ad_node_to_inner = nullptr;
thread_local void* __outer_grad_accumulator = nullptr;
thread_local void* __inner_var_node_ptr = nullptr;
thread_local uint64_t __gradient_x_degree = 0;

thread_local void* __outer_ad_node_stack[ESHKOL_ARENA_MAX_TAPE_DEPTH] = {nullptr};
thread_local uint64_t __outer_ad_node_depth = 0;

// ===== ESH-0093: mixed-mode AD (reverse tape over forward jets) =====
//
// A reverse-mode `gradient` computes each partial d/dtheta_i in its own pass:
// it rebuilds the tape with fresh AD variable nodes and only reads the ACTIVE
// node's gradient afterwards. Before calling the target function, the pass
// publishes that active variable node here. While a forward-mode derivative
// is live inside the pass (__ad_pert_level > 0), tape nodes that flow into
// scalar arithmetic are "jet-lifted" to dual numbers: value = node->value,
// and e2 = 1.0 iff the node IS the published seed (eshkol_ad_seed_flag).
// The forward 4-jet then carries the mixed e1e2 coefficient
// d(inner-derivative-result)/d(theta_i) to the derivative's return site,
// which records the result back onto the tape (eshkol_ad_mixed_record) as
//   result = const(a1 - a12*theta_i) + const(a12) * theta_i_node
// — an exact local linearization whose backward edge to theta_i is a12.
// Only existing node types (CONSTANT/MUL/ADD) are used, so backpropagation
// needs no new rules. With k tape-carried captures, no extra jet passes are
// needed: the outer gradient's per-component loop already runs one pass per
// theta_i, and each pass only requires the partial w.r.t. its own seed.
thread_local void* __ad_active_seed_node = nullptr;
/* While a nested reverse pass is active, retain the enclosing pass's seed so
 * forward jet lifting can still recognize the outer dependency.  The current
 * seed remains authoritative for the inner tape; seed_flag deliberately sees
 * both levels during the nested interval. */
thread_local void* __ad_seed_by_depth[ESHKOL_ARENA_MAX_TAPE_DEPTH] = {nullptr};


[[noreturn]] void eshkol_ad_refuse_perturbed_operand(const char* op) {
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
        "%s: a nested reverse-mode derivative cannot consume an outer reverse-mode value; "
        "differentiate the outer level with forward mode or restructure the computation",
        op ? op : "arithmetic");
    std::abort();
}

void eshkol_ad_state_capture(unsigned char* mode_active, uint64_t* tape_depth,
                             void** current_tape, void** seed_node,
                             uint64_t* mixed_record_count) {
    if (mode_active) *mode_active = __ad_mode_active ? 1u : 0u;
    if (tape_depth) *tape_depth = __ad_tape_depth;
    if (current_tape) *current_tape = (void*)__current_ad_tape;
    if (seed_node) *seed_node = __ad_active_seed_node;
    if (mixed_record_count) *mixed_record_count = __eshkol_ad_mixed_record_count;
}

void eshkol_ad_state_restore(unsigned char mode_active, uint64_t tape_depth,
                             void* current_tape, void* seed_node,
                             uint64_t mixed_record_count) {
    __ad_mode_active = (mode_active != 0);
    if (tape_depth <= ESHKOL_ARENA_MAX_TAPE_DEPTH) {
        for (uint64_t i = tape_depth;
             i < __ad_tape_depth && i < ESHKOL_ARENA_MAX_TAPE_DEPTH; ++i) {
            __ad_tape_stack[i] = nullptr;
        }
        __ad_tape_depth = tape_depth;
    }
    __current_ad_tape = (ad_tape_t*)current_tape;
    __ad_active_seed_node = seed_node;
    __eshkol_ad_mixed_record_count = mixed_record_count;
}

// ADR-0057: the tape of an outermost reverse pass that has armed the
// forward-column retry for its first primal. An inner reverse pass at a tensor
// point that meets this tape -- a reverse over reverse the tape cannot carry --
// defers (eshkol_ad_defer_to_forward_columns) instead of refusing, because the
// armed pass discards that primal and recomputes its derivative as forward
// columns, in which the inner pass is a level and answers exactly.
thread_local void* __ad_retry_tape = nullptr;

void* eshkol_ad_retry_arm(void* tape) {
    void* previous = __ad_retry_tape;
    __ad_retry_tape = tape;
    return previous;
}

int32_t eshkol_ad_retry_armed(void) {
    return (__ad_retry_tape && __ad_retry_tape == (void*)__current_ad_tape) ? 1 : 0;
}

void eshkol_ad_defer_to_forward_columns(void) {
    // The armed pass reads this counter after its first primal.
    __eshkol_ad_mixed_record_count++;
}

// Publish a new active seed node; returns the previous one so callers can
// save/restore around nested gradient passes.
void* eshkol_ad_seed_swap(void* node) {
    void* old = __ad_active_seed_node;
    if (__ad_tape_depth < ESHKOL_ARENA_MAX_TAPE_DEPTH)
        __ad_seed_by_depth[__ad_tape_depth] = old;
    __ad_active_seed_node = node;
    return old;
}

/* The tape/seed pair immediately outside the currently active nested pass.
 * These accessors keep code generation independent of the TLS layout while
 * allowing a forward inner gradient to publish its mixed result on the
 * enclosing reverse tape. */
void* eshkol_ad_outer_tape(void) {
    /* AOT's direct reverse route keeps the current tape live without using
     * the nested tape-depth stack; mode_active is the corresponding marker. */
    if (__ad_mode_active && __current_ad_tape) return __current_ad_tape;
    if (__ad_tape_depth == 1) return __current_ad_tape;
    if (__ad_tape_depth <= 1) return nullptr;
    return __ad_tape_stack[__ad_tape_depth - 1];
}

void* eshkol_ad_outer_seed(void) {
    if (__ad_mode_active && __current_ad_tape) return __ad_active_seed_node;
    if (__ad_tape_depth == 1) return __ad_active_seed_node;
    if (__ad_tape_depth == 0 || __ad_tape_depth >= ESHKOL_ARENA_MAX_TAPE_DEPTH)
        return nullptr;
    return __ad_seed_by_depth[__ad_tape_depth];
}

// 1.0 iff `node` is the active seed for the current gradient pass.
double eshkol_ad_seed_flag(void* node) {
    if (!node) return 0.0;
    if (node == __ad_active_seed_node) return 1.0;
    for (uint64_t d = 1; d < __ad_tape_depth &&
         d < ESHKOL_ARENA_MAX_TAPE_DEPTH; ++d) {
        if (node == __ad_seed_by_depth[d]) return 1.0;
    }
    return 0.0;
}

static bool ad_exact_number(const eshkol_tagged_value_t* value) {
    if (!value) return false;
    const uint8_t type = (uint8_t)(value->type & 0x0F);
    if (type == ESHKOL_VALUE_INT64) return true;
    if (type != ESHKOL_VALUE_HEAP_PTR || value->data.ptr_val == 0) return false;
    const eshkol_object_header_active_t* header = ESHKOL_GET_HEADER(
        (void*)(uintptr_t)value->data.ptr_val);
    return header && (header->subtype == HEAP_SUBTYPE_BIGNUM ||
                      header->subtype == HEAP_SUBTYPE_RATIONAL);
}

static double ad_number_to_double(const eshkol_tagged_value_t* value) {
    if (!value) return 0.0;
    const uint8_t type = (uint8_t)(value->type & 0x0F);
    if (type == ESHKOL_VALUE_DOUBLE) return value->data.double_val;
    if (type == ESHKOL_VALUE_INT64) return (double)value->data.int_val;
    if (type == ESHKOL_VALUE_HEAP_PTR && value->data.ptr_val) {
        const eshkol_object_header_active_t* header = ESHKOL_GET_HEADER(
            (void*)(uintptr_t)value->data.ptr_val);
        if (header && header->subtype == HEAP_SUBTYPE_RATIONAL)
            return eshkol_rational_to_double((void*)(uintptr_t)value->data.ptr_val);
        if (header && header->subtype == HEAP_SUBTYPE_BIGNUM)
            return eshkol_bignum_to_double(
                (eshkol_bignum_t*)(uintptr_t)value->data.ptr_val);
    }
    return 0.0;
}

static eshkol_tagged_value_t* ad_exact_copy(arena_t* arena,
                                             const eshkol_tagged_value_t* value) {
    if (!arena || !ad_exact_number(value)) return nullptr;
    auto* copy = static_cast<eshkol_tagged_value_t*>(
        arena_allocate_aligned(arena, sizeof(eshkol_tagged_value_t),
                               alignof(eshkol_tagged_value_t)));
    if (copy) *copy = *value;
    return copy;
}

static eshkol_tagged_value_t* ad_exact_binary(
    arena_t* arena, const eshkol_tagged_value_t* left,
    const eshkol_tagged_value_t* right, int op) {
    if (!ad_exact_number(left) || !ad_exact_number(right)) return nullptr;
    auto* result = static_cast<eshkol_tagged_value_t*>(
        arena_allocate_aligned(arena, sizeof(eshkol_tagged_value_t),
                               alignof(eshkol_tagged_value_t)));
    if (!result) return nullptr;
    eshkol_rational_binary_tagged_ptr(arena, left, right, op, result);
    return ad_exact_number(result) ? result : nullptr;
}

/* Sentinel marking "this node's exact gradient is UNAVAILABLE".
 *
 * The exact sidecar is a SECOND, sparse reverse sweep that runs after the
 * ordinary double sweep and, where it succeeds, supersedes it
 * (eshkol_ad_node_gradient_tagged prefers `exact_gradient`).  Superseding is
 * only sound when the exact sweep reproduced the WHOLE gradient of that node:
 * a node whose double gradient is the sum of several contributions but whose
 * exact_gradient carries only the subset the sidecar could follow would
 * silently return a partial derivative -- e.g. d/dx (x + x*x) came back as
 * 1 (the ADD edge alone) because the MUL edge has no exact operand payload to
 * follow.  Any edge the sidecar cannot traverse exactly therefore POISONS its
 * target: the node keeps no exact gradient at all and the readback falls back
 * to the double sweep, which is complete by construction. */
static eshkol_tagged_value_t ad_exact_poison_marker;
#define AD_EXACT_POISON (&ad_exact_poison_marker)

static void ad_exact_poison(ad_node_t* node) {
    if (!node) return;
    node->exact_gradient = AD_EXACT_POISON;
}

static void ad_exact_accumulate(arena_t* arena, ad_node_t* node,
                                const eshkol_tagged_value_t* amount) {
    if (!node) return;
    if (node->exact_gradient == AD_EXACT_POISON) return;
    /* An inexact (or missing) contribution cannot be represented in the
     * sidecar; dropping it would leave a partial sum behind. */
    if (!ad_exact_number(amount)) {
        ad_exact_poison(node);
        return;
    }
    if (!node->exact_gradient) {
        node->exact_gradient = ad_exact_copy(arena, amount);
        return;
    }
    node->exact_gradient = ad_exact_binary(arena, node->exact_gradient,
                                           amount, 0);
}

/* Propagate the exact sidecar of mixed Taylor/reverse nodes.  The ordinary
 * double sweep remains the fast path and continues to serve all legacy nodes;
 * this second sweep is deliberately sparse, following only edges whose local
 * exact payload is available.  In particular, an exact mixed linearisation
 * records its dseed in the coefficient node, so a MUL reaches the outer seed
 * without ever converting that bignum/rational to double. */
void eshkol_ad_exact_backward(void* tape_ptr, void* output_ptr) {
    auto* tape = static_cast<ad_tape_t*>(tape_ptr);
    auto* output = static_cast<ad_node_t*>(output_ptr);
    if (!tape || !output || !tape->nodes) return;
    arena_t* arena = tape->owner_arena;
    if (!arena) return;

    /* Clear every node this sweep can write to, INCLUDING the leaves.  A
     * variable/constant node is reachable as an input but is not itself on the
     * tape, so clearing only tape entries left a previous pass's exact
     * gradient on the very node `gradient` reads back. */
    for (size_t i = 0; i < tape->num_nodes; ++i) {
        ad_node_t* node = tape->nodes[i];
        if (!node) continue;
        node->exact_gradient = nullptr;
        if (node->input1) node->input1->exact_gradient = nullptr;
        if (node->input2) node->input2->exact_gradient = nullptr;
        if (node->input3) node->input3->exact_gradient = nullptr;
        if (node->input4) node->input4->exact_gradient = nullptr;
    }
    const eshkol_tagged_value_t one = eshkol_make_int64(1, true);
    output->exact_gradient = ad_exact_copy(arena, &one);

    for (size_t i = tape->num_nodes; i-- > 0;) {
        ad_node_t* node = tape->nodes[i];
        if (!node) continue;
        /* No exact gradient reached this node, or it reached it only in part:
         * the double sweep still pushes a contribution through every one of
         * its edges, so none of its inputs may keep an exact gradient. */
        if (!node->exact_gradient || node->exact_gradient == AD_EXACT_POISON) {
            ad_exact_poison(node->input1);
            ad_exact_poison(node->input2);
            ad_exact_poison(node->input3);
            ad_exact_poison(node->input4);
            continue;
        }
        const eshkol_tagged_value_t* gradient = node->exact_gradient;
        /* Multi-input tensor/bridge nodes have no exact rule here. */
        if (node->input3 || node->input4) {
            ad_exact_poison(node->input1);
            ad_exact_poison(node->input2);
            ad_exact_poison(node->input3);
            ad_exact_poison(node->input4);
            continue;
        }
        switch (node->type) {
        case AD_NODE_ADD:
            ad_exact_accumulate(arena, node->input1, gradient);
            ad_exact_accumulate(arena, node->input2, gradient);
            break;
        case AD_NODE_SUB: {
            ad_exact_accumulate(arena, node->input1, gradient);
            const eshkol_tagged_value_t zero = eshkol_make_int64(0, true);
            eshkol_tagged_value_t neg;
            eshkol_rational_binary_tagged_ptr(arena, &zero, gradient, 1, &neg);
            ad_exact_accumulate(arena, node->input2, &neg);
            break;
        }
        case AD_NODE_MUL:
            /* d(a*b)/da = b needs b's EXACT value; without it this edge is
             * inexact and its target must not keep a partial exact sum. */
            if (node->input2 && node->input2->exact_value)
                ad_exact_accumulate(arena, node->input1,
                                    ad_exact_binary(arena, gradient,
                                                    node->input2->exact_value, 2));
            else
                ad_exact_poison(node->input1);
            if (node->input1 && node->input1->exact_value)
                ad_exact_accumulate(arena, node->input2,
                                    ad_exact_binary(arena, gradient,
                                                    node->input1->exact_value, 2));
            else
                ad_exact_poison(node->input2);
            break;
        case AD_NODE_DIV:
            if (!node->input1 || !node->input2 ||
                !node->input1->exact_value || !node->input2->exact_value) {
                ad_exact_poison(node->input1);
                ad_exact_poison(node->input2);
                break;
            }
            {
                eshkol_tagged_value_t* left_amount = ad_exact_binary(
                    arena, gradient, node->input2->exact_value, 3);
                ad_exact_accumulate(arena, node->input1, left_amount);

                eshkol_tagged_value_t* denominator_sq = ad_exact_binary(
                    arena, node->input2->exact_value,
                    node->input2->exact_value, 2);
                eshkol_tagged_value_t* ratio = ad_exact_binary(
                    arena, node->input1->exact_value, denominator_sq, 3);
                const eshkol_tagged_value_t zero = eshkol_make_int64(0, true);
                eshkol_tagged_value_t neg;
                if (ratio) {
                    eshkol_rational_binary_tagged_ptr(arena, &zero, ratio, 1, &neg);
                    ad_exact_accumulate(arena, node->input2,
                        ad_exact_binary(arena, gradient, &neg, 2));
                } else {
                    ad_exact_poison(node->input2);
                }
            }
            break;
        default:
            /* Every other operator (sin/cos/exp/pow/tensor/bridge nodes ...)
             * has no exact rule here.  The double sweep handles them; leaving
             * their inputs with an exact gradient accumulated elsewhere would
             * shadow that complete answer with a partial one. */
            ad_exact_poison(node->input1);
            ad_exact_poison(node->input2);
            break;
        }
    }

    /* Poison is an internal marker, never an answer. */
    for (size_t i = 0; i < tape->num_nodes; ++i) {
        ad_node_t* node = tape->nodes[i];
        if (!node) continue;
        if (node->exact_gradient == AD_EXACT_POISON) node->exact_gradient = nullptr;
        if (node->input1 && node->input1->exact_gradient == AD_EXACT_POISON)
            node->input1->exact_gradient = nullptr;
        if (node->input2 && node->input2->exact_gradient == AD_EXACT_POISON)
            node->input2->exact_gradient = nullptr;
        if (node->input3 && node->input3->exact_gradient == AD_EXACT_POISON)
            node->input3->exact_gradient = nullptr;
        if (node->input4 && node->input4->exact_gradient == AD_EXACT_POISON)
            node->input4->exact_gradient = nullptr;
    }
}

void eshkol_ad_node_gradient_tagged(void* arena_ptr, void* node_ptr,
                                    eshkol_tagged_value_t* out) {
    if (!out) return;
    auto* node = static_cast<ad_node_t*>(node_ptr);
    if (node && node->exact_gradient) {
        *out = *node->exact_gradient;
        return;
    }
    *out = eshkol_make_double(node ? node->gradient : 0.0);
    (void)arena_ptr;
}

void eshkol_ad_node_set_exact_value(void* arena_ptr, void* node_ptr,
                                    const eshkol_tagged_value_t* value) {
    auto* node = static_cast<ad_node_t*>(node_ptr);
    if (!node || !value || !ad_exact_number(value)) return;
    node->exact_value = ad_exact_copy(static_cast<arena_t*>(arena_ptr), value);
}

// Record an inner forward-mode derivative result on the active reverse tape.
//   value : the derivative's value (a1, the e1 coefficient)
//   dseed : d(value)/d(seed) (a12, the mixed e1e2 coefficient)
// Returns the AD node to use as the result, or NULL when there is nothing to
// record (no tape, no seed, or no dependency) — the caller then returns the
// plain scalar as before.
void* eshkol_ad_mixed_record(void* arena_v, void* tape_v, double value, double dseed) {
    if (!arena_v || !tape_v) return nullptr;
    // A forward-mode derivative returned while a reverse tape is live: this
    // pass is reverse-over-forward. Mark it before every early-out (no seed
    // published, no dependency) so a reverse pass's snapshot delta detects it
    // even when this component's partial happens to be zero; the reverse pass
    // then takes its gradient as forward columns (ADR-0057) or per-component
    // replay.
    __eshkol_ad_mixed_record_count++;
    ad_node_t* seed = (ad_node_t*)__ad_active_seed_node;
    if (!seed) return nullptr;
    if (dseed == 0.0) return nullptr;  // no dependency on this pass's variable

    ad_tape_t* tape = (ad_tape_t*)tape_v;
    /* Mixed nodes are retained by this tape after the current lexical region
     * may have popped. Allocate the entire linearisation in the tape owner's
     * arena, never in the currently-active region passed by codegen. */
    arena_t* arena = tape->owner_arena
        ? tape->owner_arena : (arena_t*)arena_v;

    ad_node_t* coeff  = arena_allocate_ad_node_with_header(arena);
    ad_node_t* scaled = arena_allocate_ad_node_with_header(arena);
    ad_node_t* offset = arena_allocate_ad_node_with_header(arena);
    ad_node_t* result = arena_allocate_ad_node_with_header(arena);
    if (!coeff || !scaled || !offset || !result) return nullptr;

    coeff->type = AD_NODE_CONSTANT;
    coeff->value = dseed;

    scaled->type = AD_NODE_MUL;          // backward: seed.grad += grad * dseed
    scaled->value = dseed * seed->value;
    scaled->input1 = seed;
    scaled->input2 = coeff;

    offset->type = AD_NODE_CONSTANT;
    offset->value = value - dseed * seed->value;

    result->type = AD_NODE_ADD;          // value = a1 exactly
    result->value = value;
    result->input1 = scaled;
    result->input2 = offset;

    // Topological order for the reverse traversal: result last.
    arena_tape_add_node(tape, coeff);
    arena_tape_add_node(tape, offset);
    arena_tape_add_node(tape, scaled);
    arena_tape_add_node(tape, result);
    return result;
}

// ADR-0057: record an inner pass's exact local linearisation against several
// tape nodes of the active (enclosing) reverse tape:
//
//     result = value + sum_k partials[k] * (nodes[k] - nodes[k]->value)
//
// built from MUL/ADD/CONSTANT nodes, so the enclosing backward pass propagates
// result.grad * partials[k] into nodes[k] and from there through whatever
// computed it. Unlike eshkol_ad_mixed_record this does not depend on which
// variable the enclosing pass is seeding: every edge is to the component
// itself. Returns the result node, or NULL when there is no tape or every
// partial is 0 (the result does not depend on the enclosing pass) -- the
// caller then returns the plain value.
void* eshkol_ad_linear_record(void* arena_v, void* tape_v, double value,
                              void* const* nodes, const double* partials,
                              int64_t count) {
    if (!arena_v || !tape_v || !nodes || !partials || count <= 0) return nullptr;
    int64_t live = 0;
    for (int64_t k = 0; k < count; ++k)
        if (nodes[k] && partials[k] != 0.0) ++live;
    if (live == 0) return nullptr;

    ad_tape_t* tape = (ad_tape_t*)tape_v;
    /* Retained by this tape after the current lexical region may have popped
     * (see eshkol_ad_mixed_record). */
    arena_t* arena = tape->owner_arena
        ? tape->owner_arena : (arena_t*)arena_v;

    ad_node_t* sum = nullptr;
    double base = value;
    for (int64_t k = 0; k < count; ++k) {
        ad_node_t* x = (ad_node_t*)nodes[k];
        const double h = partials[k];
        if (!x || h == 0.0) continue;
        ad_node_t* coeff  = arena_allocate_ad_node_with_header(arena);
        ad_node_t* scaled = arena_allocate_ad_node_with_header(arena);
        if (!coeff || !scaled) return nullptr;
        coeff->type = AD_NODE_CONSTANT;
        coeff->value = h;
        scaled->type = AD_NODE_MUL;          // backward: x.grad += grad * h
        scaled->value = h * x->value;
        scaled->input1 = x;
        scaled->input2 = coeff;
        arena_tape_add_node(tape, coeff);
        arena_tape_add_node(tape, scaled);
        base -= h * x->value;
        if (!sum) {
            sum = scaled;
        } else {
            ad_node_t* acc = arena_allocate_ad_node_with_header(arena);
            if (!acc) return nullptr;
            acc->type = AD_NODE_ADD;
            acc->value = sum->value + scaled->value;
            acc->input1 = sum;
            acc->input2 = scaled;
            arena_tape_add_node(tape, acc);
            sum = acc;
        }
    }
    ad_node_t* offset = arena_allocate_ad_node_with_header(arena);
    ad_node_t* result = arena_allocate_ad_node_with_header(arena);
    if (!offset || !result) return nullptr;
    offset->type = AD_NODE_CONSTANT;
    offset->value = base;
    result->type = AD_NODE_ADD;              // value = `value` exactly
    result->value = value;
    result->input1 = sum;
    result->input2 = offset;
    // Topological order for the reverse traversal: result last.
    arena_tape_add_node(tape, offset);
    arena_tape_add_node(tape, result);
    return result;
}

/* Tagged entry point for exact reverse-over-Taylor linearisation. */
void* eshkol_ad_mixed_record_tagged(
    void* arena_v, void* tape_v, const eshkol_tagged_value_t* value_tv,
    const eshkol_tagged_value_t* dseed_tv) {
    if (!value_tv || !dseed_tv) return nullptr;
    /* The sidecar slot is tape-owned; promote any region-resident exact
     * numeric payload before copying the tag into that surviving slot. */
    eshkol_tagged_value_t value_home = region_escape_tagged_value(*value_tv);
    eshkol_tagged_value_t dseed_home = region_escape_tagged_value(*dseed_tv);
    const double value = ad_number_to_double(&value_home);
    const double dseed = ad_number_to_double(&dseed_home);
    void* result = eshkol_ad_mixed_record(arena_v, tape_v, value, dseed);
    if (!result) return nullptr;
    auto* node = static_cast<ad_node_t*>(result);
    if (ad_exact_number(&dseed_home)) {
        auto* tape = static_cast<ad_tape_t*>(tape_v);
        arena_t* arena = tape && tape->owner_arena
            ? tape->owner_arena : static_cast<arena_t*>(arena_v);
        node->exact_value = ad_exact_copy(arena, &value_home);
        if (node->input1 && node->input2) {
            auto* scaled = node->input1;
            auto* coeff = scaled->input2;
            if (coeff) coeff->exact_value = ad_exact_copy(arena, &dseed_home);
        }
    }
    return result;
}

/**
 * @brief Run an externally supplied vector-Jacobian product for AD_NODE_CUSTOM.
 *
 * The callback contract intentionally returns unscaled local partials
 * `dy/dx_i`; this helper owns the universal reverse-mode rule and performs
 * `input_i->gradient += node->gradient * dy/dx_i`.  Keeping the upstream
 * multiplication here makes one custom primitive compose exactly like every
 * built-in scalar node, including when several downstream paths meet at it.
 */
void eshkol_ad_node_custom_backward(void* node_ptr) {
    ad_node_t* node = static_cast<ad_node_t*>(node_ptr);
    if (!node || !node->saved_tensors || node->num_saved == 0) return;

    eshkol_custom_vjp_t* vjp =
        static_cast<eshkol_custom_vjp_t*>(node->saved_tensors[0]);
    if (!vjp || !vjp->backward || !vjp->inputs || vjp->n <= 0) return;

    const int n = vjp->n;
    double stack_grads[64];
    double* local_grads = stack_grads;
    if (n > static_cast<int>(sizeof(stack_grads) / sizeof(stack_grads[0]))) {
        const size_t count = static_cast<size_t>(n);
        if (count > std::numeric_limits<size_t>::max() / sizeof(double)) return;
        arena_t* arena = eshkol_current_arena();
        local_grads = static_cast<double*>(
            arena_allocate_aligned(arena, count * sizeof(double), alignof(double)));
        if (!local_grads) return;
    }

    const double upstream = node->gradient;
    vjp->backward(vjp->ctx, upstream, local_grads, n);
    for (int i = 0; i < n; ++i) {
        ad_node_t* input = vjp->inputs[i];
        if (input) {
            input->gradient += upstream * local_grads[i];
        }
    }
}

/**
 * @brief Allocates and zero-initializes a single forward-mode dual number.
 *
 * A dual number carries the complete eight-field mixed-mode jet for
 * forward-mode automatic differentiation. The first two fields are the
 * ordinary value/tangent pair; all eight fields are allocated because the
 * runtime tag has no width discriminator.
 *
 * @param arena Arena to allocate from; must be non-null.
 * @return      Newly allocated dual number, or nullptr on failure/null arena.
 */
eshkol_dual_number_t* arena_allocate_dual_number(arena_t* arena) {
    if (!arena) {
        eshkol_error("Cannot allocate dual number: null arena");
        return nullptr;
    }

    eshkol_dual_number_t* dual = (eshkol_dual_number_t*)
        arena_allocate_aligned(arena,
                               eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_DUAL_JET),
                               8);

    if (dual) {
        std::memset(dual, 0, eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_DUAL_JET));
    }

    return dual;
}

/**
 * @brief Allocates and zero-initializes a contiguous array of dual numbers.
 *
 * Used for forward-mode AD over batches/vectors: each element is initialized
 * to value = 0.0, derivative = 0.0.
 *
 * @param arena Arena to allocate from; must be non-null.
 * @param count Number of dual numbers to allocate; must be non-zero.
 * @return      Pointer to the first element of the array, or nullptr on failure.
 */
eshkol_dual_number_t* arena_allocate_dual_batch(arena_t* arena, size_t count) {
    if (!arena || count == 0) {
        eshkol_error("Invalid parameters for batch dual number allocation");
        return nullptr;
    }

    size_t total_size = eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_DUAL_JET) * count;
    eshkol_dual_number_t* duals = (eshkol_dual_number_t*)
        arena_allocate_aligned(arena, total_size, 8);

    if (duals) {
        std::memset(duals, 0, total_size);
    }

    return duals;
}

/**
 * @brief Allocates and default-initializes a single reverse-mode AD tape node.
 *
 * The node is allocated from `arena` as a plain (headerless) ad_node_t and
 * reset to an AD_NODE_CONSTANT with value/gradient 0.0, no parent/extra
 * inputs, and no saved-tensor/shape data. Unlike
 * arena_allocate_ad_node_with_header(), this allocation carries no
 * eshkol_object_header_t, so it is not usable directly as a heap-tagged
 * callable value.
 *
 * @param arena Arena to allocate from; must be non-null.
 * @return      Newly initialized node, or nullptr on failure.
 */
/**
 * @brief Is @p bits, reinterpreted as an address, a live AD tape node?
 *
 * A tensor's element slot is 64 bits holding EITHER an f64 bit pattern or a
 * pointer to the tape node standing in for that element, and the two ranges
 * overlap: every SUBNORMAL double has a zero IEEE-754 exponent field and a
 * bit pattern below the user-space pointer ceiling, so it is indistinguishable
 * from an arena address by inspection alone. Codegen used to resolve the
 * ambiguity by dereferencing the candidate and checking the node's op-type tag
 * — which faults precisely when the candidate is not a pointer. A tensor
 * element of 1e-309 (bits 0x0000b8157268fdaf) therefore SIGSEGV'd at its own
 * value.
 *
 * This establishes ARENA RESIDENCY FIRST, so the candidate is only ever
 * dereferenced once the arena confirms it owns that address; only then is the
 * op-type tag read. A subnormal double's bit pattern is not arena-resident, so
 * it is rejected without a single load through it.
 *
 * @param arena       Arena the tape nodes are allocated from.
 * @param bits        Candidate element bit pattern.
 * @param expect_type Required ad_node_type value, or a negative value to accept
 *                    any plausible tag (0..63).
 * @return 1 if @p bits is a live node in @p arena matching @p expect_type, else 0.
 */
/* Residency-then-tag test against ONE arena. Never dereferences a candidate the
 * arena does not own (see eshkol_ad_node_probe's contract above). */
static int ad_node_resident_in(const arena_t* arena, uint64_t bits, int32_t expect_type) {
    if (!arena) return 0;
    /* A node allocated with an object header has that header 8 bytes below the
     * payload, so require room for both before touching anything. */
    const void* candidate = (const void*)(uintptr_t)bits;
    if (!arena_contains(arena, candidate)) return 0;
    /* Both the first and last byte of the tag resident implies they are in the
     * same block (blocks are disjoint contiguous ranges), so the read is
     * in-bounds rather than merely starting in bounds. */
    if (!arena_contains(arena, (const void*)((uintptr_t)bits + sizeof(int32_t) - 1))) return 0;
    const ad_node_t* node = (const ad_node_t*)candidate;
    const int32_t type = (int32_t)node->type;
    /* The registry is the bound. A literal here was a second copy of the
     * node-type count that stopped at 63 while the registry grew to 96, so a
     * resident node of a newer type read as a double bit pattern. */
    if (type < 0 || type >= (int32_t)AD_NODE_TYPE_COUNT) return 0;
    return (expect_type < 0 || type == expect_type) ? 1 : 0;
}

int eshkol_ad_node_probe(const arena_t* arena, uint64_t bits, int32_t expect_type) {
    if (bits == 0) return 0;
    /* Probe the arena the recording tape's nodes actually live in FIRST (see
     * eshkol_ad_home_arena): while a nursery/region is active, the caller's
     * "current arena" is that nursery, but a tape-retained node is deliberately
     * allocated OUTSIDE it. Probing only the caller's arena there would classify
     * a live node pointer as an f64 bit pattern and silently drop the whole
     * subgraph's gradient. Both candidates are residency-verified before any
     * load, so checking two arenas is no weaker than checking one. */
    const arena_t* home = eshkol_ad_home_arena((arena_t*)arena);
    if (ad_node_resident_in(home, bits, expect_type)) return 1;
    if (home != arena && ad_node_resident_in(arena, bits, expect_type)) return 1;
    /* A tape's nodes live in a CHILD arena created by arena_allocate_tape and
     * registered on its parent (arena_register_tape_child).  Resolving the
     * home arena through `__current_ad_tape` therefore stops finding them the
     * moment that tape's context is POPPED -- which every gradient pass does
     * immediately after calling the differentiated closure, before it
     * classifies the returned value.  A live element node then reads back as a
     * plain f64 bit pattern and the whole subgraph's gradient is dropped in
     * silence (the wrapped whole-point identity loss returned 0 instead of 1).
     *
     * The registration list is exactly the set of LIVE tapes owned by this
     * arena: arena_tape_release unregisters the child before destroying it, so
     * a hit here is a node of a tape that still exists.  Walking it keeps the
     * probe's residency-first contract -- nothing is dereferenced until an
     * arena confirms it owns the address. */
    for (const arena_t* parent : {arena, home}) {
        if (!parent) continue;
        for (const arena_t* child = parent->first_tape_child; child;
             child = child->next_tape_sibling) {
            if (child == home || child == arena) continue;
            if (ad_node_resident_in(child, bits, expect_type)) return 1;
        }
        if (home == arena) break;
    }
    return 0;
}

/**
 * @brief The arena a tape-retained AD node must be allocated from.
 *
 * INVARIANT (the tape-lifetime rule): an object the AD tape holds a pointer to
 * lives exactly as long as the tape. `arena_tape_add_node` is a store into
 * persistent state — the tape header and its `nodes` array, which live in
 * `tape->owner_arena` — so a node allocated from a shorter-lived arena is a
 * lifetime error AT THE POINT OF ALLOCATION, not something a later barrier can
 * repair. #341 established this rule for the tape's pointer ARRAY (it grows from
 * `owner_arena`); this closes the other half of it for the NODES.
 *
 * Concretely: ESH-0214e runs an escape-analysed loop body inside a nursery
 * region and `arena_reset()`s that nursery at every TCO back edge. AD nodes
 * created in the body were allocated from the nursery (generated code reads
 * `__global_arena`, which region entry points at the nursery arena) while the
 * tape recording them lived outside it. The tape append is not one of the six
 * barriered mutation channels ESH-0214e's soundness argument enumerates, so
 * nothing promoted those nodes out; the reset then recycled them and the next
 * iteration reallocated at the same bump-pointer addresses. Every earlier node's
 * `input1`/`input2` therefore resolved to the LAST iteration's subgraph, and a
 * reverse sweep returned that iteration's row for every output component —
 * silently, with correct primal values (a node's `value` is copied inline).
 *
 * Resolving through the recording tape keeps ESH-0214e's reclamation intact for
 * the case it was built for: a `gradient` call made INSIDE the loop body creates
 * its tape in the nursery too, so `owner_arena` IS the nursery and the whole
 * differentiation is still reclaimed at the back edge.
 *
 * @param fallback The caller's current allocation arena, used when no tape is
 *                 recording (forward-mode / non-AD allocation).
 * @return `__current_ad_tape->owner_arena` when a tape is recording, else @p fallback.
 */
arena_t* eshkol_ad_home_arena(arena_t* fallback) {
    const ad_tape_t* tape = __current_ad_tape;
    if (tape && tape->owner_arena) return tape->owner_arena;
    return fallback;
}

/*
 * A dense tensor AD node, seen as a tensor of scalar nodes (ADR-0023).
 *
 * The dense reverse path (ADR-0002 Position A) publishes its result as ONE
 * CALLABLE node whose tensor_value is an f64 buffer. Every tensor operator
 * that has no dense rule of its own reads its operand through
 * eshkol_tensor_operand_checked and then, in AD mode, treats each element slot
 * as "a double or a scalar node pointer". This function is the bridge between
 * the two representations: it returns a tensor of the dense node's shape whose
 * element i is an AD_NODE_DENSE_ELEM node projecting element i of the dense
 * node, appended to the recording tape in order. The scalarising operator
 * then works unchanged, and the reverse sweep scatters each element's adjoint
 * back into the dense node's tensor_gradient, exactly, with no arithmetic.
 *
 * With no tape recording (the node is being read after differentiation) the
 * tensor holds the plain f64 bit patterns: the value, and nothing to record.
 *
 * Returns NULL only for a node without a shape, which the caller reports.
 */
extern "C" void* eshkol_ad_dense_node_elements(void* dense_node_v) {
    ad_node_t* dense = (ad_node_t*)dense_node_v;
    if (!dense || !dense->tensor_value || !dense->shape || dense->ndim == 0) return nullptr;
    int64_t total = 1;
    for (size_t d = 0; d < dense->ndim; d++) {
        if (dense->shape[d] <= 0 || (uint64_t)total > (uint64_t)INT64_MAX / (uint64_t)dense->shape[d]) return nullptr;
        total *= dense->shape[d];
    }
    arena_t* arena = get_global_arena();
    eshkol_tensor_t* t = arena_allocate_tensor_full(arena, (uint64_t)dense->ndim, (uint64_t)total);
    if (!t || !t->dimensions || !t->elements) return nullptr;
    for (size_t d = 0; d < dense->ndim; d++) t->dimensions[d] = (uint64_t)dense->shape[d];

    const double* values = (const double*)dense->tensor_value;
    ad_tape_t* tape = __current_ad_tape;
    if (!tape) {
        std::memcpy(t->elements, values, (size_t)total * sizeof(double));
        return t;
    }
    arena_t* home = eshkol_ad_home_arena(arena);
    for (int64_t i = 0; i < total; i++) {
        ad_node_t* elem = arena_allocate_ad_node_with_header(home);
        double* one = (double*)arena_allocate_aligned(home, sizeof(double), 8);
        int64_t* shape1 = (int64_t*)arena_allocate_aligned(home, sizeof(int64_t), 8);
        if (!elem || !one || !shape1) return nullptr;
        *one = values[i];
        *shape1 = 1;
        elem->type = AD_NODE_DENSE_ELEM;
        elem->value = values[i];
        elem->input1 = dense;
        elem->tensor_value = one;
        elem->shape = shape1;
        elem->ndim = 1;
        ((int64_t*)&elem->params)[0] = i;
        arena_tape_add_node(tape, elem);
        t->elements[i] = (int64_t)(intptr_t)elem;
    }
    return t;
}

extern "C" int64_t* eshkol_ad_copy_shape_to_home(
    const int64_t* shape, int64_t ndim) {
    if (!shape || ndim <= 0 || (uint64_t)ndim > SIZE_MAX / sizeof(int64_t)) return nullptr;
    arena_t* arena = eshkol_ad_home_arena(get_global_arena());
    if (!arena) return nullptr;
    int64_t* copy = (int64_t*)arena_allocate_aligned(
        arena, (size_t)ndim * sizeof(int64_t), 8);
    if (!copy) return nullptr;
    std::memcpy(copy, shape, (size_t)ndim * sizeof(int64_t));
    return copy;
}

ad_node_t* arena_allocate_ad_node(arena_t* arena) {
    /* Tape-lifetime rule: a tape-retained node never lives in a shorter-lived
     * arena than the tape (see eshkol_ad_home_arena). */
    arena = eshkol_ad_home_arena(arena);
    if (!arena) {
        eshkol_error("Cannot allocate AD node: null arena");
        return nullptr;
    }

    ad_node_t* node = (ad_node_t*)
        arena_allocate_aligned(arena, sizeof(ad_node_t), 8);

    if (node) {
        node->type = AD_NODE_CONSTANT;
        node->value = 0.0;
        node->gradient = 0.0;
        node->input1 = nullptr;
        node->input2 = nullptr;
        node->id = 0;
        node->tensor_value = nullptr;
        node->tensor_gradient = nullptr;
        node->input3 = nullptr;
        node->input4 = nullptr;
        node->saved_tensors = nullptr;
        node->num_saved = 0;
        std::memset(&node->params, 0, sizeof(node->params));
        node->shape = nullptr;
        node->ndim = 0;
        node->exact_value = nullptr;
        node->exact_gradient = nullptr;
    }

    return node;
}

/**
 * @brief Allocates a reverse-mode AD tape node prefixed with an object header.
 *
 * Reserves space for an eshkol_object_header_t immediately followed by the
 * ad_node_t payload (8-byte aligned total size), tags the header's subtype
 * as CALLABLE_SUBTYPE_AD_NODE, and default-initializes the node fields
 * (type = AD_NODE_CONSTANT, value/gradient = 0.0, no inputs/tensors/shape).
 * The returned pointer addresses the payload, not the header. This is the
 * form needed wherever an AD node must also be a tagged/callable heap value
 * (e.g. the tape entries created by eshkol_ad_mixed_record()).
 *
 * @param arena Arena to allocate from; must be non-null.
 * @return      Pointer to the node payload (past the header), or nullptr on failure.
 */
ad_node_t* arena_allocate_ad_node_with_header(arena_t* arena) {
    /* Tape-lifetime rule: a tape-retained node never lives in a shorter-lived
     * arena than the tape (see eshkol_ad_home_arena). */
    arena = eshkol_ad_home_arena(arena);
    if (!arena) {
        eshkol_error("Cannot allocate AD node with header: null arena");
        return nullptr;
    }

    size_t data_size = sizeof(ad_node_t);
    size_t total = ESHKOL_OBJECT_HEADER_SIZE + data_size;
    total = (total + ESHKOL_OBJECT_PAYLOAD_ALIGN - 1) & ~((size_t)ESHKOL_OBJECT_PAYLOAD_ALIGN - 1);

    uint8_t* mem = (uint8_t*)arena_allocate_aligned(arena, total, ESHKOL_OBJECT_PAYLOAD_ALIGN);
    if (!mem) {
        eshkol_error("Failed to allocate AD node with header");
        return nullptr;
    }

    eshkol_stamp_callable_header(mem, CALLABLE_SUBTYPE_AD_NODE, 0, (uint32_t)data_size);

    ad_node_t* node = (ad_node_t*)(mem + ESHKOL_OBJECT_HEADER_SIZE);
    node->type = AD_NODE_CONSTANT;
    node->value = 0.0;
    node->gradient = 0.0;
    node->input1 = nullptr;
    node->input2 = nullptr;
    node->id = 0;
    node->tensor_value = nullptr;
    node->tensor_gradient = nullptr;
    node->input3 = nullptr;
    node->input4 = nullptr;
    node->saved_tensors = nullptr;
    node->num_saved = 0;
    std::memset(&node->params, 0, sizeof(node->params));
    node->shape = nullptr;
    node->ndim = 0;
    node->exact_value = nullptr;
    node->exact_gradient = nullptr;

    return node;
}

/**
 * @brief Allocates and default-initializes a contiguous array of headerless AD nodes.
 *
 * Each element is reset to AD_NODE_CONSTANT with value/gradient 0.0 and no
 * inputs/tensors/shape, mirroring arena_allocate_ad_node() but for a batch.
 *
 * @param arena Arena to allocate from; must be non-null.
 * @param count Number of nodes to allocate; must be non-zero.
 * @return      Pointer to the first element of the array, or nullptr on failure.
 */
ad_node_t* arena_allocate_ad_batch(arena_t* arena, size_t count) {
    /* Tape-lifetime rule: a tape-retained node never lives in a shorter-lived
     * arena than the tape (see eshkol_ad_home_arena). */
    arena = eshkol_ad_home_arena(arena);
    if (!arena || count == 0) {
        eshkol_error("Invalid parameters for batch AD node allocation");
        return nullptr;
    }

    size_t total_size = sizeof(ad_node_t) * count;
    ad_node_t* nodes = (ad_node_t*)
        arena_allocate_aligned(arena, total_size, 8);

    if (nodes) {
        for (size_t i = 0; i < count; i++) {
            nodes[i].type = AD_NODE_CONSTANT;
            nodes[i].value = 0.0;
            nodes[i].gradient = 0.0;
            nodes[i].input1 = nullptr;
            nodes[i].input2 = nullptr;
            nodes[i].id = 0;
            nodes[i].tensor_value = nullptr;
            nodes[i].tensor_gradient = nullptr;
            nodes[i].input3 = nullptr;
            nodes[i].input4 = nullptr;
            nodes[i].saved_tensors = nullptr;
            nodes[i].num_saved = 0;
            std::memset(&nodes[i].params, 0, sizeof(nodes[i].params));
            nodes[i].shape = nullptr;
            nodes[i].ndim = 0;
            nodes[i].exact_value = nullptr;
            nodes[i].exact_gradient = nullptr;
        }
    }

    return nodes;
}

/**
 * @brief Allocates and initializes an empty reverse-mode AD tape.
 *
 * Allocates a dedicated tape child arena, then places the ad_tape_t header
 * plus a nodes array sized to `initial_capacity` (0 is treated as 64) in it.
 * The caller's `arena` is retained only as the child lifetime parent. The tape starts
 * with zero recorded nodes and no variable list; nodes are appended later
 * via arena_tape_add_node() as operations are recorded.
 *
 * @param arena             Parent arena for the tape child; must be non-null.
 * @param initial_capacity  Initial nodes-array capacity; 0 is treated as 64.
 * @return                  Newly allocated empty tape, or nullptr on failure.
 */
ad_tape_t* arena_allocate_tape(arena_t* arena, size_t initial_capacity) {
    if (!arena) {
        eshkol_error("Cannot allocate tape: null arena");
        return nullptr;
    }

    if (initial_capacity == 0) {
        initial_capacity = 64;
    }

    // Tape storage must never share the caller's bump interval: the
    // differentiated function is allowed to allocate values that escape into
    // globals, closures, or continuations. Releasing a child arena therefore
    // cannot rewind any of those user-visible allocations.
    arena_t* tape_arena = arena_create(64 * 1024);
    if (!tape_arena) {
        eshkol_error("Failed to create tape sub-arena");
        return nullptr;
    }
    arena_register_tape_child(arena, tape_arena);

    ad_tape_t* tape = (ad_tape_t*)
        arena_allocate_aligned(tape_arena, sizeof(ad_tape_t), 8);

    if (!tape) {
        eshkol_error("Failed to allocate tape structure");
        arena_destroy(tape_arena);
        return nullptr;
    }

    size_t nodes_size = sizeof(ad_node_t*) * initial_capacity;
    tape->nodes = (ad_node_t**)arena_allocate_aligned(tape_arena, nodes_size, 8);

    if (!tape->nodes) {
        eshkol_error("Failed to allocate tape nodes array");
        arena_destroy(tape_arena);
        return nullptr;
    }

    tape->num_nodes = 0;
    tape->capacity = initial_capacity;
    tape->variables = nullptr;
    tape->num_variables = 0;
    tape->owner_arena = tape_arena;
    tape->parent_arena = arena;
    tape->allocation_scope = nullptr;
    tape->backward_active = false;

    __eshkol_ad_counters.tape_allocations++;
    return tape;
}

/**
 * @brief Register a gradient pass's input variable nodes on the tape.
 *
 * Populates ad_tape_t::variables / num_variables (previously declared-but-dead)
 * so a single reverse sweep can hand back every input's gradient without
 * replaying the loss per component. `vars` is borrowed (arena-owned by the
 * caller for the tape's lifetime); no copy is made.
 */
void arena_tape_set_variables(ad_tape_t* tape, ad_node_t** vars, size_t n) {
    if (!tape) {
        eshkol_error("Cannot set tape variables: null tape");
        return;
    }
    tape->variables = vars;
    tape->num_variables = n;
}

extern "C" void arena_tape_zero_gradients(ad_tape_t* tape) {
    if (!tape) {
        eshkol_error("Cannot zero gradients on a null tape");
        return;
    }

    for (size_t i = 0; i < tape->num_nodes; ++i) {
        ad_node_t* node = tape->nodes ? tape->nodes[i] : nullptr;
        if (!node) continue;
        node->gradient = 0.0;
        if (!node->tensor_gradient || !node->shape || node->ndim == 0) continue;

        size_t elements = 1;
        bool valid_shape = true;
        for (size_t d = 0; d < node->ndim; ++d) {
            if (node->shape[d] < 0 ||
                static_cast<size_t>(node->shape[d]) >
                    std::numeric_limits<size_t>::max() / elements) {
                valid_shape = false;
                break;
            }
            elements *= static_cast<size_t>(node->shape[d]);
        }
        if (valid_shape) std::memset(node->tensor_gradient, 0, elements * sizeof(double));
    }
}

extern "C" int eshkol_value_and_grad(void* context, ad_tape_t* tape,
                                      eshkol_ad_forward_callback forward,
                                      eshkol_ad_backward_callback backward,
                                      double* value, double* gradients,
                                      size_t gradient_count) {
    if (!tape || !forward || !backward || !value ||
        (gradient_count != 0 && !gradients)) {
        return 0;
    }
    arena_tape_zero_gradients(tape);
    ad_node_t* output = nullptr;
    if (!forward(context, tape, &output) || !output) return 0;
    __eshkol_ad_counters.primal_calls++;
    if (!backward(context, tape, output)) return 0;
    __eshkol_ad_counters.reverse_passes++;
    *value = output->value;
    const size_t available = tape->num_variables < gradient_count
        ? tape->num_variables : gradient_count;
    for (size_t i = 0; i < available; ++i) {
        gradients[i] = tape->variables[i] ? tape->variables[i]->gradient : 0.0;
    }
    for (size_t i = available; i < gradient_count; ++i) gradients[i] = 0.0;
    return 1;
}

/**
 * @brief Appends a node to the tape's evaluation-order node list.
 *
 * Records `node` as the next entry in `tape`, growing the backing array
 * (doubling capacity, minimum 128) from the tape's dedicated child arena.
 * Legacy tapes with no recorded owner fall back to the shared REPL arena.
 * Keeping the pointer array and recorded nodes in the child makes release
 * tape-local and keeps the parent arena's user-visible allocations intact.
 * If the tape is full and no arena is available, or growth fails, the append is
 * silently dropped after logging an error. Nodes must be added in the order
 * they should be visited during the reverse (backward) pass, since the tape is
 * walked in this recorded order to propagate gradients.
 *
 * @param tape Tape to append to; no-op (with error log) if null.
 * @param node Node to append; no-op (with error log) if null.
 */
void arena_tape_add_node(ad_tape_t* tape, ad_node_t* node) {
    if (!tape || !node) {
        eshkol_error("Cannot add node to tape: null parameter");
        return;
    }

    if (tape->num_nodes >= tape->capacity) {
        // Grow in the tape child. Fall back to the shared arena only for a
        // legacy tape that predates the owner_arena field.
        arena_t* arena = tape->owner_arena ? tape->owner_arena
                                           : __repl_shared_arena.load();
        if (!arena) {
            eshkol_error("Tape capacity exceeded and no arena available for growth: %zu/%zu",
                         tape->num_nodes, tape->capacity);
            return;
        }

        size_t new_capacity = tape->capacity * 2;
        if (new_capacity < 128) new_capacity = 128;

        size_t new_size = sizeof(ad_node_t*) * new_capacity;
        ad_node_t** new_nodes = (ad_node_t**)arena_allocate_aligned(arena, new_size, 8);

        if (!new_nodes) {
            eshkol_error("Failed to grow tape from %zu to %zu nodes",
                         tape->capacity, new_capacity);
            return;
        }

        std::memcpy(new_nodes, tape->nodes, sizeof(ad_node_t*) * tape->num_nodes);

        tape->nodes = new_nodes;
        tape->capacity = new_capacity;
    }

    tape->nodes[tape->num_nodes++] = node;
    __eshkol_ad_counters.tape_nodes++;
    if (node->tensor_value) __eshkol_ad_counters.tensor_ad_nodes++;
    else __eshkol_ad_counters.scalar_ad_nodes++;
}

/**
 * @brief Clears a tape's recorded nodes and zeroes their accumulated gradients.
 *
 * Resets every currently-recorded node's `gradient` field to 0.0 and sets
 * the tape's node count back to zero, so the same arena-backed nodes array
 * can be reused for a fresh forward/backward pass without freeing memory.
 * Does not touch node values, types, or parent links.
 *
 * @param tape Tape to reset; no-op (with error log) if null.
 */
void arena_tape_reset(ad_tape_t* tape) {
    if (!tape) {
        eshkol_error("Cannot reset tape: null parameter");
        return;
    }

    size_t node_count = tape->num_nodes;

    for (size_t i = 0; i < node_count; i++) {
        if (tape->nodes[i]) {
            tape->nodes[i]->gradient = 0.0;
        }
    }

    tape->num_nodes = 0;
}

/**
 * @brief Reclaim a tape's dedicated allocation sub-arena.
 *
 * Release is deliberately tape-local. A tape cannot reclaim another tape's
 * allocations, and its parent arena is never rewound. Release is refused
 * while a reverse pass is active because the traversal still holds pointers
 * into the child arena.
 */
void arena_tape_release(ad_tape_t* tape) {
    if (!tape || !tape->owner_arena) return;
    if (tape->backward_active) {
        eshkol_error("Cannot release AD tape during an active reverse pass");
        return;
    }
    arena_t* tape_arena = tape->owner_arena;
    tape->owner_arena = nullptr;
    arena_unregister_tape_child(tape_arena);
    arena_destroy(tape_arena);
}

arena_t* arena_tape_owner(ad_tape_t* tape) {
    return tape ? tape->owner_arena : nullptr;
}

int arena_tape_begin_backward(ad_tape_t* tape) {
    if (!tape || !tape->owner_arena) return 0;
    if (tape->backward_active) {
        eshkol_error("Cannot begin an already active AD reverse pass");
        return 0;
    }
    // Zero any stale adjoints from a prior sweep before starting a new reverse pass.
    for (size_t i = 0; i < tape->num_nodes; ++i) {
        if (tape->nodes[i]) tape->nodes[i]->gradient = 0.0;
    }
    tape->backward_active = true;
    return 1;
}

void arena_tape_end_backward(ad_tape_t* tape) {
    if (!tape) return;
    tape->backward_active = false;
}

/**
 * @brief Fetches the node recorded at a given position on the tape.
 *
 * @param tape  Tape to read from; must be non-null.
 * @param index Zero-based position in evaluation order; must be less than
 *              the tape's current node count.
 * @return      The node at `index`, or nullptr if `tape` is null or `index`
 *              is out of bounds (both cases log an error).
 */
ad_node_t* arena_tape_get_node(const ad_tape_t* tape, size_t index) {
    if (!tape) {
        eshkol_error("Cannot get node from null tape");
        return nullptr;
    }

    if (index >= tape->num_nodes) {
        eshkol_error("Tape index out of bounds: %zu >= %zu", index, tape->num_nodes);
        return nullptr;
    }

    return tape->nodes[index];
}

/**
 * @brief Returns the number of nodes currently recorded on the tape.
 *
 * @param tape Tape to query; must be non-null.
 * @return     Current node count, or 0 if `tape` is null (logs an error).
 */
size_t arena_tape_get_node_count(const ad_tape_t* tape) {
    if (!tape) {
        eshkol_error("Cannot get node count from null tape");
        return 0;
    }

    return tape->num_nodes;
}

}  // extern "C"
