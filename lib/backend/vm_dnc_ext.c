/**
 * @file vm_dnc_ext.c
 * @brief Differentiable external memory (core.dnc) and the SDNC
 *        weight-program (core.sdnc) for the Eshkol bytecode VM
 *        (ADR-0064 Wave 2C).
 *
 * Reserved native call ID range: 2630-2679.
 *   2630-2637  make-dnc-memory, dnc-memory?, dnc-content-address,
 *              dnc-loc-address, dnc-alloc-weights, dnc-read, dnc-write!,
 *              dnc-read-grad
 *   2650-2656  sdnc-program, sdnc?, sdnc-run, sdnc-params,
 *              sdnc-set-params!, sdnc-weight-grad, sdnc-improve!
 *
 * ARCHITECTURE — two layers, deliberately separable:
 *
 *   Layer A (pure)  lib/core/kernels_dnc.c: the handle lifecycle, the
 *                   operand-length refusals, the addressing / read / write /
 *                   gradient calls and the descent loop, over nothing but
 *                   `double`, `float` and an allocation callback. It has no
 *                   knowledge of `Value`, the heap table or the interpreter,
 *                   which is what lets tests/vm_parity/test_wave2c_asan.c
 *                   drive every operand boundary directly under ASan + UBSan.
 *
 *   Layer B (VM)    this file below the Layer A include: it binds Layer A to
 *                   the VM calling convention and nothing else — operand
 *                   decoding, result boxing, and the stack discipline in one
 *                   adapter.
 *
 * The arithmetic is NOT restated at either layer. It comes from
 * lib/core/dnc_core.h and lib/core/sdnc_core.h, the same two headers the
 * native runtime API (lib/core/dnc_api.c, lib/core/sdnc_api.c) computes with,
 * in the same operation order. That shared route is what makes this engine's
 * answers the native engine's answers rather than a second approximation of
 * them.
 *
 * INVARIANTS (ADR-0064 gates):
 *   - Pure C11. No compiler extensions, no variable-length arrays.
 *   - ZERO malloc/calloc/realloc/free. Every allocation goes through the
 *     OALR arena (`vm_alloc` on `vm->heap.regions`), reached by Layer A only
 *     through its allocation callback.
 *   - ZERO mutable global or static state.
 *   - The `Value` representation is untouched: a bank and a weight-program
 *     are ordinary opaque heap objects, reached through `is_heap_type`.
 *
 * OPERAND LENGTHS. A bank is created with explicit row and column counts, and
 * every vector operand must match them exactly. A length that does not match
 * raises a catchable Scheme condition, which is the VM's established answer
 * for a domain violation (the geometric opcodes do the same) and is what lets
 * a program `guard` on it. A weight-program's state vector is the one
 * exception: it pads with zeros and ignores any excess, because that is the
 * contract the weight-program API itself declares.
 *
 * GROWTH. A bank keeps its gradient scratch, and a weight-program keeps its
 * gradient buffer and forward cache, inside the handle. An improvement loop
 * of any length therefore performs no further allocation at all — which
 * matters here precisely because the arena is a bump allocator and a
 * per-step gradient the size of the full weight set would otherwise grow it
 * without bound.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef VM_DNC_EXT_C_INCLUDED
#define VM_DNC_EXT_C_INCLUDED

#include <string.h>

/* Layer A. The kernels are `static inline`, so this include is the whole
 * dependency: no separate link unit, no second copy of the arithmetic. */
#include "../core/kernels_dnc.c"

/* ── Reserved native call IDs ─────────────────────────────────────────── */

#define VM_DNC_FID_BASE  2630
#define VM_DNC_FID_LIMIT 2680

enum {
    VM_DNC_MAKE           = 2630,
    VM_DNC_PRED           = 2631,
    VM_DNC_CONTENT_ADDR   = 2632,
    VM_DNC_LOC_ADDR       = 2633,
    VM_DNC_ALLOC_WEIGHTS  = 2634,
    VM_DNC_READ           = 2635,
    VM_DNC_WRITE          = 2636,
    VM_DNC_READ_GRAD      = 2637,

    VM_SDNC_PROGRAM       = 2650,
    VM_SDNC_PRED          = 2651,
    VM_SDNC_RUN           = 2652,
    VM_SDNC_PARAMS        = 2653,
    VM_SDNC_SET_PARAMS    = 2654,
    VM_SDNC_WEIGHT_GRAD   = 2655,
    VM_SDNC_IMPROVE       = 2656
};

/* ── Heap and value tags ──────────────────────────────────────────────────
 *
 * The HeapType enum in vm_core.c ends at HEAP_PRNG (28); vm_geometric.c
 * already carries 30-32 as bare macros for exactly this reason. 33 and 34 are
 * the next free tags, and 35/36 the next free ValType codes after VAL_PRNG
 * (34) in vm_numeric.h. The #ifndef guards mean that promoting either pair
 * into its enum later is a no-op here rather than a redefinition. */
#ifndef HEAP_DNC
#define HEAP_DNC   33
#endif
#ifndef HEAP_SDNC
#define HEAP_SDNC  34
#endif
#ifndef VAL_DNC
#define VAL_DNC    35
#endif
#ifndef VAL_SDNC
#define VAL_SDNC   36
#endif

/* Catchable error, defined in vm_native.c. Declared here for the same reason
 * vm_geometric.c declares it ahead of its own definition: an operand-shape
 * violation must be a Scheme condition the caller can `guard` on, not a
 * process exit. */
static void vm_raise_error_msg(VM* vm, const char* msg);

/* ════════════════════════════════════════════════════════════════════════
 * Layer B — operand decoding and result boxing
 * ════════════════════════════════════════════════════════════════════════ */

/** @brief Layer A's allocation callback, bound to the VM region stack. */
static void* vm_dnc_region_alloc(void* ctx, size_t size) {
    if (!ctx || size == 0) return NULL;
    return vm_alloc((VmRegionStack*)ctx, size);
}

/** @brief The arena handle Layer A takes, for this VM. */
static EskKernelArena vm_dnc_arena(VM* vm) {
    EskKernelArena arena;
    arena.alloc = vm_dnc_region_alloc;
    arena.ctx = &vm->heap.regions;
    return arena;
}

/** @brief A read-only view of a numeric sequence operand. */
typedef struct {
    const double* data;
    int           len;
} VmDncVecView;

/**
 * @brief View a tensor or vector operand as a run of doubles.
 *
 * A tensor is read FLAT over its element count, which is the representation
 * the native runtime's `#(...)` carrier has (it stores elements and a total,
 * with no stride notion at all), so the two engines see the same sequence for
 * the same literal. A vector is copied into the arena, element by element;
 * an element that is not a number reads as 0.0, matching the native vector
 * decoder rather than refusing a heterogeneous operand.
 *
 * @return 1 when @p v was a usable sequence, 0 otherwise (@p out is then
 *         an empty view).
 */
static int vm_dnc_vec_view(VM* vm, Value v, VmDncVecView* out) {
    out->data = NULL;
    out->len = 0;

    if (v.type == VAL_TENSOR && is_heap_type(vm, v, HEAP_TENSOR)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!t || !t->data || t->total <= 0 || t->total > INT32_MAX) return 0;
        out->data = t->data;
        out->len = (int)t->total;
        return 1;
    }

    if (v.type == VAL_VECTOR && is_heap_type(vm, v, HEAP_VECTOR)) {
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!vec || !vec->items || vec->len <= 0) return 0;
        double* buf = (double*)vm_alloc(&vm->heap.regions,
                                        (size_t)vec->len * sizeof(double));
        if (!buf) return 0;
        for (int i = 0; i < vec->len; i++) {
            Value e = vec->items[i];
            buf[i] = (e.type == VAL_INT || e.type == VAL_FLOAT) ? as_number(e) : 0.0;
        }
        out->data = buf;
        out->len = vec->len;
        return 1;
    }

    return 0;
}

/** @brief Integral operand, defaulting an absent or non-numeric one. */
static int vm_dnc_int_arg(Value v, int dflt) {
    if (vm_native_absent(v)) return dflt;
    if (v.type == VAL_INT) return (int)v.as.i;
    if (v.type == VAL_FLOAT) return (int)v.as.f;
    return dflt;
}

/** @brief Real operand, defaulting an absent or non-numeric one. */
static double vm_dnc_real_arg(Value v, double dflt) {
    if (vm_native_absent(v)) return dflt;
    if (v.type == VAL_INT) return (double)v.as.i;
    if (v.type == VAL_FLOAT) return v.as.f;
    return dflt;
}

/**
 * @brief Allocate an uninitialized 1-D f64 tensor of @p len elements and box
 *        it as a VAL_TENSOR, handing back its data buffer to fill.
 *
 * Filling the tensor's own storage in place is what keeps a gradient the size
 * of a whole weight set from being written twice.
 *
 * @param out_data Receives the element buffer; untouched on failure.
 * @return The boxed tensor, or NIL when the arena or the heap table is
 *         exhausted (vm->error is then set by the allocator).
 */
static Value vm_dnc_new_tensor(VM* vm, int64_t len, double** out_data) {
    if (len <= 0) return NIL_VAL;
    int64_t shape[1];
    shape[0] = len;
    VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, 1);
    if (!t || !t->data || t->total != len) { vm->error = 1; return NIL_VAL; }
    int32_t hp = heap_alloc(&vm->heap);
    if (hp < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[hp]->type = HEAP_TENSOR;
    vm->heap.objects[hp]->opaque.ptr = t;
    *out_data = t->data;
    return (Value){ .type = VAL_TENSOR, .as.ptr = hp };
}

/** @brief Box a memory bank as an opaque VAL_DNC heap object. */
static Value vm_dnc_box_memory(VM* vm, EskDncMemory* h) {
    if (!h) return NIL_VAL;
    int32_t hp = heap_alloc(&vm->heap);
    if (hp < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[hp]->type = HEAP_DNC;
    vm->heap.objects[hp]->opaque.ptr = h;
    return (Value){ .type = VAL_DNC, .as.ptr = hp };
}

/** @brief The bank behind a VAL_DNC operand, or NULL when @p v is anything
 *         else. Both the value tag and the heap tag must agree, so a stale
 *         or forged heap index cannot be read as a bank. */
static EskDncMemory* vm_dnc_unbox_memory(VM* vm, Value v) {
    if (v.type != VAL_DNC || !is_heap_type(vm, v, HEAP_DNC)) return NULL;
    return (EskDncMemory*)vm->heap.objects[v.as.ptr]->opaque.ptr;
}

/** @brief Box a weight-program as an opaque VAL_SDNC heap object. */
static Value vm_dnc_box_program(VM* vm, EskSdncProgram* p) {
    if (!p) return NIL_VAL;
    int32_t hp = heap_alloc(&vm->heap);
    if (hp < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[hp]->type = HEAP_SDNC;
    vm->heap.objects[hp]->opaque.ptr = p;
    return (Value){ .type = VAL_SDNC, .as.ptr = hp };
}

/** @brief The weight-program behind a VAL_SDNC operand, or NULL. */
static EskSdncProgram* vm_dnc_unbox_program(VM* vm, Value v) {
    if (v.type != VAL_SDNC || !is_heap_type(vm, v, HEAP_SDNC)) return NULL;
    return (EskSdncProgram*)vm->heap.objects[v.as.ptr]->opaque.ptr;
}

/** @brief The car and cdr of a pair operand, or 0 when @p v is not a pair. */
static int vm_dnc_pair_parts(VM* vm, Value v, Value* car, Value* cdr) {
    if (v.type != VAL_PAIR || !is_heap_type(vm, v, HEAP_CONS)) return 0;
    HeapObject* obj = vm->heap.objects[v.as.ptr];
    *car = obj->cons.car;
    *cdr = obj->cons.cdr;
    return 1;
}

/**
 * @brief Read a weight-program state operand into @p dst, zero-padding and
 *        truncating to SDNC_D.
 * @return 1 when @p v was a usable sequence, 0 otherwise.
 */
static int vm_dnc_read_state(VM* vm, Value v, float* dst) {
    VmDncVecView view;
    if (!vm_dnc_vec_view(vm, v, &view)) {
        memset(dst, 0, (size_t)SDNC_D * sizeof(float));
        return 0;
    }
    return esk_sdnc_read_state(view.data, (size_t)view.len, dst, (size_t)SDNC_D);
}

/**
 * @brief Decode the optional backward-smoothing operand of
 *        `sdnc-weight-grad`.
 *
 * Accepts an absent operand (the exact derivative), one positive real used
 * for both temperatures, or a pair `(gate-beta . attention-beta)`.
 *
 * @return 1 when the operand was understood, 0 when it was present and
 *         malformed — which the caller reports rather than silently treating
 *         as the exact case.
 */
static int vm_dnc_read_smoothing(VM* vm, Value v, float* gate, float* attn) {
    *gate = 1.0f;
    *attn = 1.0f;
    if (vm_native_absent(v)) return 1;

    Value car, cdr;
    if (vm_dnc_pair_parts(vm, v, &car, &cdr)) {
        double g = vm_dnc_real_arg(car, 0.0);
        double a = vm_dnc_real_arg(cdr, 0.0);
        if (!(g > 0.0) || !(a > 0.0) || !isfinite(g) || !isfinite(a)) return 0;
        *gate = (float)g;
        *attn = (float)a;
        return 1;
    }
    if (v.type == VAL_INT || v.type == VAL_FLOAT) {
        double b = vm_dnc_real_arg(v, 0.0);
        if (!(b > 0.0) || !isfinite(b)) return 0;
        *gate = (float)b;
        *attn = (float)b;
        return 1;
    }
    return 0;
}

/* ── Operand counts ──────────────────────────────────────────────────────
 *
 * This mirrors the `arity` column of the BUILTINS[] rows that bind these IDs:
 * the SHAPE of the call the op reads, with an omitted optional operand
 * arriving as the VAL_VOID absent marker. Returning 0 for an unclaimed ID is
 * what keeps the dispatcher's "not mine" answer unambiguous. */
static int vm_dnc_operand_count(int fid) {
    switch (fid) {
    case VM_DNC_PRED:
    case VM_SDNC_PROGRAM:
    case VM_SDNC_PRED:
    case VM_SDNC_PARAMS:
        return 1;
    case VM_DNC_MAKE:
    case VM_DNC_ALLOC_WEIGHTS:
    case VM_DNC_READ:
    case VM_SDNC_RUN:
    case VM_SDNC_SET_PARAMS:
        return 2;
    case VM_DNC_CONTENT_ADDR:
    case VM_DNC_LOC_ADDR:
        return 3;
    case VM_DNC_WRITE:
    case VM_DNC_READ_GRAD:
    case VM_SDNC_WEIGHT_GRAD:   /* 4th operand (smoothing) is optional */
    case VM_SDNC_IMPROVE:
        return 4;
    default:
        return 0;
    }
}

/** @brief Largest operand count any Wave 2C native call reads. */
#define VM_DNC_MAX_OPERANDS 4

/**
 * @brief Pure Wave 2C native handler: reads @p args, writes @p out, touches
 *        no value stack.
 *
 * Keeping the handler body free of vm_pop()/vm_push() is what makes every
 * case here reachable from a harness, and it keeps the stack discipline in
 * exactly one place (the adapter below).
 *
 * @param argc Number of operands supplied in @p args; an operand the caller
 *             omitted is present as the VAL_VOID absent marker.
 * @return 1 when @p fid belongs to this module and @p out was written, 0
 *         when the ID is not in the reserved range.
 */
static int vm_dnc_ext_dispatch(VM* vm, int fid, int argc, Value* args, Value* out) {
    if (!vm || !out) return 0;
    if (fid < VM_DNC_FID_BASE || fid >= VM_DNC_FID_LIMIT) return 0;
    int want = vm_dnc_operand_count(fid);
    if (want == 0) return 0;
    if (argc < want || !args) {
        /* A short call cannot be served; answer #f rather than read past the
         * operands the caller actually supplied. */
        *out = BOOL_VAL(0);
        return 1;
    }

    EskKernelArena arena = vm_dnc_arena(vm);

    switch (fid) {

    /* ── (make-dnc-memory N W) -> bank ──────────────────────────────── */
    case VM_DNC_MAKE: {
        int N = vm_dnc_int_arg(args[0], 0);
        int W = vm_dnc_int_arg(args[1], 0);
        if (N <= 0 || W <= 0) {
            vm_raise_error_msg(vm, "make-dnc-memory: rows and columns must be positive");
            *out = NIL_VAL;
            break;
        }
        EskDncMemory* h = esk_dnc_memory_create(&arena, N, W);
        if (!h) {
            vm_raise_error_msg(vm, "make-dnc-memory: bank of that size cannot be allocated");
            *out = NIL_VAL;
            break;
        }
        *out = vm_dnc_box_memory(vm, h);
        break;
    }

    /* ── (dnc-memory? x) -> bool ────────────────────────────────────── */
    case VM_DNC_PRED:
        *out = BOOL_VAL(vm_dnc_unbox_memory(vm, args[0]) != NULL);
        break;

    /* ── (dnc-content-address bank key beta) -> length-N weights ────── */
    case VM_DNC_CONTENT_ADDR: {
        EskDncMemory* h = vm_dnc_unbox_memory(vm, args[0]);
        if (!h) {
            vm_raise_error_msg(vm, "dnc-content-address: first argument is not a dnc-memory");
            *out = NIL_VAL;
            break;
        }
        VmDncVecView key;
        if (!vm_dnc_vec_view(vm, args[1], &key)) {
            vm_raise_error_msg(vm, "dnc-content-address: key must be a numeric vector");
            *out = NIL_VAL;
            break;
        }
        if (key.len != h->W) {
            vm_raise_error_msg(vm, "dnc-content-address: key length must equal the memory width");
            *out = NIL_VAL;
            break;
        }
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, h->N, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_dnc_content_address(h, key.data, key.len,
                                       vm_dnc_real_arg(args[2], 1.0), dst, h->N)
             ? result : NIL_VAL;
        break;
    }

    /* ── (dnc-loc-address addr beta N) -> length-N weights ──────────── */
    case VM_DNC_LOC_ADDR: {
        double addr = vm_dnc_real_arg(args[0], 0.0);
        double beta = vm_dnc_real_arg(args[1], 1.0);
        int N = vm_dnc_int_arg(args[2], 0);
        if (N <= 0) {
            vm_raise_error_msg(vm, "dnc-loc-address: the row count must be positive");
            *out = NIL_VAL;
            break;
        }
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, N, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_dnc_loc_address(addr, beta, dst, N) ? result : NIL_VAL;
        break;
    }

    /* ── (dnc-alloc-weights bank beta) -> length-N weights ──────────── */
    case VM_DNC_ALLOC_WEIGHTS: {
        EskDncMemory* h = vm_dnc_unbox_memory(vm, args[0]);
        if (!h) {
            vm_raise_error_msg(vm, "dnc-alloc-weights: first argument is not a dnc-memory");
            *out = NIL_VAL;
            break;
        }
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, h->N, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_dnc_alloc_weights(h, vm_dnc_real_arg(args[1], 1.0), dst, h->N)
             ? result : NIL_VAL;
        break;
    }

    /* ── (dnc-read bank weights) -> length-W row ────────────────────── */
    case VM_DNC_READ: {
        EskDncMemory* h = vm_dnc_unbox_memory(vm, args[0]);
        if (!h) {
            vm_raise_error_msg(vm, "dnc-read: first argument is not a dnc-memory");
            *out = NIL_VAL;
            break;
        }
        VmDncVecView w;
        if (!vm_dnc_vec_view(vm, args[1], &w)) {
            vm_raise_error_msg(vm, "dnc-read: the weight vector must be numeric");
            *out = NIL_VAL;
            break;
        }
        if (w.len != h->N) {
            vm_raise_error_msg(vm, "dnc-read: the weight vector length must equal the memory rows");
            *out = NIL_VAL;
            break;
        }
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, h->W, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_dnc_read(h, w.data, w.len, dst, h->W) ? result : NIL_VAL;
        break;
    }

    /* ── (dnc-write! bank weights erase add) -> bank ────────────────── */
    case VM_DNC_WRITE: {
        EskDncMemory* h = vm_dnc_unbox_memory(vm, args[0]);
        if (!h) {
            vm_raise_error_msg(vm, "dnc-write!: first argument is not a dnc-memory");
            *out = NIL_VAL;
            break;
        }
        VmDncVecView w, erase, add;
        if (!vm_dnc_vec_view(vm, args[1], &w) ||
            !vm_dnc_vec_view(vm, args[2], &erase) ||
            !vm_dnc_vec_view(vm, args[3], &add)) {
            vm_raise_error_msg(vm, "dnc-write!: the weight, erase and add operands must be numeric vectors");
            *out = NIL_VAL;
            break;
        }
        if (!esk_dnc_write(h, w.data, w.len, erase.data, erase.len,
                           add.data, add.len)) {
            vm_raise_error_msg(vm, "dnc-write!: operand lengths must match the memory shape");
            *out = NIL_VAL;
            break;
        }
        *out = args[0];   /* the bank, for chaining */
        break;
    }

    /* ── (dnc-read-grad bank key target beta) -> (dkey . dmem) ──────── */
    case VM_DNC_READ_GRAD: {
        EskDncMemory* h = vm_dnc_unbox_memory(vm, args[0]);
        if (!h) {
            vm_raise_error_msg(vm, "dnc-read-grad: first argument is not a dnc-memory");
            *out = NIL_VAL;
            break;
        }
        VmDncVecView key, target;
        if (!vm_dnc_vec_view(vm, args[1], &key) ||
            !vm_dnc_vec_view(vm, args[2], &target)) {
            vm_raise_error_msg(vm, "dnc-read-grad: the key and target must be numeric vectors");
            *out = NIL_VAL;
            break;
        }
        if (key.len != h->W || target.len != h->W) {
            vm_raise_error_msg(vm, "dnc-read-grad: the key and target lengths must equal the memory width");
            *out = NIL_VAL;
            break;
        }
        size_t cells = esk_dnc_cell_count(h);
        if (cells > (size_t)INT32_MAX) {
            vm_raise_error_msg(vm, "dnc-read-grad: the memory gradient does not fit one vector");
            *out = NIL_VAL;
            break;
        }
        double* dkey = NULL;
        Value dkey_v = vm_dnc_new_tensor(vm, h->W, &dkey);
        double* dmem = NULL;
        Value dmem_v = vm_dnc_new_tensor(vm, (int64_t)cells, &dmem);
        if (!dkey || !dmem) { *out = NIL_VAL; break; }
        if (!esk_dnc_read_grad(h, key.data, key.len, target.data, target.len,
                               vm_dnc_real_arg(args[3], 1.0),
                               dkey, h->W, dmem, cells, NULL)) {
            *out = NIL_VAL;
            break;
        }
        *out = vm_cons_value(vm, dkey_v, dmem_v);
        break;
    }

    /* ── (sdnc-program name) -> weight-program ──────────────────────── */
    case VM_SDNC_PROGRAM: {
        uint64_t seed;
        VmString* name = vm_value_as_string(vm, args[0]);
        if (name && name->data && name->byte_len > 0)
            seed = esk_sdnc_name_hash(name->data, (size_t)name->byte_len);
        else
            seed = esk_sdnc_name_hash(NULL, 0);
        EskSdncProgram* p = esk_sdnc_program_create(&arena, seed);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-program: the weight set cannot be allocated");
            *out = NIL_VAL;
            break;
        }
        *out = vm_dnc_box_program(vm, p);
        break;
    }

    /* ── (sdnc? x) -> bool ──────────────────────────────────────────── */
    case VM_SDNC_PRED:
        *out = BOOL_VAL(vm_dnc_unbox_program(vm, args[0]) != NULL);
        break;

    /* ── (sdnc-run program input) -> length-D output ────────────────── */
    case VM_SDNC_RUN: {
        EskSdncProgram* p = vm_dnc_unbox_program(vm, args[0]);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-run: first argument is not an sdnc program");
            *out = NIL_VAL;
            break;
        }
        float state[SDNC_D];
        if (!vm_dnc_read_state(vm, args[1], state)) {
            vm_raise_error_msg(vm, "sdnc-run: the input must be a numeric vector");
            *out = NIL_VAL;
            break;
        }
        float next[SDNC_D];
        if (!esk_sdnc_run(p, state, next, (size_t)SDNC_D)) { *out = NIL_VAL; break; }
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, SDNC_D, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        for (int i = 0; i < SDNC_D; i++) dst[i] = (double)next[i];
        *out = result;
        break;
    }

    /* ── (sdnc-params program) -> flat trainable weights ────────────── */
    case VM_SDNC_PARAMS: {
        EskSdncProgram* p = vm_dnc_unbox_program(vm, args[0]);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-params: first argument is not an sdnc program");
            *out = NIL_VAL;
            break;
        }
        size_t n = esk_sdnc_param_count();
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, (int64_t)n, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_sdnc_params(p, dst, n) ? result : NIL_VAL;
        break;
    }

    /* ── (sdnc-set-params! program vec) -> program ──────────────────── */
    case VM_SDNC_SET_PARAMS: {
        EskSdncProgram* p = vm_dnc_unbox_program(vm, args[0]);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-set-params!: first argument is not an sdnc program");
            *out = NIL_VAL;
            break;
        }
        VmDncVecView src;
        if (!vm_dnc_vec_view(vm, args[1], &src)) {
            vm_raise_error_msg(vm, "sdnc-set-params!: the parameter vector must be numeric");
            *out = NIL_VAL;
            break;
        }
        *out = esk_sdnc_set_params(p, src.data, (size_t)src.len) ? args[0] : NIL_VAL;
        break;
    }

    /* ── (sdnc-weight-grad program input target [smoothing]) ────────── */
    case VM_SDNC_WEIGHT_GRAD: {
        if (vm_native_absent(args[0]) || vm_native_absent(args[1]) ||
            vm_native_absent(args[2])) {
            vm_raise_error_msg(vm, "sdnc-weight-grad requires 3 to 4 arguments");
            *out = NIL_VAL;
            break;
        }
        EskSdncProgram* p = vm_dnc_unbox_program(vm, args[0]);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-weight-grad: first argument is not an sdnc program");
            *out = NIL_VAL;
            break;
        }
        float state[SDNC_D], target[SDNC_D];
        if (!vm_dnc_read_state(vm, args[1], state) ||
            !vm_dnc_read_state(vm, args[2], target)) {
            vm_raise_error_msg(vm, "sdnc-weight-grad: the input and target must be numeric vectors");
            *out = NIL_VAL;
            break;
        }
        float gate, attn;
        if (!vm_dnc_read_smoothing(vm, args[3], &gate, &attn)) {
            vm_raise_error_msg(vm, "sdnc-weight-grad: the smoothing must be a positive real or a pair of them");
            *out = NIL_VAL;
            break;
        }
        size_t n = esk_sdnc_param_count();
        double* dst = NULL;
        Value result = vm_dnc_new_tensor(vm, (int64_t)n, &dst);
        if (!dst) { *out = NIL_VAL; break; }
        *out = esk_sdnc_weight_grad(p, state, target, gate, attn, dst, n)
             ? result : NIL_VAL;
        break;
    }

    /* ── (sdnc-improve! program data steps lr) -> program ───────────────
     *
     * `data` is an (input . target) pair; a plain input vector synthesizes a
     * reachable target from the forward output, and anything else falls back
     * to the deterministic self-improvement objective. That ladder is the
     * engine-visible contract of this operation. */
    case VM_SDNC_IMPROVE: {
        EskSdncProgram* p = vm_dnc_unbox_program(vm, args[0]);
        if (!p) {
            vm_raise_error_msg(vm, "sdnc-improve!: first argument is not an sdnc program");
            *out = NIL_VAL;
            break;
        }
        int steps = vm_dnc_int_arg(args[2], 1);
        if (steps < 0) steps = 0;
        if (!vm_embed_charge_sdnc(vm, (size_t)steps)) {
            *out = NIL_VAL;
            return 1;
        }
        float lr = (float)vm_dnc_real_arg(args[3], 0.002);

        float state[SDNC_D], target[SDNC_D];
        int have_target = 0;
        Value car, cdr;
        if (vm_dnc_pair_parts(vm, args[1], &car, &cdr)) {
            if (vm_dnc_read_state(vm, car, state) &&
                vm_dnc_read_state(vm, cdr, target)) have_target = 1;
        } else if (vm_dnc_read_state(vm, args[1], state)) {
            if (esk_sdnc_run(p, state, target, (size_t)SDNC_D)) {
                esk_sdnc_nudge_target(target);
                have_target = 1;
            }
        }
        if (!have_target) esk_sdnc_default_objective(p, state, target);

        *out = esk_sdnc_improve(p, state, target, steps, lr) ? args[0] : NIL_VAL;
        break;
    }

    default:
        return 0;
    }

    return 1;
}

/**
 * @brief Stack adapter: the form vm_dispatch_native() calls.
 *
 * Pops the declared operand count in call order, runs the pure handler, and
 * pushes its single result. Every Wave 2C op has the same shape, so the stack
 * discipline lives here once instead of in each case.
 *
 * @return 1 when @p fid was handled, 0 when it is not a Wave 2C ID — in which
 *         case nothing was popped or pushed.
 */
static int vm_dnc_ext_dispatch_stack(VM* vm, int fid) {
    int argc = vm_dnc_operand_count(fid);
    if (fid < VM_DNC_FID_BASE || fid >= VM_DNC_FID_LIMIT || argc == 0) return 0;

    Value args[VM_DNC_MAX_OPERANDS];
    for (int i = 0; i < VM_DNC_MAX_OPERANDS; i++) args[i] = (Value){ .type = VAL_VOID };
    /* Operands were pushed left to right, so they pop right to left. */
    for (int i = argc - 1; i >= 0; i--) args[i] = vm_pop(vm);

    Value out = NIL_VAL;
    if (!vm_dnc_ext_dispatch(vm, fid, argc, args, &out)) {
        vm_push(vm, NIL_VAL);
        return 1;
    }
    vm_push(vm, out);
    return 1;
}

#endif /* VM_DNC_EXT_C_INCLUDED */
