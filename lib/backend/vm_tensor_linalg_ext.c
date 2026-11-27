/* Portable tensor dispatch, native IDs 2500-2549. SPDX-License-Identifier: MIT
 * Inclusion unit: include after vm_native.c. Each entry consumes one proper
 * argument list produced by OP_PACK_REST 0, preserving first-class calls.
 * Numerical storage and all temporary buffers belong to the VM arena. */
#ifndef VM_TENSOR_LINALG_EXT_INCLUDED
#define VM_TENSOR_LINALG_EXT_INCLUDED
#include <eshkol/runtime_kernels.h>
#include <limits.h>

static void *vm_tl_alloc(void *context, size_t bytes) {
    VM *vm = context;
    return vm_alloc(&vm->heap.regions, bytes);
}
static EshkolKernelArena vm_tl_arena(VM *vm) {
    return (EshkolKernelArena){vm_tl_alloc, vm};
}
static int vm_tl_error(VM *vm, const char *name, int status) {
    char message[192];
    const char *reason = status == ESHKOL_KERNEL_MEMORY ? "out of memory" :
        status == ESHKOL_KERNEL_SINGULAR ? "singular matrix" :
        status == ESHKOL_KERNEL_DOMAIN ? "matrix is not positive definite" :
        status == ESHKOL_KERNEL_SIZE ? "tensor size exceeds the supported range" :
        "invalid tensor shape, index or argument";
    snprintf(message, sizeof(message), "%s: %s", name, reason);
    vm_raise_error_msg(vm, message); return 0;
}
static int vm_tl_integer(VM *vm, Value v, int64_t *out) {
    if (v.type != VAL_INT) {
        vm_raise_error_msg(vm, "tensor operation: expected an integer argument"); return 0;
    }
    *out = v.as.i; return 1;
}
static int vm_tl_number(VM *vm, Value v, double *out) {
    if (vm_tensor_slot_value(vm, v, out)) return 1;
    vm_raise_error_msg(vm, "tensor operation: expected a real number"); return 0;
}
static int vm_tl_read(VM *vm, Value v, const char *name, EshkolKernelTensor *out) {
    VmTensor *t = vm_tensor_operand(vm, v, name);
    if (!t) return 0;
    /* Materialize only strided inputs; dense shape views retain aliasing. */
    int64_t stride = 1; int contiguous = 1;
    for (int i = t->n_dims; i-- > 0;) {
        if (t->shape[i] > 1 && t->strides[i] != stride) contiguous = 0;
        if (t->shape[i] && stride > INT64_MAX/t->shape[i]) return vm_tl_error(vm, name, ESHKOL_KERNEL_SIZE);
        stride *= t->shape[i];
    }
    if (!contiguous) t = vm_tensor_copy(&vm->heap.regions, t);
    if (!t) return vm_tl_error(vm, name, ESHKOL_KERNEL_MEMORY);
    *out = (EshkolKernelTensor){(size_t)t->n_dims, (size_t)t->total, t->shape, t->data};
    int e = eshkol_kernel_validate(out);
    return e ? vm_tl_error(vm, name, e) : 1;
}
static Value vm_tl_wrap(VM *vm, const EshkolKernelTensor *t) {
    if (t->rank > INT_MAX) { vm_tl_error(vm, "tensor", ESHKOL_KERNEL_SIZE); return NIL_VAL; }
    VmTensor *out = vm_alloc(&vm->heap.regions, sizeof(*out));
    if (!out) { vm_tl_error(vm, "tensor", ESHKOL_KERNEL_MEMORY); return NIL_VAL; }
    memset(out, 0, sizeof(*out));
    if (t->rank && !vm_tensor_bind_dims(&vm->heap.regions, out, (int)t->rank)) {
        vm_tl_error(vm, "tensor", ESHKOL_KERNEL_MEMORY); return NIL_VAL;
    }
    if (!t->rank) { out->shape = out->inline_shape; out->strides = out->inline_strides; }
    else {
        memcpy(out->shape, t->shape, t->rank*sizeof(int64_t));
        vm_tensor_compute_strides(out->shape, out->n_dims, out->strides);
    }
    out->total = (int64_t)t->count; out->data = t->data;
    out->dtype = VM_TENSOR_DTYPE_F64; out->owns_data = 0;
    int32_t p = heap_alloc(&vm->heap);
    if (p < 0) { vm_tl_error(vm, "tensor", ESHKOL_KERNEL_MEMORY); return NIL_VAL; }
    vm->heap.objects[p]->type = HEAP_TENSOR;
    vm->heap.objects[p]->opaque.ptr = out;
    return (Value){.type=VAL_TENSOR, .as.ptr=p};
}
/* These names are also the stable fid ordering used by the integration table. */
static const char *const vm_tl_names[] = {
    "det", "tensor-det", "norm", "tensor-norm", "outer", "einsum", "pad",
    "slice", "split", "squeeze", "unsqueeze", "stack", "tile", "tensor->vector",
    "vector->tensor", "tensor-length", "tensor-set", "tensor-argmax", "tensor-argmin",
    "tensor-reduce", "tensor-reduce-all", "tensor-std", "tensor-var", "tensor-cov",
    "tensor-corrcoef", "tensor-cholesky", "tensor-lu", "tensor-qr", "tensor-solve",
    "tensor-svd", "tensor-disk-fill!", "tensor-rect-fill!", "tensor-token-estimate",
    "matrix-to-string", "vector-to-string"
};
static int vm_tl_arity(VM *vm, int op, size_t n) {
    static const unsigned char lo[] = {1,1,1,1,2,2,2,3,3,1,2,3,2,1,1,1,3,1,1,4,3,1,1,2,2,1,1,1,2,1,5,6,1,1,1};
    static const unsigned char hi[] = {2,1,1,1,2,3,3,3,3,2,2,0,2,1,1,1,0,2,2,4,3,1,1,2,2,1,1,1,2,1,0,0,1,1,1};
    if (n >= lo[op] && (!hi[op] || n <= hi[op])) return 1;
    const char *message = NULL;
    switch (op) {
    case 0: message = "det requires 1 to 2 arguments"; break;
    case 5: message = "einsum requires 2 to 3 arguments"; break;
    case 6: message = "pad requires 2 to 3 arguments"; break;
    case 9: message = "squeeze requires 1 to 2 arguments"; break;
    case 17: message = "tensor-argmax requires 1 to 2 arguments"; break;
    case 18: message = "tensor-argmin requires 1 to 2 arguments"; break;
    default: break;
    }
    char text[120];
    if (!message) {
        snprintf(text, sizeof(text), "%s requires %s%u arguments", vm_tl_names[op], hi[op] ? "exactly " : "at least ", lo[op]);
        message = text;
    }
    vm_raise_error_msg(vm, message); return 0;
}
/* The seeded fold is shared by whole-tensor and axis reductions. A mean
 * reducer is represented by the symbol 'mean in the private dispatcher ABI. */
static int vm_tl_reduce(VM *vm, const EshkolKernelTensor *t, Value fn, double seed, int64_t axis, EshkolKernelTensor *out) {
    EshkolKernelArena a = vm_tl_arena(vm);
    if (fn.type == VAL_SYMBOL && is_valid_heap_ptr(vm, fn.as.ptr)) {
        VmString *s = vm->heap.objects[fn.as.ptr]->opaque.ptr;
        if (!s) return ESHKOL_KERNEL_ARGUMENT;
        int op = !strcmp(s->data, "*") ? ESHKOL_REDUCE_PRODUCT :
                 !strcmp(s->data, "max") ? ESHKOL_REDUCE_MAX :
                 !strcmp(s->data, "min") ? ESHKOL_REDUCE_MIN :
                 !strcmp(s->data, "mean") && axis >= 0 ? ESHKOL_REDUCE_MEAN :
                 ESHKOL_REDUCE_SUM;
        if (axis >= 0) {
            double normalized = op == ESHKOL_REDUCE_MEAN && t->shape[axis] ? seed/(double)t->shape[axis] : seed;
            return eshkol_kernel_reduce(a, t, op, axis, normalized, out);
        }
        int e = eshkol_kernel_tensor(a, 0, NULL, out);
        if (e) return e;
        return eshkol_kernel_reduce_all(t, op, seed, out->data);
    }
    int e = eshkol_kernel_reduce(a, t, ESHKOL_REDUCE_SUM, axis, 0, out);
    if (e) return e;
    size_t len = axis < 0 ? t->count : (size_t)t->shape[axis], stride = 1;
    if (axis >= 0) for (size_t i = (size_t)axis+1; i < t->rank; ++i) stride *= (size_t)t->shape[i];
    for (size_t i = 0; i < out->count; ++i) {
        double result = seed;
        size_t base = axis < 0 ? 0 : (i/stride)*len*stride+i%stride;
        for (size_t j = 0; j < len; ++j) {
            Value args[2] = {FLOAT_VAL(result), FLOAT_VAL(t->data[base+j*stride])};
            Value v = vm_call_closure_from_native(vm, fn, args, 2);
            if (vm->error || vm->handler_call_pending || !vm_tl_number(vm, v, &result)) return ESHKOL_KERNEL_ARGUMENT;
        }
        out->data[i] = result;
    }
    return 0;
}
static int vm_tensor_linalg_ext_dispatch(VM *vm, int fid, size_t argc, const Value *args, Value *result) {
    int op = fid-2500;
    if (op < 0 || op >= 35) return 0;
    if (!vm_tl_arity(vm, op, argc)) return 1;
    const char *name = vm_tl_names[op];
    EshkolKernelArena a = vm_tl_arena(vm);
    EshkolKernelTensor x = {0}, y = {0}, z = {0}, u = {0}, v = {0};
    int e = 0; double number = 0; int64_t integer = 0, axis = -1;
    *result = NIL_VAL;
    size_t first = op == 5 || op == 11 ? 1 : 0;
    if (op == 32 && args[0].type != VAL_TENSOR) { *result = INT_VAL(0); return 1; }
    if (!vm_tl_read(vm, args[first], name, &x)) return 1;
    switch (op) {
    case 0:
        if (argc == 2) { if (!vm_tl_integer(vm, args[1], &integer)) return 1; }
        else if (x.rank == 2) integer = x.shape[0];
        else integer = (int64_t)sqrt((double)x.count);
        if (integer <= 0 || (uint64_t)integer > SIZE_MAX/(uint64_t)integer || (size_t)integer*(size_t)integer != x.count) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        { int64_t dims[2] = {integer, integer}; x.rank = 2; x.shape = dims;
          e = eshkol_kernel_det(a, &x, &number); }
        *result = FLOAT_VAL(number); break;
    case 1: e = eshkol_kernel_det(a, &x, &number); *result = FLOAT_VAL(number); break;
    case 2: case 3: e = eshkol_kernel_norm(&x, &number); *result = FLOAT_VAL(number); break;
    case 4:
        if (!vm_tl_read(vm, args[1], name, &y)) return 1;
        e = eshkol_kernel_outer(a, &x, &y, &z); break;
    case 5: {
        if (args[0].type != VAL_STRING || !is_valid_heap_ptr(vm, args[0].as.ptr)) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        VmString *s = vm->heap.objects[args[0].as.ptr]->opaque.ptr;
        if (!s) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        if (argc == 3 && !vm_tl_read(vm, args[2], name, &y)) return 1;
        e = eshkol_kernel_einsum(a, s->data, &x, argc == 3 ? &y : NULL, &z); break;
    }
    case 6: {
        if (!vm_tl_number(vm, args[1], &number)) return 1;
        if (!isfinite(number) || number < 0 || number >= 0x1p63) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        int64_t *widths = vm_tl_alloc(vm, (x.rank ? x.rank : 1)*sizeof(int64_t));
        if (!widths) { e = ESHKOL_KERNEL_MEMORY; break; }
        for (size_t i = 0; i < x.rank; ++i) widths[i] = (int64_t)number;
        number = 0; if (argc == 3 && !vm_tl_number(vm, args[2], &number)) return 1;
        e = eshkol_kernel_pad(a, &x, widths, number, &z); break;
    }
    case 7:
        if (!vm_tl_integer(vm, args[1], &integer) || !vm_tl_integer(vm, args[2], &axis)) return 1;
        e = eshkol_kernel_slice(a, &x, integer, axis, &z); break;
    case 8: {
        if (!vm_tl_integer(vm, args[1], &integer) || !vm_tl_integer(vm, args[2], &axis)) return 1;
        EshkolKernelTensor *parts = NULL;
        e = eshkol_kernel_split(a, &x, integer, axis, &parts);
        if (!e) for (int64_t i = integer; i-- > 0;) *result = vm_cons_value(vm, vm_tl_wrap(vm, parts+i), *result);
        break;
    }
    case 9: e = eshkol_kernel_squeeze(a, &x, &z); break;
    case 10:
        if (!vm_tl_integer(vm, args[1], &axis)) return 1;
        e = eshkol_kernel_unsqueeze(a, &x, axis, &z); break;
    case 11: {
        if (!vm_tl_integer(vm, args[0], &axis)) return 1;
        EshkolKernelTensor *ts = vm_tl_alloc(vm, (argc-1)*sizeof(*ts));
        if (!ts) { e = ESHKOL_KERNEL_MEMORY; break; }
        ts[0] = x;
        for (size_t i = 2; i < argc; ++i) if (!vm_tl_read(vm, args[i], name, ts+i-1)) return 1;
        e = eshkol_kernel_stack(a, ts, argc-1, axis, &z); break;
    }
    case 12: {
        if (args[1].type != VAL_VECTOR && args[1].type != VAL_PAIR && args[1].type != VAL_NIL) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        int n = 0; int64_t *reps = vm_extract_shape_dyn(vm, args[1], &n);
        if (!reps || (size_t)n != x.rank) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        e = eshkol_kernel_tile(a, &x, reps, &z); break;
    }
    case 13:
        if (x.count > INT_MAX) { e = ESHKOL_KERNEL_SIZE; break; }
        *result = vm_make_double_vector(vm, x.data, (int)x.count); break;
    case 14: e = eshkol_kernel_vector(a, &x, &z); break;
    case 15: e = eshkol_kernel_length(&x, &integer); *result = INT_VAL(integer); break;
    case 16: {
        if (args[0].type != VAL_TENSOR) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        int n = 0; int64_t *indices;
        if (argc == 3) indices = vm_extract_shape_dyn(vm, args[1], &n);
        else {
            if (argc-2 > INT_MAX) { e = ESHKOL_KERNEL_SIZE; break; }
            n = (int)argc-2; indices = vm_tl_alloc(vm, (size_t)n*sizeof(*indices));
            if (indices) for (int i = 0; i < n; ++i) if (!vm_tl_integer(vm, args[i+1], indices+i)) return 1;
        }
        if (!indices || !vm_tl_number(vm, args[argc-1], &number)) return 1;
        e = eshkol_kernel_set(&x, indices, (size_t)n, number);
        *result = args[0]; break;
    }
    case 17: case 18:
        if (argc == 2) {
            if (!vm_tl_integer(vm, args[1], &axis)) return 1;
            if (axis < 0) axis += (int64_t)x.rank;
            if (axis < 0) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        }
        if (argc == 2 && !x.count) break;
        e = eshkol_kernel_reduce(a, &x, op == 17 ? ESHKOL_REDUCE_ARGMAX : ESHKOL_REDUCE_ARGMIN, axis, 0, &z);
        if (!e && argc == 1) { *result = INT_VAL((int64_t)z.data[0]); z.data = NULL; } break;
    case 19: case 20:
        if (!vm_tl_number(vm, args[2], &number)) return 1;
        if (op == 19) {
            if (!vm_tl_integer(vm, args[3], &axis)) return 1;
            if (axis < 0) axis += (int64_t)x.rank;
            if (axis < 0 || (uint64_t)axis >= x.rank) { e = ESHKOL_KERNEL_ARGUMENT; break; }
        }
        e = vm_tl_reduce(vm, &x, args[1], number, axis, &z); break;
    case 21: case 22: case 23: case 24:
        if (op >= 23 && !vm_tl_read(vm, args[1], name, &y)) return 1;
        e = eshkol_kernel_moments(&x, op >= 23 ? &y : NULL, op == 21 ? 1 : op == 22 ? 0 : op-21, &number);
        *result = FLOAT_VAL(number); break;
    case 25:
        e = eshkol_kernel_cholesky(a, &x, &z);
        /* Native returns the populated lower triangle even on domain exit. */
        if (e == ESHKOL_KERNEL_DOMAIN) e = 0;
        break;
    case 26: {
        int64_t *pivots, sign;
        e = eshkol_kernel_lu(a, &x, &u, &pivots, &sign);
        if (e) break;
        e = eshkol_kernel_tensor(a, 1, x.shape, &v);
        if (e) break;
        for (size_t i = 0; i < v.count; ++i) v.data[i] = (double)pivots[i];
        *result = vm_cons_value(vm, vm_tl_wrap(vm, &u), vm_cons_value(vm, vm_tl_wrap(vm, &v), vm_cons_value(vm, INT_VAL(sign), NIL_VAL))); break;
    }
    case 27:
        e = eshkol_kernel_qr(a, &x, &u, &v);
        if (!e) *result = vm_cons_value(vm, vm_tl_wrap(vm, &u), vm_cons_value(vm, vm_tl_wrap(vm, &v), NIL_VAL)); break;
    case 28:
        if (!vm_tl_read(vm, args[1], name, &y)) return 1;
        e = eshkol_kernel_solve(a, &x, &y, &z); break;
    case 29:
        e = eshkol_kernel_svd(a, &x, &u, &y, &v);
        if (!e) *result = vm_cons_value(vm, vm_tl_wrap(vm, &u), vm_cons_value(vm, vm_tl_wrap(vm, &y), vm_cons_value(vm, vm_tl_wrap(vm, &v), NIL_VAL))); break;
    case 30: case 31: {
        size_t pcount = op == 30 ? 3 : 4, n = argc-pcount-1;
        int64_t p[4] = {0}; double *values = vm_tl_alloc(vm, n*sizeof(*values));
        if (!values) { e = ESHKOL_KERNEL_MEMORY; break; }
        for (size_t i = 0; i < pcount; ++i) if (!vm_tl_integer(vm, args[i+1], p+i)) return 1;
        for (size_t i = 0; i < n; ++i) if (!vm_tl_number(vm, args[pcount+1+i], values+i)) return 1;
        e = eshkol_kernel_fill(&x, op == 30, p, values, n); break;
    }
    case 32: e = eshkol_kernel_token_estimate(&x, &integer); *result = INT_VAL(integer); break;
    case 33: case 34: {
        char *s = NULL; e = eshkol_kernel_string(a, &x, op == 33, &s);
        if (!e) *result = vm_string_value(vm, s, (int64_t)strlen(s)); break;
    }
    default: return 0;
    }
    if (e) { if (!vm->error && !vm->handler_call_pending) vm_tl_error(vm, name, e); }
    else if (z.data) *result = !z.rank && (op == 5 || op == 20) ? FLOAT_VAL(z.data[0]) : vm_tl_wrap(vm, &z);
    return 1;
}
static int vm_tensor_linalg_ext_dispatch_stack(VM *vm, int fid) {
    if (fid < 2500 || fid >= 2550) return 0;
    if (fid >= 2535) { vm_raise_error_msg(vm, "unassigned tensor operation"); return 1; }
    Value list = vm_pop(vm), cursor = list;
    size_t n = 0;
    while (cursor.type == VAL_PAIR && is_valid_heap_ptr(vm, cursor.as.ptr)) {
        HeapObject *cell = vm->heap.objects[cursor.as.ptr];
        if (!cell || cell->type != HEAP_CONS || n >= (size_t)vm->heap.capacity) break;
        ++n; cursor = cell->cons.cdr;
    }
    if (cursor.type != VAL_NIL || n > SIZE_MAX/sizeof(Value)) {
        vm_raise_error_msg(vm, "tensor operation: expected a proper argument list"); return 1;
    }
    Value *args = vm_tl_alloc(vm, (n ? n : 1)*sizeof(*args));
    if (!args) { vm_tl_error(vm, "tensor operation", ESHKOL_KERNEL_MEMORY); return 1; }
    for (size_t i = 0; i < n; ++i) {
        HeapObject *cell = vm->heap.objects[list.as.ptr]; args[i] = cell->cons.car; list = cell->cons.cdr;
    }
    Value result = NIL_VAL;
    vm_tensor_linalg_ext_dispatch(vm, fid, n, args, &result);
    if (!vm->error && !vm->handler_call_pending) vm_push(vm, result);
    return 1;
}
#endif
