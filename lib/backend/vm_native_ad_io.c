/*
 * vm_native_ad_io.c — VM native AD, deep-equality, printer/reader,
 * exception, complex, and sqlite extern helpers (split from vm_native.c).
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

static int vm_ad_finish_weights(VM* vm, int begin, double primal, int* result) {
    AdTape* tape = (AdTape*)vm->active_tape;
    *result = -1;
    if (tape->n_edges == begin) return 1;
    *result = ad_tape_push(tape, AD_WEIGHTED_PARENTS, primal, begin, tape->n_edges, 0.0);
    if (*result >= 0) return 1;
    tape->n_edges = begin;
    vm_raise_error_msg(vm, "tensor: derivative tape allocation failed");
    return 0;
}

static int vm_ad_tensor_element(VM* vm, VmTensor* out, int64_t i,
                                int left, double dl, int right, double dr) {
    if (left < 0 && right < 0) return 1;
    AdTape* tape = (AdTape*)vm->active_tape;
    int begin = tape->n_edges, result;
    if (!ad_append_weight(tape, left, dl) || !ad_append_weight(tape, right, dr)) {
        tape->n_edges = begin;
        vm_raise_error_msg(vm, "tensor: could not record derivative edges");
        return 0;
    }
    return vm_ad_finish_weights(vm, begin, out->data[i], &result) &&
           vm_tensor_write_node(vm, out, i, result);
}

static VmTensor* vm_tensor_unary_with_tangent(VM* vm, const VmTensor* t,
                                              VmTensor* out, int fid,
                                              const char* who) {
    if (out && vm->active_tape) {
        for (int64_t i = 0; i < t->total; ++i) {
            int parent = vm_tensor_read_node(vm, t, i);
            if (parent < 0) continue;
            double slope;
            if (!vm_tensor_unary_derivative(fid, t->data[i], out->data[i], 1.0, &slope)) {
                vm_raise_error_msg(vm, who);
                return NULL;
            }
            if (!vm_ad_tensor_element(vm, out, i, parent, slope, -1, 0.0)) return NULL;
        }
    }
    if (!out || !vm_tensor_has_tangent(t)) return out;
    VmRegionStack* rs = &vm->heap.regions;
    if (vm_tensor_has_series(t)) {
        if (!vm_tensor_init_dual_carrier(vm, out)) {
            vm_raise_error_msg(vm, who);
            return NULL;
        }
        for (int64_t i = 0; i < t->total; ++i) {
            VmDual x = vm_tensor_dual_elem(t, i);
            VmDual* r = vm_dual_apply_unary_fid(rs, &x, fid);
            if (!r) {
                vm_raise_error_msg(vm, who);
                return NULL;
            }
            vm_tensor_store_dual(out, i, r);
        }
        return out;
    }
    VmTensor* tangent = vm_tensor_new(rs, t->shape, t->n_dims);
    if (!tangent) return NULL;
    for (int64_t i = 0; i < t->total; ++i) {
        double x = t->data[i];
        double dx = t->dual_data ? t->dual_data[i].tangent : 0.0;
        double d = 0.0;
        if (!vm_tensor_unary_derivative(fid, x, out->data[i], dx, &d)) {
            vm_raise_error_msg(vm, who);
            return NULL;
        }
        tangent->data[i] = d;
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

static VmTensor* vm_tensor_softmax_with_tangent(VM* vm, const VmTensor* t,
                                                VmTensor* out) {
    if (out && vm->active_tape) {
        AdTape* tape = (AdTape*)vm->active_tape;
        int64_t width = t->n_dims ? t->shape[t->n_dims - 1] : t->total;
        /* dy_i = y_i (dx_i - sum_j y_j dx_j). Share the weighted sum
         * within the row instead of constructing a quadratic Jacobian. */
        for (int64_t base = 0; width > 0 && base < t->total; base += width) {
            int begin = tape->n_edges, center;
            for (int64_t i = base; i < base + width; ++i) {
                if (!ad_append_weight(tape, vm_tensor_read_node(vm, t, i), out->data[i])) {
                    tape->n_edges = begin;
                    vm_raise_error_msg(vm, "softmax: derivative tape allocation failed");
                    return NULL;
                }
            }
            if (!vm_ad_finish_weights(vm, begin, 0.0, &center)) return NULL;
            if (center < 0) continue;
            for (int64_t i = base; i < base + width; ++i) {
                if (!vm_ad_tensor_element(vm, out, i, vm_tensor_read_node(vm, t, i),
                                          out->data[i], center, -out->data[i])) return NULL;
            }
        }
    }
    if (!out || !vm_tensor_has_tangent(t)) return out;
    int64_t width = t->n_dims ? t->shape[t->n_dims - 1] : t->total;
    if (width <= 0) width = 1;
    if (vm_tensor_has_series(t)) {
        /* ADR-0057: full nested/higher-order softmax over VmDual carriers. */
        VmRegionStack* rs = &vm->heap.regions;
        if (!vm_tensor_init_dual_carrier(vm, out)) {
            vm_raise_error_msg(vm, "softmax: could not allocate nested derivative carrier");
            return NULL;
        }
        for (int64_t base = 0; base < t->total; base += width) {
            int64_t row_len = (base + width <= t->total) ? width : (t->total - base);
            double row_max = t->data[base];
            for (int64_t j = 1; j < row_len; ++j)
                if (t->data[base + j] > row_max) row_max = t->data[base + j];
            VmDual shift;
            memset(&shift, 0, sizeof(shift));
            shift.primal = row_max;
            VmDual* sum = vm_dual_make(rs, 0.0, 0.0);
            for (int64_t j = 0; j < row_len && sum; ++j) {
                VmDual x = vm_tensor_dual_elem(t, base + j);
                VmDual* shifted = vm_dual_sub(rs, &x, &shift);
                VmDual* ex = shifted ? vm_dual_exp(rs, shifted) : NULL;
                if (!ex) { sum = NULL; break; }
                vm_tensor_store_dual(out, base + j, ex);
                sum = vm_dual_add(rs, sum, ex);
            }
            if (!sum) {
                vm_raise_error_msg(vm, "softmax: could not propagate nested derivative");
                return NULL;
            }
            for (int64_t j = 0; j < row_len; ++j) {
                VmDual* p = vm_dual_div(rs, &out->dual_data[base + j], sum);
                if (!p) {
                    vm_raise_error_msg(vm, "softmax: could not propagate nested derivative");
                    return NULL;
                }
                vm_tensor_store_dual(out, base + j, p);
            }
        }
        return out;
    }
    VmTensor* tangent = vm_tensor_new(&vm->heap.regions, t->shape, t->n_dims);
    if (!tangent) return NULL;
    for (int64_t base = 0; base < t->total; base += width) {
        double dot = 0.0;
        for (int64_t j = 0; j < width && base + j < t->total; ++j) {
            double dx = t->dual_data ? t->dual_data[base + j].tangent : 0.0;
            dot += out->data[base + j] * dx;
        }
        for (int64_t j = 0; j < width && base + j < t->total; ++j) {
            double dx = t->dual_data ? t->dual_data[base + j].tangent : 0.0;
            tangent->data[base + j] = out->data[base + j] * (dx - dot);
        }
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

/* Broadcast-aware tangent rules for tensor-pow/max/min.  Ties follow the
 * existing native rule: maximum/minimum select the second operand when equal. */
static int vm_tensor_binary_reverse(VM* vm, const VmTensor* a, const VmTensor* b,
                                    VmTensor* out, int fid) {
    AdTape* tape = (AdTape*)vm->active_tape;
    if (!out || !tape) return out != NULL;
    int64_t* indices = vm_tensor_dim_scratch(&vm->heap.regions, out->n_dims);
    if (!indices) { vm_raise_error_msg(vm, "tensor: derivative index allocation failed"); return 0; }
    for (int64_t i = 0; i < out->total; ++i) {
        int64_t ai = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                            a->shape, a->n_dims, a->strides, indices);
        int64_t bi = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                            b->shape, b->n_dims, b->strides, indices);
        int left = vm_tensor_read_node(vm, a, ai), right = vm_tensor_read_node(vm, b, bi);
        if (left < 0 && right < 0) continue;
        double x = a->data[ai], y = b->data[bi];
        if (fid == 446 || fid == 447) {
            /* Native extrema select the right operand on a tie. */
            int chosen = (fid == 446 ? x > y : x < y) ? left : right;
            if (!vm_tensor_write_node(vm, out, i, chosen)) return 0;
        } else if (fid == 445) {
            if (right >= 0 && x <= 0.0) {
                vm_raise_error_msg(vm, "tensor-pow: derivative with respect to exponent requires a positive base");
                return 0;
            }
            if (left >= 0 && x < 0.0 && floor(y) != y) {
                vm_raise_error_msg(vm, "tensor-pow: derivative domain requires a positive base or constant integer exponent");
                return 0;
            }
            double dx = left < 0 ? 0.0 : (x == 0.0 ? (y == 1.0 ? 1.0 : 0.0)
                                                      : y * pow(x, y - 1.0));
            double dy = right < 0 ? 0.0 : out->data[i] * log(x);
            if (!vm_ad_tensor_element(vm, out, i, left, dx, right, dy)) return 0;
        } else if (fid == 444) {
            /* Use the same scalar division rule as the native backend for
             * rounding and exponent-range handling on the denominator. */
            if (left < 0) left = ad_const(tape, x);
            if (right < 0) right = ad_const(tape, y);
            int result = left < 0 || right < 0 ? -1 : ad_div(tape, left, right);
            if (result < 0) { vm_raise_error_msg(vm, "tensor-div: tape allocation failed"); return 0; }
            if (!vm_tensor_write_node(vm, out, i, result)) return 0;
        } else {
            double dl = fid == 443 ? y : 1.0;
            double dr = fid == 443 ? x : (fid == 442 ? -1.0 : 1.0);
            if (!vm_ad_tensor_element(vm, out, i, left, dl, right, dr)) return 0;
        }
    }
    return 1;
}

static VmTensor* vm_tensor_binary_special_tangent(VM* vm, const VmTensor* a,
                                                  const VmTensor* b, VmTensor* out,
                                                  int fid) {
    if (!out || (!vm_tensor_has_tangent(a) && !vm_tensor_has_tangent(b))) return out;
    VmRegionStack* rs = &vm->heap.regions;
    if (vm_tensor_has_series(a) || vm_tensor_has_series(b)) {
        /* ADR-0057: full nested/higher-order tensor-pow/max/min over VmDual carriers. */
        if (!vm_tensor_init_dual_carrier(vm, out)) return NULL;
        int64_t* indices = vm_tensor_dim_scratch(rs, out->n_dims);
        if (!indices) return NULL;
        for (int64_t i = 0; i < out->total; ++i) {
            int64_t ai = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                                a->shape, a->n_dims, a->strides, indices);
            int64_t bi = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                                b->shape, b->n_dims, b->strides, indices);
            VmDual da = vm_tensor_dual_elem(a, ai);
            VmDual db = vm_tensor_dual_elem(b, bi);
            VmDual* res = NULL;
            if (fid == 445) {
                res = vm_dual_pow_active(rs, &da, &db);
            } else if (fid == 446) {
                res = (da.primal > db.primal) ? &da : &db;
            } else {
                res = (da.primal < db.primal) ? &da : &db;
            }
            if (!res) {
                vm_raise_error_msg(vm, "tensor binary op: nested derivative domain or allocation failure");
                return NULL;
            }
            vm_tensor_store_dual(out, i, res);
        }
        return out;
    }
    VmTensor* tangent = vm_tensor_new(rs, out->shape, out->n_dims);
    int64_t* indices = vm_tensor_dim_scratch(rs, out->n_dims);
    if (!tangent || !indices) return NULL;
    for (int64_t i = 0; i < out->total; ++i) {
        int64_t ai = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                             a->shape, a->n_dims, a->strides, indices);
        int64_t bi = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                             b->shape, b->n_dims, b->strides, indices);
        double da = a->dual_data ? a->dual_data[ai].tangent : 0.0;
        double db = b->dual_data ? b->dual_data[bi].tangent : 0.0;
        double av = a->data[ai], bv = b->data[bi];
        if (fid == 445) {
            if (db != 0.0) {
                if (av <= 0.0) {
                    vm_raise_error_msg(vm, "tensor-pow: derivative with respect to exponent requires a positive base");
                    return NULL;
                }
                tangent->data[i] = out->data[i] * (db * log(av) + bv * da / av);
            } else if (av == 0.0) {
                /* For a constant positive integer exponent, d(0^n)=0. */
                tangent->data[i] = (bv > 1.0 && floor(bv) == bv) ? 0.0 :
                    (bv == 1.0 ? da : 0.0);
            } else if (av < 0.0 && floor(bv) == bv) {
                /* Integer powers have a real derivative at negative bases. */
                tangent->data[i] = bv * pow(av, bv - 1.0) * da;
            } else if (av > 0.0) {
                tangent->data[i] = bv * pow(av, bv - 1.0) * da;
            } else {
                vm_raise_error_msg(vm, "tensor-pow: derivative domain requires a positive base or constant integer exponent");
                return NULL;
            }
        } else if (fid == 446) {
            tangent->data[i] = av > bv ? da : db;
        } else {
            tangent->data[i] = av < bv ? da : db;
        }
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

/**
 * @brief SW-26: `(vector-ref t idx)` where `t` is a HEAP_TENSOR, not a
 *         HEAP_VECTOR — e.g. the tensor `fg-marginal` returns. Before this
 *         fix every vector-ref call site (native cases 219/OP_VEC_REF/
 *         lbl_VEC_REF) matched only VAL_VECTOR and silently answered `()`
 *         for anything else, even though `display` on the same tensor value
 *         formats it correctly (the value itself is fine; only indexed
 *         access was missing the arm).
 *
 * Mirrors CollectionCodegen::vectorRef's native-codegen tensor dispatch
 * (collection_codegen.cpp) exactly: a tensor of rank <= 1 bounds-checks
 * `idx` against the total element count and answers the scalar element; a
 * tensor of rank > 1 bounds-checks `idx` against shape[0] (row count) and
 * answers a view of rank n_dims-1 that shares the source's backing store
 * (vm_tensor_slice — no copy), exactly like indexing the first axis of a
 * nested vector would.
 *
 * On success PUSHES the result and returns 1. On an out-of-range index this
 * RAISES a catchable "vector-ref: index out of bounds" error and returns 0
 * without pushing. `vm_tensor_operand` returning NULL without having raised
 * (the corrupted-heap-pointer sentinel case) is likewise a silent "return 0,
 * push nothing" per its own documented contract above.
 */
static Value vm_make_taylor_val(VM* vm, VmDual* tower);   /* defined below */

/** @brief The ONE element reader for a tensor slot (ADR-0020 amendment 2).
 *
 * A tensor carrying dual_data holds a whole forward-mode carrier per slot --
 * a first-order dual or a Taylor tower, with any exact halves. The element is
 * returned as that carrier, copied so a later store into the slot cannot
 * change a value already read. Rebuilding it from primal/tangent (as the
 * tensor-ref native once did) dropped a tower's higher coefficients and its
 * exactness (SW-197). A plain tensor's slot is its f64. */
static Value vm_exact_rational_val(VM* vm, VmRational* r);

static Value vm_tensor_element_value(VM* vm, const VmTensor* t, int64_t flat) {
    if (t->dual_data) {
        VmDual* copy = (VmDual*)vm_alloc(&vm->heap.regions, sizeof(VmDual));
        if (!copy) { vm->error = 1; return NIL_VAL; }
        *copy = t->dual_data[flat];
        return vm_make_taylor_val(vm, copy);
    }
    if (t->dtype == VM_TENSOR_DTYPE_EXACT && t->exact_data && t->exact_data[flat]) {
        return vm_exact_rational_val(vm, t->exact_data[flat]);
    }
    return FLOAT_VAL(t->data[flat]);
}

/* Tensor operations can read a rectangular Scheme vector as a dense tensor.
 * Its numbers are copied on coercion, but reverse-mode variable nodes belong
 * to the original vector slots. Resolve the validated flat offset back to the
 * leaf slot; this works for both scalar and multi-index reads. */
static int vm_tensor_operand_node(VM* vm, Value operand, const VmTensor* t, int64_t flat) {
    if (operand.type == VAL_TENSOR) return vm_tensor_read_node(vm, t, flat);
    if (operand.type != VAL_VECTOR) return -1;
    for (int axis = 0; axis < t->n_dims; ++axis) {
        int index = (int)(flat / t->strides[axis]);
        if (axis == t->n_dims - 1)
            return heap_ad_indexed_node(&vm->heap, operand.as.ptr, vm->ad_tape_generation, index);
        VmVector* vector = (VmVector*)vm->heap.objects[operand.as.ptr]->opaque.ptr;
        operand = vector->items[index];
        flat %= t->strides[axis];
    }
    return -1;
}

static void vm_push_tensor_read(VM* vm, Value operand, const VmTensor* t, int64_t flat) {
    Value element = vm_tensor_element_value(vm, t, flat);
    if (vm->error) return;
    if (vm->active_tape && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = vm_tensor_operand_node(vm, operand, t, flat);
    vm_push(vm, element);
}

static int vm_vecref_tensor_path(VM* vm, Value tensor_val, Value idx_val) {
    /* An element read keeps the element's derivative carrier (SW-186). */
    VmTensor* t = vm_tensor_operand_carrier(vm, tensor_val, "vector-ref");
    if (!t) return 0;
    int64_t idx = (int64_t)as_number(idx_val);
    if (t->n_dims <= 1) {
        if (idx < 0 || idx >= t->total) {
            vm_raise_error_msg(vm, "vector-ref: index out of bounds");
            return 0;
        }
        vm_push_tensor_read(vm, tensor_val, t, idx);
        return 1;
    }
    if (idx < 0 || idx >= t->shape[0]) {
        vm_raise_error_msg(vm, "vector-ref: index out of bounds");
        return 0;
    }
    VmTensor* row = vm_tensor_slice(&vm->heap.regions, t, idx);
    if (!row) {
        vm_raise_error_msg(vm, "vector-ref: index out of bounds");
        return 0;
    }
    int32_t p = heap_alloc(&vm->heap);
    if (p < 0) { vm->error = 1; return 0; }
    vm->heap.objects[p]->type = HEAP_TENSOR;
    vm->heap.objects[p]->opaque.ptr = row;
    vm_push(vm, (Value){.type = VAL_TENSOR, .as.ptr = p});
    return 1;
}

/**
 * @brief SW-26 sibling: `(vector-set! t idx val)` where `t` is a HEAP_TENSOR.
 *
 * Mirrors CollectionCodegen::vectorSet's tensor path: unlike vector-ref,
 * native does NOT special-case N-D row addressing here — `idx` is always
 * bounds-checked against the FLAT total element count regardless of rank,
 * and the value is converted to the slot's double by vm_tensor_slot_value(),
 * the VM half of the ADR-0020 slot store boundary (a value with no
 * real-number representation raises instead of being stored as 0.0).
 *
 * Returns 1 on success (caller still pushes the void result, matching the
 * VAL_VECTOR path's convention). On an out-of-range index this RAISES a
 * catchable "vector-set!: index out of bounds" error and returns 0.
 */
static int vm_vecset_tensor_path(VM* vm, Value tensor_val, Value idx_val, Value val, int node) {
    VmTensor* t = vm_tensor_operand(vm, tensor_val, "vector-set!");
    if (!t) return 0;
    int64_t idx = (int64_t)as_number(idx_val);
    if (idx < 0 || idx >= t->total) {
        vm_raise_error_msg(vm, "vector-set!: index out of bounds");
        return 0;
    }
    double slot = 0.0;
    if (!vm_tensor_slot_value(vm, val, &slot)) {
        vm_raise_error_msg(vm, "vector-set!: value has no representation in a numeric "
                               "tensor slot (a tensor-backed vector holds real numbers only)");
        return 0;
    }
    if (!vm_tensor_write_node(vm, t, idx, node)) return 0;
    t->data[idx] = slot;
    return 1;
}

/**
 * @brief SW-26 sibling: `(vector-length t)` where `t` is a HEAP_TENSOR.
 * Mirrors CollectionCodegen::vectorLength's tensor path: the flat total
 * element count, not shape[0]. Silently answers 0 for a malformed operand,
 * matching vector-length's existing non-VAL_VECTOR fallback (this builtin
 * has never raised on a type mismatch).
 */
static int64_t vm_veclen_tensor_path(VM* vm, Value tensor_val) {
    VmTensor* t = vm_tensor_operand(vm, tensor_val, "vector-length");
    return t ? t->total : 0;
}

/* quantum-random / -int / -range (dispatch cases 1860-1862 below) used to be
 * backed by a VM-only xorshift64* PRNG that was numerically divergent from
 * the eshkol_qrng_* generator the LLVM AOT/JIT backend used for the same
 * builtins (docs/design/MOONLAB_INTEGRATION.md Section 3.2 flagged this as a
 * cross-backend honesty problem: same builtin name, different numbers,
 * neither one real quantum entropy). Fixed by routing the VM dispatch
 * through the SAME eshkol_qrng_uint64() / eshkol_qrng_double() entry points
 * (lib/quantum/quantum_rng_wrapper.c, included via eshkol_vm.c) that the
 * LLVM backend calls - see that file's honesty notice for what source is
 * actually active (classical fallback by default and on WASM; Moonlab's
 * Bell-verified QRNG when built with -DESHKOL_QUANTUM_ENABLED=ON). */

/* Runtime host-native registry. Compile-time fids stay in the static switch
 * below; fids >= ESHKOL_VM_HOST_NATIVE_BASE are looked up here by slot index
 * (slot = fid - ESHKOL_VM_HOST_NATIVE_BASE). */
#ifndef ESHKOL_VM_HOST_NATIVE_BASE
#define ESHKOL_VM_HOST_NATIVE_BASE 100000
#endif

#ifndef ESHKOL_VM_NATIVE_POLICY_DESKTOP
#define ESHKOL_VM_NATIVE_POLICY_DESKTOP 0
#endif

#ifndef ESHKOL_VM_NATIVE_POLICY_HOST_ONLY
#define ESHKOL_VM_NATIVE_POLICY_HOST_ONLY 1
#endif

#define VM_HOST_NATIVE_MAX 64
#define VM_HOST_NATIVE_NAME_MAX 128

#ifndef ESHKOL_BACKEND_VM_H
typedef int (*eshkol_vm_host_native_fn)(VM* vm);
typedef struct EshkolVmHostNative {
    const char* name;
    eshkol_vm_host_native_fn fn;
} EshkolVmHostNative;
#endif

static eshkol_vm_host_native_fn g_host_natives[VM_HOST_NATIVE_MAX];
static char g_host_native_names[VM_HOST_NATIVE_MAX][VM_HOST_NATIVE_NAME_MAX];
static int g_host_native_count = 0;

/** @brief True if `name` is non-NULL, non-empty, and fits within the fixed
 *         VM_HOST_NATIVE_NAME_MAX buffer. */
static int vm_host_native_name_is_valid(const char* name) {
    if (!name) return 0;
    size_t name_len = strlen(name);
    return name_len > 0 && name_len < VM_HOST_NATIVE_NAME_MAX;
}

/** @brief Tombstone a host-native registry slot (clear function pointer and name). */
static void vm_host_native_clear_slot(int slot) {
    g_host_natives[slot] = NULL;
    g_host_native_names[slot][0] = '\0';
}

/** @brief Populate a host-native registry slot with a function pointer and its name. */
static void vm_host_native_copy_slot(int slot,
                                     const char* name,
                                     eshkol_vm_host_native_fn fn) {
    size_t name_len = strlen(name);
    g_host_natives[slot] = fn;
    memcpy(g_host_native_names[slot], name, name_len + 1);
}

/** @brief Replace the entire host-native function registry with `entries`
 *         (rejecting the call on any duplicate name, NULL fn, or invalid
 *         name, or if `count` exceeds VM_HOST_NATIVE_MAX). Used by embedders
 *         to expose custom native functions to Eshkol bytecode via fids
 *         >= ESHKOL_VM_HOST_NATIVE_BASE. Returns 0 on success, -1 on
 *         validation failure (leaving the existing registry untouched). */
int eshkol_vm_install_host_natives(const EshkolVmHostNative* entries, int count) {
    if (count < 0 || count > VM_HOST_NATIVE_MAX) return -1;
    if (count > 0 && !entries) return -1;

    for (int i = 0; i < count; i++) {
        if (!entries[i].fn || !vm_host_native_name_is_valid(entries[i].name)) return -1;
        for (int j = 0; j < i; j++) {
            if (strcmp(entries[i].name, entries[j].name) == 0) return -1;
        }
    }

    for (int i = 0; i < VM_HOST_NATIVE_MAX; i++) {
        vm_host_native_clear_slot(i);
    }
    for (int i = 0; i < count; i++) {
        vm_host_native_copy_slot(i, entries[i].name, entries[i].fn);
    }
    g_host_native_count = count;
    return 0;
}

/** @brief Remove all registered host-native functions. */
void eshkol_vm_clear_host_natives(void) {
    for (int i = 0; i < VM_HOST_NATIVE_MAX; i++) {
        vm_host_native_clear_slot(i);
    }
    g_host_native_count = 0;
}

/** @brief Maximum number of host-native functions that can be registered at once. */
int eshkol_vm_host_native_capacity(void) {
    return VM_HOST_NATIVE_MAX;
}

/** @brief Current number of registered host-native functions (including any tombstoned slots below it). */
int eshkol_vm_host_native_count(void) {
    return g_host_native_count;
}

/** @brief Register a single named host-native function, reusing a
 *         tombstoned slot if available to preserve dense/stable slot
 *         indices (bytecode fids encode the slot directly). Returns the
 *         assigned slot index, or -1 on a duplicate name, invalid name, or
 *         if the registry is full. */
int eshkol_vm_register_host_native(const char* name, eshkol_vm_host_native_fn fn) {
    if (!fn || !vm_host_native_name_is_valid(name)) return -1;
    /* Tombstone-aware lookup: a tombstoned slot has fn == NULL and an empty
     * name; live slots cannot duplicate `name`. */
    for (int i = 0; i < g_host_native_count; i++) {
        if (g_host_natives[i] && strcmp(g_host_native_names[i], name) == 0) return -1;
    }
    /* Prefer a tombstoned slot to preserve dense indexing and keep the table
     * within capacity. Stable slot indices are essential because bytecode
     * encodes the fid as ESHKOL_VM_HOST_NATIVE_BASE + slot. */
    int slot = -1;
    for (int i = 0; i < g_host_native_count; i++) {
        if (g_host_natives[i] == NULL) { slot = i; break; }
    }
    if (slot < 0) {
        if (g_host_native_count >= VM_HOST_NATIVE_MAX) return -1;
        slot = g_host_native_count++;
    }
    vm_host_native_copy_slot(slot, name, fn);
    return slot;
}

/** @brief Tombstone a previously-registered host-native slot. Returns 0 on
 *         success, -1 if the slot is out of range or already empty. */
int eshkol_vm_unregister_host_native(int slot) {
    if (slot < 0 || slot >= g_host_native_count) return -1;
    if (g_host_natives[slot] == NULL) return -1;
    vm_host_native_clear_slot(slot);
    return 0;
}

/** @brief Host-native FFI helper: pop the top VM stack value and coerce it to
 *         an int64 (accepting VAL_INT, VAL_FLOAT truncation, or VAL_BOOL as
 *         0/1). Returns -1 on a VM error or unsupported type. */
int eshkol_vm_host_pop_int64(VM* vm, int64_t* out) {
    if (!vm || !out) return -1;
    Value v = vm_pop(vm);
    if (vm->error) return -1;
    if (v.type == VAL_INT) { *out = v.as.i; return 0; }
    if (v.type == VAL_FLOAT) { *out = (int64_t)v.as.f; return 0; }
    if (v.type == VAL_BOOL) { *out = v.as.b ? 1 : 0; return 0; }
    return -1;
}

/** @brief Host-native FFI helper: push an int64 onto the VM stack as an
 *         INT_VAL. Returns -1 if the push failed to grow the stack by exactly one. */
int eshkol_vm_host_push_int64(VM* vm, int64_t value) {
    if (!vm) return -1;
    int32_t before = vm->sp;
    vm_push(vm, INT_VAL(value));
    return (!vm->error && vm->sp == before + 1) ? 0 : -1;
}

/** @brief Host-native FFI helper: pop the top VM stack value and coerce it to
 *         a double (accepting VAL_FLOAT, VAL_INT, or VAL_BOOL as 0.0/1.0).
 *         Returns -1 on a VM error or unsupported type. */
/** @brief Record a host store into a heap object the VM did not mediate, so the
 *         next region exit marks from the whole heap (see vm.h). */
void eshkol_vm_host_note_mutation(VM* vm) {
    if (vm) heap_note_unbarriered(&vm->heap);
}

int eshkol_vm_host_pop_double(VM* vm, double* out) {
    if (!vm || !out) return -1;
    Value v = vm_pop(vm);
    if (vm->error) return -1;
    if (v.type == VAL_FLOAT) { *out = v.as.f; return 0; }
    if (v.type == VAL_INT)   { *out = (double)v.as.i; return 0; }
    if (v.type == VAL_BOOL)  { *out = v.as.b ? 1.0 : 0.0; return 0; }
    return -1;
}

/** @brief Host-native FFI helper: push a double onto the VM stack as a FLOAT_VAL. */
int eshkol_vm_host_push_double(VM* vm, double value) {
    if (!vm) return -1;
    int32_t before = vm->sp;
    vm_push(vm, FLOAT_VAL(value));
    return (!vm->error && vm->sp == before + 1) ? 0 : -1;
}

/** @brief Invoke a user closure as part of an AD operation and account for
 *         the actual primal evaluation performed by this VM backend. */
static Value vm_ad_call_closure(VM* vm, Value closure, Value* args, int argc) {
    if (!vm) return NIL_VAL;
    vm->ad_primal_calls++;
    /* Every AD operator calls the differentiated function through here, so
     * this is the one place the live-pass count (ADR-0027 section 3) is
     * kept. A raise that escapes the call restores it from the native-escape
     * snapshot in vm_run. */
    int live = vm->ad_live_passes;
    vm->ad_live_passes = live + 1;
    Value result = vm_call_closure_from_native(vm, closure, args, argc);
    vm->ad_live_passes = live;
    return result;
}

static Value vm_ad_call_closure_traced(VM* vm, Value closure, Value* args,
                                       int argc, int* result_ad_node) {
    if (!vm) { if (result_ad_node) *result_ad_node = -1; return NIL_VAL; }
    vm->ad_primal_calls++;
    int live = vm->ad_live_passes;
    vm->ad_live_passes = live + 1;
    Value result = vm_call_closure_from_native_traced(
        vm, closure, args, argc, result_ad_node);
    vm->ad_live_passes = live;
    return result;
}

/** @brief Recover a closure's declared fixed-argument arity via the VM's
 *         func_pc -> arity map (built from the compiled chunk / ESKB module
 *         function table).  Returns -1 when the callable is not a closure or
 *         its arity was not recorded (e.g. an anonymous lambda that never
 *         entered the entry table); callers treat -1 as "spread the point".
 *         This mirrors the native codegen reading the closure's input_arity so
 *         `gradient` expands a point to a callable's true signature. */
static int vm_closure_arity(VM* vm, Value f) {
    if (!vm || f.type != VAL_CLOSURE || f.as.ptr < 0 || f.as.ptr >= vm->heap.capacity)
        return -1;
    HeapObject* cl = vm->heap.objects[f.as.ptr];
    if (!cl || cl->type != HEAP_CLOSURE) return -1;
    return cl->closure.arity;   /* -1 when unknown */
}

/** @brief Allocate a Scheme vector (VAL_VECTOR) holding @p n inexact gradient
 *         components.  Gradient vectors are double carriers even when a
 *         component happens to be integral, matching the native vector AD
 *         result and preserving outer mixed-mode tangents.  Used
 *         to return a gradient as a first-class vector rather than a tensor,
 *         so `vref`/`vector?` behave exactly as on the native path. */
static Value vm_make_double_vector(VM* vm, const double* data, int n) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vec) { vm->error = 1; return NIL_VAL; }
    vec->len = n;
    vec->cap = n;
    vec->items = n ? (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value)) : NULL;
    if (n && !vec->items) { vm->error = 1; return NIL_VAL; }
    for (int i = 0; i < n; i++) vec->items[i] = FLOAT_VAL(data[i]);
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vec;
    return (Value){ .type = VAL_VECTOR, .as.ptr = ptr };
}

static Value vm_make_value_vector(VM* vm, const Value* data, int n) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vec) { vm->error = 1; return NIL_VAL; }
    vec->len = n;
    vec->cap = n;
    vec->items = n ? (Value*)vm_alloc(&vm->heap.regions,
                                       (size_t)n * sizeof(Value)) : NULL;
    if (n && !vec->items) { vm->error = 1; return NIL_VAL; }
    for (int i = 0; i < n; i++) vec->items[i] = data[i];
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vec;
    return (Value){ .type = VAL_VECTOR, .as.ptr = ptr };
}

/** @brief The exact rational for an exact VM numeric Value, or NULL when the
 *         value is inexact (a flonum) or is not a number.
 *
 * SW-85. This is the SEED side of VM AD exactness. Before it, every AD entry
 * point read its point through as_number_vm(), which correctly unwraps a
 * rational to a double — the only thing a `double` carrier can accept — and
 * that coercion is where `(derivative (lambda (x) (* x x)) 1/3)` stopped being
 * 2/3 and became 0.6666666666666666. Native's exact tier accepts fixnum,
 * bignum and ratnum points alike, so all three are handled here; anything else
 * answers NULL and the caller keeps its existing double path unchanged. */
static VmRational* vm_exact_rational_of(VM* vm, Value v) {
    if (!vm) return NULL;
    if (v.type == VAL_INT)
        return vm_rational_from_int(vm_active_arena(&vm->heap.regions), v.as.i);
    if (v.type == VAL_RATIONAL) {
        if (!is_heap_type(vm, v, HEAP_RATIONAL)) return NULL;
        return (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    }
    if (v.type == VAL_BIGNUM) {
        if (!is_heap_type(vm, v, HEAP_BIGNUM)) return NULL;
        VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!b) return NULL;
        return vm_rational_from_bignum(&vm->heap.regions, b);
    }
    return NULL;
}

/** @brief Push an exact rational as a VM Value, normalizing an integral
 *         rational (denominator 1) to VAL_INT so that `(derivative sq 2)`
 *         answers 4 rather than 4/1 — the same normalization the rest of the
 *         VM's numeric surface performs. Answers 0 on failure so the caller
 *         can fall back. */
static Value vm_exact_rational_val(VM* vm, VmRational* r) {
    if (!r) return NIL_VAL;
    if (!r->is_big && r->denom == 1) return INT_VAL(r->num);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_RATIONAL;
    vm->heap.objects[ptr]->opaque.ptr = r;
    return (Value){.type = VAL_RATIONAL, .as.ptr = ptr};
}

static int vm_push_exact_rational(VM* vm, VmRational* r) {
    Value v = vm_exact_rational_val(vm, r);
    if (v.type == VAL_NIL) return 0;
    vm_push(vm, v);
    return 1;
}

/** @brief Lift a scalar VM value into the dual operand shape.
 *
 * A scalar combined with an exact dual is an exact constant, not an inexact
 * double.  Keeping that distinction here makes ordinary bytecode arithmetic
 * obey the same exactness rule as the explicitly seeded derivative path. */
static VmDual vm_dual_operand(VM* vm, Value v) {
    VmDual d = {0};
    d.primal = as_number_vm(vm, v);
    d.tangent = 0.0;
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && v.as.ptr < vm->heap.capacity &&
        vm->heap.objects[v.as.ptr]) {
        VmDual* stored = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (stored) return *stored;
    }
    VmRational* exact = vm_exact_rational_of(vm, v);
    if (exact) {
        d.eprimal = exact;
        d.etangent = vm_rational_from_int(vm_active_arena(&vm->heap.regions), 0);
    }
    return d;
}

/** @brief Allocate a forward-mode dual number (primal + tangent*epsilon) as a
 *         heap-boxed VAL_DUAL, so gradient's dual passes seed a coordinate. */
static Value vm_make_dual_val(VM* vm, double primal, double tangent) {
    VmDual* d = vm_dual_make(&vm->heap.regions, primal, tangent);
    if (!d) return FLOAT_VAL(0);
    int32_t dp = heap_alloc(&vm->heap);
    if (dp < 0) { vm->error = 1; return FLOAT_VAL(0); }
    vm->heap.objects[dp]->type = HEAP_DUAL;
    vm->heap.objects[dp]->opaque.ptr = d;
    return (Value){ .type = VAL_DUAL, .as.ptr = dp };
}

/** @brief Box a Taylor carrier in the VM's existing dual envelope. */
static Value vm_make_taylor_val(VM* vm, VmDual* tower) {
    if (!tower) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_DUAL;
    vm->heap.objects[ptr]->opaque.ptr = tower;
    return (Value){.type = VAL_DUAL, .as.ptr = ptr};
}

/* The exact tangent sidecar is authoritative while an exact scalar gradient is
 * being read back. Ordinary derivative-n nesting intentionally retains the
 * documented inexact mixed-carrier behavior. */
static int vm_exact_gradient_readback;
static int vm_taylor_active_depth;

/** @brief Read the tangent (derivative component) of a dual-number result,
 *         or 0.0 if the callable returned a constant (non-dual) value. */
static double vm_dual_tangent_of(VM* vm, Value v) {
    if (v.type == VAL_DUAL && v.as.ptr >= 0) {
        VmDual* rd = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return rd ? rd->tangent : 0.0;
    }
    return 0.0;
}

/* ── Vector-field output components, exactly ──
 *
 * div(F) and curl(F) are built from the SAME quantity: the tangent of output
 * component i after F has been called with component j of the point seeded.
 * Both used to reach that quantity through a central difference at h = 1e-7
 * — measurably, `curl` returned
 * #(1.1102230246251565e-09 -3.3306690738754696e-09 0) for a gradient field
 * whose curl is exactly zero. That is the cancellation noise of the step, not
 * a derivative.
 *
 * The forward dual already carries the answer when F returns a list or a
 * vector: each element is a VmDual and its tangent IS the partial. A plain
 * numeric element is equally exact — a component that does not depend on the
 * seeded variable has partial 0, which is precisely what a non-dual result
 * means here.
 *
 * The one shape the carrier cannot express is a TENSOR-returning field:
 * VmTensor::data is a bare double*, so packing dual components into a tensor
 * drops every tangent at construction. That is reported, not approximated —
 * the same ruling ESH-0369 applied to nested derivatives, for the same
 * reason: a named limitation is honest and a fabricated number is not.
 *
 * @return 1 when @p out_tangent holds the exact partial, 0 when the result
 *         shape cannot carry a tangent at all.
 */
static int vm_ad_field_component_tangent(VM* vm, Value result, int i,
                                         double* out_tangent) {
    if (!out_tangent) return 0;
    *out_tangent = 0.0;

    if (result.type == VAL_PAIR) {
        Value cur = result;
        for (int k = 0; k < i && cur.type == VAL_PAIR; k++) {
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (cur.type != VAL_PAIR) return 1;   /* short field: absent component is 0 */
        *out_tangent = vm_dual_tangent_of(vm, vm->heap.objects[cur.as.ptr]->cons.car);
        return 1;
    }

    if (result.type == VAL_VECTOR && result.as.ptr >= 0) {
        VmVector* vv = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (!vv || !vv->items || i >= vv->len) return 1;
        *out_tangent = vm_dual_tangent_of(vm, vv->items[i]);
        return 1;
    }

    if (result.type == VAL_TENSOR && result.as.ptr >= 0) {
        VmTensor* tt = (VmTensor*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (!tt || i >= tt->total) return 1;
        *out_tangent = tt->dual_data ? tt->dual_data[i].tangent : 0.0;
        return 1;
    }

    /* Scalar-valued field: only component 0 exists; the rest are 0. */
    if (i == 0) *out_tangent = vm_dual_tangent_of(vm, result);
    return 1;
}

/** @brief The one diagnostic both div and curl raise when the field's result
 *         shape cannot carry a tangent. Named in one place so the two
 *         operators cannot drift apart in what they tell a caller. */
static void vm_ad_raise_tensor_field_unsupported(VM* vm, const char* op) {
    (void)op;
    vm_raise_error_msg(vm,
        "divergence/curl: a vector field that returns a TENSOR cannot be "
        "differentiated exactly on the VM — the VM's forward dual is a scalar "
        "carrier and VmTensor holds bare doubles, so every tangent is dropped "
        "when the components are packed. Return the field's components as a "
        "list or a vector, or use the native backend. (This used to fall back "
        "to a finite difference and return an approximation with no "
        "diagnostic.)");
}

/* ── AD point extraction: sized by the data, never by a fixed buffer ──
 *
 * Every AD entry point (gradient, jacobian, hessian, divergence, laplacian,
 * directional-derivative, reverse-gradient) needs the same thing: turn a
 * Scheme point — a list, a vector, a tensor of any rank, or a bare scalar —
 * into a flat `double*` of its ACTUAL length, plus N argument slots to call
 * the differentiated callable with.
 *
 * Historically each of those cases open-coded the extraction against a fixed
 * `double point[64]` and clamped with `n < 64` / `min(total, 64)`. Past 64
 * parameters the clamp did not fail: it computed the gradient of a truncated
 * point, called an N-arity closure with 64 arguments (so the remaining
 * parameters read whatever was on the operand stack), and returned the short
 * vector as if it were complete. A wrong gradient that looks well-formed is
 * the worst failure mode an AD system can have, so the buffers are now sized
 * from the data: an arena allocation out of the VM's active region, whose
 * lifetime matches the tape's. There is no parameter-count limit left. */

/** @brief Number of scalar components in an AD point value: list length,
 *         vector length, tensor element count, or 1 for a bare scalar.
 *         Returns the true count with no clamping. */
static int64_t vm_ad_point_arity(VM* vm, Value x_val, int* is_collection) {
    if (is_collection) *is_collection = 1;
    if (x_val.type == VAL_PAIR) {
        int64_t n = 0;
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        return n;
    }
    if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        return vec ? (int64_t)vec->len : 0;
    }
    if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        return (t && t->data) ? t->total : 0;
    }
    if (is_collection) *is_collection = 0;
    return 1;
}

/* `reverse-gradient` accepts real scalar points only. as_number_vm() is a
 * conversion helper, not a validator: carriers and unknown heap tags can
 * otherwise become a plausible 0.0 point and produce a fabricated gradient. */
static int vm_ad_real_scalar_value(VM* vm, Value value) {
    switch ((int)value.type) {
    case VAL_INT: case VAL_FLOAT: return 1;
    case VAL_RATIONAL: return is_valid_heap_ptr(vm, value.as.ptr) && is_heap_type(vm, value, HEAP_RATIONAL);
    case VAL_BIGNUM: return is_valid_heap_ptr(vm, value.as.ptr) && is_heap_type(vm, value, HEAP_BIGNUM);
    default: return 0;
    }
}

static void vm_ad_record_unary_result(VM* vm, int source_node, Value source,
        int destination, int (*record)(AdTape*, int)) {
    if (!vm || destination < 0 || destination >= STACK_SIZE) return;
    if (!vm->active_tape) { vm->ad_node_map[destination] = -1; return; }
    vm->ad_node_map[destination] = -1;
    if (source_node == -1) return;
    AdTape* tape = (AdTape*)vm->active_tape;
    if (!vm_ad_real_scalar_value(vm, source) || source_node < 0 || source_node >= tape->len) {
        vm_raise_error_msg(vm, "reverse-gradient: invalid unary operand tape metadata");
        return;
    }
    int result = record(tape, source_node);
    if (result < 0) { vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed"); return; }
    vm->ad_node_map[destination] = result;
}

static int vm_ad_real_point_value(VM* vm, Value point) {
    if (point.type == VAL_PAIR) {
        Value cur = point;
        while (cur.type == VAL_PAIR) {
            if (!is_valid_heap_ptr(vm, cur.as.ptr) || !is_heap_type(vm, cur, HEAP_CONS) ||
                !vm_ad_real_scalar_value(vm, vm->heap.objects[cur.as.ptr]->cons.car)) return 0;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        return cur.type == VAL_NIL;
    }
    if (point.type == VAL_VECTOR) {
        if (!is_valid_heap_ptr(vm, point.as.ptr)) return 0;
        VmVector* vector = (VmVector*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        if (!vector) return 0;
        for (int i = 0; i < vector->len; ++i)
            if (!vm_ad_real_scalar_value(vm, vector->items[i])) return 0;
        return 1;
    }
    if (point.type == VAL_TENSOR) {
        if (!is_valid_heap_ptr(vm, point.as.ptr)) return 0;
        VmTensor* tensor = (VmTensor*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        return tensor && tensor->data && !tensor->dual_data && tensor->total >= 0;
    }
    return vm_ad_real_scalar_value(vm, point);
}

/** @brief Flatten an AD point (list | vector | tensor of any rank | scalar)
 *         into arena-backed storage sized by the point itself.
 *
 * Points are classified by runtime value, never by construction form: a
 * `(vector ...)` point, an `#(...)` literal, a `(list ...)` and an N-D tensor
 * of the same components all extract identically.
 *
 * @param out_n           receives the component count (0 on failure)
 * @param is_collection   receives 1 for list/vector/tensor, 0 for a scalar
 * @return The flattened components, or NULL when the point is empty or the
 *         arena is exhausted (never a truncated prefix).
 */
static double* vm_ad_extract_point(VM* vm, Value x_val, int64_t* out_n,
                                   int* is_collection) {
    int coll = 0;
    int64_t n = vm_ad_point_arity(vm, x_val, &coll);
    if (is_collection) *is_collection = coll;
    if (out_n) *out_n = 0;
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(double)) return NULL;

    double* point = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
    if (!point) { vm->error = 1; return NULL; }

    int64_t i = 0;
    if (x_val.type == VAL_PAIR) {
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr) && i < n) {
            point[i++] = as_number_vm(vm, vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (vec) for (; i < n && i < (int64_t)vec->len; i++)
            point[i] = as_number_vm(vm, vec->items[i]);
    } else if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (t && t->data) for (; i < n && i < t->total; i++) point[i] = t->data[i];
    } else {
        point[0] = as_number_vm(vm, x_val);
        i = 1;
    }
    if (out_n) *out_n = i;
    return point;
}

/** @brief The components of a collection point as VM values, carriers kept
 *         (a tensor's components are its doubles). */
static Value* vm_ad_point_values(VM* vm, Value x_val, int64_t n) {
    if (n <= 0 || (uint64_t)n > SIZE_MAX / sizeof(Value)) return NULL;
    Value* out = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!out) { vm->error = 1; return NULL; }
    int64_t i = 0;
    if (x_val.type == VAL_PAIR) {
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr) && i < n) {
            out[i++] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (vec) for (; i < n && i < (int64_t)vec->len; i++) out[i] = vec->items[i];
    } else if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (t && t->data) for (; i < n && i < t->total; i++) out[i] = FLOAT_VAL(t->data[i]);
    } else {
        out[i++] = x_val;
    }
    for (; i < n; i++) out[i] = FLOAT_VAL(0.0);
    return out;
}

/** @brief Arena-allocate @p n argument slots for an AD closure call, sized by
 *         the point's arity rather than a fixed maximum. */
static Value* vm_ad_arg_slots(VM* vm, int64_t n) {
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(Value)) return NULL;
    Value* args = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!args) vm->error = 1;
    return args;
}

/** @brief Arena-allocate @p n doubles for an AD result (gradient row,
 *         Hessian/Jacobian plane) or a numeric staging buffer, sized by the
 *         data. */
static double* vm_ad_double_buf(VM* vm, int64_t n) {
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(double)) return NULL;
    double* buf = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
    if (!buf) vm->error = 1;
    return buf;
}

/** @brief Build the single argument an ARITY-1 vector field receives.
 *
 * Returns a Scheme vector whose j-th element is a dual carrying point[j] with
 * tangent 1.0 for j == @p seed and 0.0 otherwise — i.e. the whole point, with
 * one component perturbed, so a field written `(lambda (v) …)` can read its
 * components back with `vref`/`vector-ref` and still carry the tangent.
 *
 * LE-12: the gradient path grew this inline first; divergence, curl and
 * jacobian all spread the point into N scalar arguments unconditionally and so
 * could not call an arity-1 field at all, even though every worked example in
 * the doc set writes fields that way (docs/reference/ad/operators.md:30, ":30
 * `f` is a one-argument function"). Factored out here so the four operators
 * resolve arity by the SAME rule rather than four times over.
 *
 * @return The vector Value, or NIL_VAL with vm->error set on allocation failure.
 */
static Value vm_ad_make_dual_vector(VM* vm, const double* point, int n, int seed) {
    int32_t vptr = heap_alloc(&vm->heap);
    if (vptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vv = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vv) { vm->error = 1; return NIL_VAL; }
    vv->len = n; vv->cap = n;
    vv->items = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!vv->items) { vm->error = 1; return NIL_VAL; }
    for (int j = 0; j < n; j++)
        vv->items[j] = vm_make_dual_val(vm, point[j], (j == seed) ? 1.0 : 0.0);
    vm->heap.objects[vptr]->type = HEAP_VECTOR;
    vm->heap.objects[vptr]->opaque.ptr = vv;
    return (Value){ .type = VAL_VECTOR, .as.ptr = vptr };
}

static Value vm_complex_value(VM* vm, VmComplex* result);

/* ── Nested differentiation: seed and extraction (ADR-0027) ──
 *
 * One rule for every forward operator. A pass runs as a LEVEL carrier when a
 * forward pass is already live or its point is already a carrier; otherwise
 * it keeps its un-nested seed (the scalar dual for `derivative`, the classic
 * tower for `derivative-n`/`taylor`). Extraction reads the result in the
 * pass's own epoch, so whatever the enclosing levels carried is returned
 * whole to them. */

/** @brief The point of a pass as a carrier: a dual is itself, a number is a
 *         scalar constant (exact when the number is). */
static VmDual* vm_ad_point_carrier(VM* vm, Value v) {
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && is_valid_heap_ptr(vm, v.as.ptr) &&
        vm->heap.objects[v.as.ptr]->opaque.ptr)
        return (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    return vm_dual_constant(&vm->heap.regions, as_number_vm(vm, v),
                            vm_exact_rational_of(vm, v));
}

static int vm_ad_runs_as_level(VM* vm, Value point) {
    if (vm->ad_live_passes > 0 || point.type == VAL_DUAL) return 1;
    if (point.type == VAL_COMPLEX && point.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, point.as.ptr)) {
        VmComplex* z = (VmComplex*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        return z && (z->creal || z->cimag);
    }
    return 0;
}

/** @brief A coefficient as a VM value: a scalar constant is its number, any
 *         other carrier stays a VAL_DUAL for the enclosing pass. */
static Value vm_ad_coeff_value(VM* vm, VmDual* c) {
    if (!c) { vm->error = 1; return NIL_VAL; }
    /* SW-224: with no forward pass live, no perturbation remains that a
     * carrier could belong to, so whatever a coefficient still carries (a
     * NaN or infinite tangent a pole left behind, a tower of a finished
     * pass) is not user-visible: the value is its primal. This is the one
     * exit every extraction takes, so no result ever surfaces as a dual. */
    if (vm->ad_live_passes == 0 && !vm_dual_is_constant(c)) {
        VmRational* e = vm_dual_exact_value(c);
        if (e) {
            Value v = vm_exact_rational_val(vm, e);
            if (v.type != VAL_NIL) return v;
        }
        return FLOAT_VAL(c->kind == VM_DUAL_KIND_TAYLOR && c->coeff ? c->coeff[0] : c->primal);
    }
    if (vm_dual_is_constant(c)) {
        if (c->eprimal) {
            Value v = vm_exact_rational_val(vm, c->eprimal);
            if (v.type != VAL_NIL) return v;
        }
        return FLOAT_VAL(c->primal);
    }
    return vm_make_taylor_val(vm, c);
}

/** @brief Section 4 on one real component: coefficient k (or k! times it) of
 *         @p part in @p epoch, or, when the part does not depend on this
 *         level, the part itself at order 0 and a zero otherwise. */
static VmDual* vm_ad_read_part(VM* vm, VmDual* part, uint64_t epoch, uint32_t k,
                               int derivative, int point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    if (epoch == 0 && part->kind == VM_DUAL_KIND_SCALAR && k <= 1) {
        /* The un-nested first-order pass: its perturbation is the scalar
         * dual's tangent. */
        if (k == 0) return part;
        return vm_dual_constant(rs, part->tangent, vm_dual_exact_tangent(part));
    }
    VmDual* c = epoch == 0 ? NULL
        : derivative ? vm_dual_level_derivative(rs, part, epoch, k)
                     : vm_dual_level_coefficient(rs, part, epoch, k);
    if (c) return c;
    if (k == 0) return part;
    return point_exact
        ? vm_dual_constant(rs, 0.0, vm_rational_from_int(vm_active_arena(rs), 0))
        : vm_dual_constant(rs, 0.0, NULL);
}

/** @brief Read the result of the pass of @p epoch (0: the un-nested scalar
 *         dual pass): coefficient @p k, or k! times it when @p derivative.
 *         A vector or list result is read element by element, a complex
 *         result part by part. */
static Value vm_ad_level_read(VM* vm, Value result, uint64_t epoch, uint32_t k,
                              int derivative, int point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    if (result.type == VAL_VECTOR && result.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, result.as.ptr)) {
        VmVector* v = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        int n = v ? (int)v->len : 0;
        Value* items = n > 0 ? (Value*)vm_alloc(rs, (size_t)n * sizeof(Value)) : NULL;
        if (n > 0 && !items) { vm->error = 1; return NIL_VAL; }
        for (int i = 0; i < n; i++)
            items[i] = vm_ad_level_read(vm, v->items[i], epoch, k, derivative, point_exact);
        return vm_make_value_vector(vm, items, n);
    }
    if (result.type == VAL_PAIR && is_valid_heap_ptr(vm, result.as.ptr)) {
        Value car = vm->heap.objects[result.as.ptr]->cons.car;
        Value cdr = vm->heap.objects[result.as.ptr]->cons.cdr;
        Value head = vm_ad_level_read(vm, car, epoch, k, derivative, point_exact);
        Value tail = cdr.type == VAL_NIL ? cdr
                   : vm_ad_level_read(vm, cdr, epoch, k, derivative, point_exact);
        return vm_cons_value(vm, head, tail);
    }
    if (result.type == VAL_DUAL && result.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, result.as.ptr)) {
        VmDual* r = (VmDual*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (r && vm_dual_carrier_epoch(r) == epoch)
            return vm_ad_coeff_value(vm, vm_ad_read_part(vm, r, epoch, k,
                                                         derivative, point_exact));
    } else if (result.type == VAL_COMPLEX && result.as.ptr >= 0 &&
               is_valid_heap_ptr(vm, result.as.ptr)) {
        /* ADR-0025/0027: a complex value stays the outermost structure; each
         * part is read in this level on its own. */
        VmComplex* z = (VmComplex*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (z) {
            VmDual* re = z->creal ? z->creal : vm_dual_constant(rs, z->real, NULL);
            VmDual* im = z->cimag ? z->cimag : vm_dual_constant(rs, z->imag, NULL);
            re = vm_ad_read_part(vm, re, epoch, k, derivative, 0);
            im = vm_ad_read_part(vm, im, epoch, k, derivative, 0);
            return vm_complex_value(vm, vm_complex_from_parts(rs, re, im));
        }
    }
    /* The result does not depend on this pass: order 0 is the result, and
     * a higher order is a zero that is exact when both the point and the
     * result are (the numeric tower's contagion). */
    if (k == 0) return result;
    return point_exact && vm_exact_rational_of(vm, result) ? INT_VAL(0) : FLOAT_VAL(0.0);
}

/** @brief Seed the pass for @p f at @p point with @p order and call it.
 *         @p epoch_out receives the pass's epoch, @p point_exact whether its
 *         point is exact. A complex point perturbs its real coordinate (the
 *         holomorphic dz = 1); the imaginary part is constant in this pass. */
static Value vm_ad_seed_and_call(VM* vm, Value f, Value point, uint32_t order,
                                 uint64_t* epoch_out, int* point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    uint64_t epoch = vm_dual_next_taylor_epoch();
    int level = vm_ad_runs_as_level(vm, point);
    *epoch_out = epoch;
    *point_exact = 0;
    Value arg;
    if (point.type == VAL_COMPLEX && point.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, point.as.ptr)) {
        VmComplex* z = (VmComplex*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        VmDual* re = z->creal ? z->creal : vm_dual_constant(rs, z->real, NULL);
        VmDual* seed = level ? vm_dual_level_seed(rs, re, order, epoch)
                             : vm_dual_make_taylor_seed(rs, NULL, z->real, order, 0, epoch);
        VmDual* im = z->cimag ? z->cimag : vm_dual_constant(rs, z->imag, NULL);
        arg = vm_complex_value(vm, vm_complex_from_parts(rs, seed, im));
    } else {
        VmDual* p = vm_ad_point_carrier(vm, point);
        if (!p) { vm->error = 1; return NIL_VAL; }
        VmRational* exact = vm_dual_exact_value(p);
        *point_exact = exact != NULL;
        VmDual* seed = level
            ? vm_dual_level_seed(rs, p, order, epoch)
            : vm_dual_make_taylor_seed(rs, exact, p->primal, order, exact != NULL, epoch);
        arg = vm_make_taylor_val(vm, seed);
    }
    if (arg.type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
    return vm_ad_call_closure(vm, f, &arg, 1);
}

/** @brief `(derivative-n f x k)` and `(taylor f x k)`: the k-th derivative,
 *         or the coefficient list (c0 ... ck). Order 0 is evaluation. */
static Value vm_taylor_pass(VM* vm, Value f, Value point, uint32_t order,
                            int want_list) {
    if (f.type != VAL_CLOSURE) {
        vm_raise_error_msg(vm, "taylor/derivative-n: the first argument must be a callable function");
        return NIL_VAL;
    }
    if (order == 0) {
        Value evaluated = vm_ad_call_closure(vm, f, &point, 1);
        return want_list ? vm_cons_value(vm, evaluated, NIL_VAL) : evaluated;
    }
    uint64_t epoch = 0;
    int point_exact = 0;
    Value result = vm_ad_seed_and_call(vm, f, point, order, &epoch, &point_exact);
    if (vm->error) return NIL_VAL;
    if (!want_list)
        return vm_ad_level_read(vm, result, epoch, order, 1, point_exact);
    Value out = NIL_VAL;
    for (uint32_t k = order + 1; k-- > 0;)
        out = vm_cons_value(vm, vm_ad_level_read(vm, result, epoch, k, 0, point_exact), out);
    return out;
}

/** @brief A first-order `derivative` that runs as an order-1 level. */
static Value vm_derivative_level(VM* vm, Value f, Value x) {
    uint64_t epoch = 0;
    int point_exact = 0;
    Value result = vm_ad_seed_and_call(vm, f, x, 1, &epoch, &point_exact);
    if (vm->error) return NIL_VAL;
    return vm_ad_level_read(vm, result, epoch, 1, 1, point_exact);
}

/* ── Every vector operator reaches the level protocol (ADR-0027 section 3) ──
 *
 * jacobian, the vector-point hessian, divergence, curl, laplacian and
 * directional-derivative are assembled from forward passes. Nested inside a
 * live pass, or at a point whose components are carriers, each pass is a
 * level of its own over the components' carriers, and the pieces are combined
 * in the generic carrier arithmetic, so the enclosing perturbations reach the
 * answer. Un-nested, the operators keep their scalar-dual fast paths. */

/** @brief Does the point (or direction) carry a carrier in a component? */
static int vm_ad_values_carry(const Value* comps, int n) {
    for (int j = 0; comps && j < n; j++) if (comps[j].type == VAL_DUAL) return 1;
    return 0;
}

/** @brief Call @p f on the component values, as one vector for an arity-1
 *         field and spread otherwise. */
static Value vm_ad_call_components(VM* vm, Value f, Value* args, int n, int arity) {
    if (arity == 1) {
        Value v = vm_make_value_vector(vm, args, n);
        return vm_ad_call_closure(vm, f, &v, 1);
    }
    return vm_ad_call_closure(vm, f, args, n);
}

/** @brief One forward level pass of order @p order over the point
 *         @p comps: x_j = p_j + dir_j t_E, where dir is the unit vector e_i
 *         when @p dir is NULL. Returns f(x); @p epoch_out names the level. */
static Value vm_ad_level_pass(VM* vm, Value f, const Value* comps, int n, int arity,
                              int i, const Value* dir, uint32_t order,
                              uint64_t* epoch_out) {
    VmRegionStack* rs = &vm->heap.regions;
    uint64_t epoch = vm_dual_next_taylor_epoch();
    *epoch_out = epoch;
    Value* args = vm_ad_arg_slots(vm, n);
    if (!args) return NIL_VAL;
    VmDual* t = dir ? vm_dual_level_seed(rs, vm_dual_constant(rs, 0.0,
                          vm_rational_from_int(vm_active_arena(rs), 0)), order, epoch)
                    : NULL;
    for (int j = 0; j < n; j++) {
        if (!dir) {
            args[j] = j == i ? vm_make_taylor_val(vm, vm_dual_level_seed(
                                   rs, vm_ad_point_carrier(vm, comps[j]), order, epoch))
                             : comps[j];
        } else {
            VmDual* x = vm_dual_add(rs, vm_ad_point_carrier(vm, comps[j]),
                                    vm_dual_mul(rs, vm_ad_point_carrier(vm, dir[j]), t));
            args[j] = vm_make_taylor_val(vm, x);
        }
        if (args[j].type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
    }
    return vm_ad_call_components(vm, f, args, n, arity);
}

/** @brief Component @p r of a field value (vector, list, or a scalar for
 *         r == 0); a missing component is 0. */
static Value vm_ad_field_part(VM* vm, Value v, int r) {
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vv = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return vv && r < (int)vv->len ? vv->items[r] : INT_VAL(0);
    }
    if (v.type == VAL_PAIR) {
        for (int k = 0; k < r && v.type == VAL_PAIR; k++) v = vm->heap.objects[v.as.ptr]->cons.cdr;
        return v.type == VAL_PAIR ? vm->heap.objects[v.as.ptr]->cons.car : INT_VAL(0);
    }
    return r == 0 ? v : INT_VAL(0);
}

static int vm_ad_field_len(VM* vm, Value v) {
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vv = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return vv ? (int)vv->len : 0;
    }
    int n = 0;
    while (v.type == VAL_PAIR) { n++; v = vm->heap.objects[v.as.ptr]->cons.cdr; }
    return n;
}

/** @brief a + s*b in the generic carrier arithmetic (s = +1 or -1). */
static Value vm_ad_value_axpy(VM* vm, Value a, Value b, int s) {
    VmRegionStack* rs = &vm->heap.regions;
    VmDual* x = vm_ad_point_carrier(vm, a);
    VmDual* y = vm_ad_point_carrier(vm, b);
    VmDual* r = x && y ? (s > 0 ? vm_dual_add(rs, x, y) : vm_dual_sub(rs, x, y)) : NULL;
    return vm_ad_coeff_value(vm, r);
}

/** @brief Pack @p e (row-major, of the given shape) as a tensor. A carrier
 *         entry rides in the parallel dual_data array, so an enclosing pass
 *         reads it back through tensor-ref/vector-ref. */
static Value vm_ad_pack_tensor(VM* vm, const Value* e, const int64_t* shape, int rank) {
    int64_t total = 1;
    for (int k = 0; k < rank; k++) total *= shape[k];
    VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, rank);
    if (!t) { vm->error = 1; return NIL_VAL; }
    int carriers = 0;
    for (int64_t i = 0; i < total; i++) carriers |= e[i].type == VAL_DUAL;
    if (carriers) {
        t->dual_data = (VmDual*)vm_alloc(&vm->heap.regions, (size_t)total * sizeof(VmDual));
        if (!t->dual_data) { vm->error = 1; return NIL_VAL; }
        memset(t->dual_data, 0, (size_t)total * sizeof(VmDual));
        t->dtype = VM_TENSOR_DTYPE_DUAL;
    }
    for (int64_t i = 0; i < total; i++) {
        t->data[i] = as_number_vm(vm, e[i]);
        if (!carriers) continue;
        if (e[i].type == VAL_DUAL) t->dual_data[i] = *vm_ad_point_carrier(vm, e[i]);
        else { t->dual_data[i].primal = t->data[i]; t->dual_data[i].eprimal = vm_exact_rational_of(vm, e[i]); }
    }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_TENSOR;
    vm->heap.objects[ptr]->opaque.ptr = t;
    return (Value){.type = VAL_TENSOR, .as.ptr = ptr};
}

/** @brief The Jacobian as an m x n tensor: column i is the
 *         derivative of every output along e_i. */
static Value vm_ad_level_jacobian(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value* cols = vm_ad_arg_slots(vm, n);
    if (!cols) return NIL_VAL;
    int m = -1;
    for (int i = 0; i < n; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        if (r.type != VAL_VECTOR && r.type != VAL_PAIR) {
            vm_raise_error_msg(vm, "jacobian: function returned a non-vector value; jacobian is defined for vector-valued functions (R^n -> R^m). Use gradient for scalar-valued functions.");
            return NIL_VAL;
        }
        cols[i] = vm_ad_level_read(vm, r, epoch, 1, 1, 0);
        if (m < 0) m = vm_ad_field_len(vm, cols[i]);
    }
    if (m < 0) m = 0;
    Value* e = vm_ad_arg_slots(vm, (int64_t)(m > 0 ? m : 1) * n);
    if (!e) return NIL_VAL;
    for (int r = 0; r < m; r++)
        for (int i = 0; i < n; i++) e[r * n + i] = vm_ad_field_part(vm, cols[i], r);
    int64_t shape[2] = { m, n };
    return vm_ad_pack_tensor(vm, e, shape, 2);
}

/** @brief The vector-point Hessian through two nested order-1 levels per
 *         entry: x_k = p_k + d_ki t1 + d_kj t2, H_ij = d/dt2 d/dt1 f. */
static Value vm_ad_level_hessian(VM* vm, Value f, const Value* comps, int n, int arity) {
    VmRegionStack* rs = &vm->heap.regions;
    Value* e = vm_ad_arg_slots(vm, (int64_t)n * n);
    Value* args = vm_ad_arg_slots(vm, n);
    if (!e || !args) return NIL_VAL;
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            uint64_t e1 = vm_dual_next_taylor_epoch(), e2 = vm_dual_next_taylor_epoch();
            for (int k = 0; k < n; k++) {
                VmDual* x = vm_ad_point_carrier(vm, comps[k]);
                if (x && k == i) x = vm_dual_level_seed(rs, x, 1, e1);
                if (x && k == j) x = vm_dual_level_seed(rs, x, 1, e2);
                args[k] = vm_make_taylor_val(vm, x);
                if (args[k].type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
            }
            Value r = vm_ad_call_components(vm, f, args, n, arity);
            if (vm->error) return NIL_VAL;
            Value hij = vm_ad_level_read(vm, vm_ad_level_read(vm, r, e2, 1, 1, 0), e1, 1, 1, 0);
            e[i * n + j] = hij;
            e[j * n + i] = hij;
        }
    }
    int64_t shape[2] = { n, n };
    return vm_ad_pack_tensor(vm, e, shape, 2);
}

/** @brief div F = sum_i dF_i/dx_i. */
static Value vm_ad_level_divergence(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value acc = INT_VAL(0);
    for (int i = 0; i < n && !vm->error; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        acc = vm_ad_value_axpy(vm, acc, vm_ad_field_part(vm, vm_ad_level_read(vm, r, epoch, 1, 1, 0), i), 1);
    }
    return acc;
}

/** @brief laplacian f = sum_i d^2 f/dx_i^2, one order-2 level per axis. */
static Value vm_ad_level_laplacian(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value acc = INT_VAL(0);
    for (int i = 0; i < n && !vm->error; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 2, &epoch);
        if (vm->error) return NIL_VAL;
        acc = vm_ad_value_axpy(vm, acc, vm_ad_level_read(vm, r, epoch, 2, 1, 0), 1);
    }
    return acc;
}

/** @brief curl F from the Jacobian's columns (a 2-D field is embedded with
 *         F3 = 0 and no z dependence), as a 3-vector tensor. */
static Value vm_ad_level_curl(VM* vm, Value f, const Value* comps, int n, int arity) {
    int nc = n < 3 ? n : 3;
    Value col[3] = { INT_VAL(0), INT_VAL(0), INT_VAL(0) };
    for (int j = 0; j < nc; j++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, nc, arity, j, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        col[j] = vm_ad_level_read(vm, r, epoch, 1, 1, 0);
    }
#define J(i, j) ((j) < nc ? vm_ad_field_part(vm, col[j], (i)) : INT_VAL(0))
    Value e[3] = {
        vm_ad_value_axpy(vm, J(2, 1), J(1, 2), -1),
        vm_ad_value_axpy(vm, J(0, 2), J(2, 0), -1),
        vm_ad_value_axpy(vm, J(1, 0), J(0, 1), -1) };
#undef J
    int64_t shape[1] = { 3 };
    return vm_ad_pack_tensor(vm, e, shape, 1);
}

/** @brief D_v f = d/dt f(x + v t) at t = 0, one level. */
static Value vm_ad_level_directional(VM* vm, Value f, const Value* comps,
                                     const Value* dir, int n, int arity) {
    uint64_t epoch = 0;
    Value r = vm_ad_level_pass(vm, f, comps, n, arity, -1, dir, 1, &epoch);
    if (vm->error) return NIL_VAL;
    return vm_ad_level_read(vm, r, epoch, 1, 1, 0);
}

/** @brief Should a vector operator take the level route: inside a live pass,
 *         or with a carrier among its point's components? */
static int vm_ad_vector_op_nested(VM* vm, const Value* comps, int n) {
    return vm->ad_live_passes > 0 || vm_ad_values_carry(comps, n);
}



/* Reverse mode tracks real scalars. Keep the level-aware forward path when the
 * callable or one of its captures invokes another differentiation operator.
 * Inspect the bytecode and values without invoking any Scheme code. */
typedef struct {
    VM* vm;
    unsigned char* seen;
    int32_t* pending;
    int count;
} VmGradientInspection;

static int vm_gradient_inspect_value(VmGradientInspection* scan, Value value) {
    if (value.type == VAL_DUAL || value.type == VAL_HYPER_DUAL ||
        value.type == VAL_HASH || value.type == VAL_PARAMETER_OBJ ||
        value.type == VAL_CONTINUATION) return 0;
    if (value.type != VAL_CLOSURE && value.type != VAL_PAIR && value.type != VAL_VECTOR) return 1;
    int32_t index = value.as.ptr;
    if (index < 0 || index >= scan->vm->heap.next_free ||
        !scan->vm->heap.objects[index]) return 0;
    if (!scan->seen[index]) {
        scan->seen[index] = 1;
        scan->pending[scan->count++] = index;
    }
    return 1;
}

static int vm_gradient_first_order(VM* vm, Value function) {
    if (function.type != VAL_CLOSURE || vm->heap.next_free <= 0) return 0;
    size_t capacity = (size_t)vm->heap.next_free;
    if (capacity > SIZE_MAX / sizeof(int32_t)) return 0;
    VmGradientInspection scan = {vm, (unsigned char*)calloc(capacity, 1),
                                 (int32_t*)malloc(capacity * sizeof(int32_t)), 0};
    int safe = scan.seen && scan.pending && vm_gradient_inspect_value(&scan, function);
    while (safe && scan.count) {
        HeapObject* object = vm->heap.objects[scan.pending[--scan.count]];
        if (object->type == HEAP_CONS) {
            safe = vm_gradient_inspect_value(&scan, object->cons.car) &&
                   vm_gradient_inspect_value(&scan, object->cons.cdr);
        } else if (object->type == HEAP_VECTOR) {
            VmVector* vector = (VmVector*)object->opaque.ptr;
            if (!vector) { safe = 0; break; }
            for (int i = 0; safe && i < vector->len; ++i)
                safe = vm_gradient_inspect_value(&scan, vector->items[i]);
        } else if (object->type == HEAP_CLOSURE) {
            int pc = object->closure.func_pc;
            /* The compiler and ESKB writer preserve the jump around a closure
             * body. An older or unfamiliar layout uses the forward path. */
            if (pc <= 0 || pc >= vm->code_len || vm->code[pc-1].op != OP_JUMP) {
                safe = 0; break;
            }
            int end = vm->code[pc-1].operand;
            if (end <= pc || end > vm->code_len) { safe = 0; break; }
            for (; safe && pc < end; ++pc) {
                if (vm->code[pc].op != OP_NATIVE_CALL) continue;
                int fid = vm->code[pc].operand;
                /* derivative, gradient through derivative-n, and reverse-gradient */
                if (fid == 393 || (fid >= 750 && fid <= 758) || fid == 1840) safe = 0;
            }
            for (int i = 0; safe && i < object->closure.n_upvalues; ++i) {
                int slot = object->closure.open_slots[i];
                if (slot >= STACK_SIZE) { safe = 0; break; }
                Value captured = slot >= 0 ? vm->stack[slot] : object->closure.upvalues[i];
                safe = vm_gradient_inspect_value(&scan, captured);
            }
        } else safe = 0;
    }
    free(scan.pending);
    free(scan.seen);
    return safe;
}

/* Differentiate once on the scalar tape. Vector parameters retain the node
 * of each element through the same heap-slot metadata as captured scalars. */
static double* vm_real_reverse_components(VM* vm, Value f_val, Value x_val,
                                          const double* point, int n, int vector_argument) {
    if (vm->active_tape) {
        vm_raise_error_msg(vm, "reverse-gradient: nested reverse tapes are unsupported");
        return NULL;
    }
    if (!vm_ad_real_point_value(vm, x_val)) {
        vm_raise_error_msg(vm, "reverse-gradient: point must contain only real scalar values");
        return NULL;
    }

    /* Create tape and variable nodes */
    AdTape* tape = ad_tape_new(&vm->heap.regions);
    if (!tape) { vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed"); return NULL; }
    vm->ad_tape_allocations++;
    tape->allow_complex_intermediates = vector_argument;

    int* var_nodes = (int*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(int));
    Value* args = vm_ad_arg_slots(vm, n);
    if (!var_nodes || !args) {
        vm_raise_error_msg(vm, "reverse-gradient: workspace allocation failed");
        return NULL;
    }
    for (int i = 0; i < n; i++) {
        var_nodes[i] = ad_var(tape, point[i]);
        if (var_nodes[i] < 0) {
            vm_raise_error_msg(vm, "reverse-gradient: variable allocation failed");
            return NULL;
        }
        args[i] = FLOAT_VAL(point[i]);
    }

    /* Activate tape tracing on VM */
    void* saved_tape = vm->active_tape;
    /* Stack slots and persistent globals may still hold node indices from
     * an earlier reverse-gradient call. A fresh tape starts with no such
     * edges; only the argument slots below become variables. */
    memset(vm->ad_node_map, -1, sizeof(vm->ad_node_map));
    vm->ad_tape_generation++;
    if (vm->ad_tape_generation == 0) vm->ad_tape_generation = 1;
    vm->active_tape = tape;

    /* Set up ad_node_map for the argument slots.
     * The closure bridge pushes: closure, arg0, arg1, ..., argN-1
     * at stack positions sp, sp+1, ..., sp+N.
     * After frame setup, locals start at fp = sp+N-N = sp.
     * So arg[i] is at stack position (current_sp + 1 + i). */
    int base_sp = vm->sp + 1;
    int output_node = -1;
    Value output_value = NIL_VAL;
    if (vector_argument) {
        Value vector = vm_make_value_vector(vm, args, n);
        if (vector.type != VAL_VECTOR) {
            vm_raise_error_msg(vm, "gradient: vector allocation failed");
        } else {
            for (int i = 0; i < n; ++i) {
                if (!heap_ad_indexed_node_set(&vm->heap, vector.as.ptr, vm->ad_tape_generation,
                                              i, n, var_nodes[i])) {
                    vm_raise_error_msg(vm, "gradient: vector tape metadata allocation failed");
                    break;
                }
            }
            if (!vm->error) output_value = vm_ad_call_closure_traced(vm, f_val, &vector, 1, &output_node);
        }
    } else {
        if (n > STACK_SIZE - base_sp) {
            vm_raise_error_msg(vm, "reverse-gradient: argument frame exceeds the operand stack");
        } else {
            for (int i = 0; i < n; ++i) vm->ad_node_map[base_sp+i] = var_nodes[i];
            output_value = vm_ad_call_closure_traced(vm, f_val, args, n, &output_node);
        }
    }
    vm->active_tape = saved_tape;
    if (vm->error) return NULL;
    if (!vm_ad_real_scalar_value(vm, output_value)) {
        vm_raise_error_msg(vm,
            "reverse-gradient: expected a real scalar result; complex, dual, hyper-dual and container outputs are unsupported");
        return NULL;
    }
    if (output_node == -1) {
        /* A real constant result (including a body whose differentiable
         * work was discarded) has zero gradient. Record that exact output
         * value rather than selecting the tape's unrelated final node. */
        output_node = ad_const(tape, as_number_vm(vm, output_value));
    }
    if (output_node < 0 || output_node >= tape->len) {
        vm_raise_error_msg(vm, "reverse-gradient: invalid output tape mapping");
        return NULL;
    }
    vm->ad_tape_nodes += (uint64_t)tape->len;
    vm->ad_scalar_ad_nodes += (uint64_t)tape->len - tape->matrix_tape_nodes;
    vm->ad_tensor_ad_nodes += tape->product_count;

    /* Run backward pass */
    ad_backward(tape, output_node);
    vm->ad_reverse_passes++;
    double* grads = vm_ad_double_buf(vm, n);
    if (!grads) {
        vm_raise_error_msg(vm, "reverse-gradient: gradient allocation failed");
        return NULL;
    }
    for (int i = 0; i < n; ++i) grads[i] = ad_gradient(tape, var_nodes[i]);
    return grads;

}

/** @brief Exact forward-mode gradient of @p f_val at @p x_val.
 *
 * Arity-resolved to mirror the native codegen path exactly:
 *   - scalar point            -> f'(x), a bare scalar Value
 *   - collection, arity == 1  -> f receives the whole point as ONE vector
 *     argument; each of N dual passes seeds one component (a vector of dual
 *     elements read back via vref inside f)
 *   - collection, arity != 1  -> f receives N scalar arguments; each of N dual
 *     passes spreads the components into N scalar duals
 * Returns a Scheme vector `#(∂f/∂x1 …)` for a collection point (matching the
 * native `#(...)` return) or a bare scalar for a scalar point.  Forward-mode
 * dual arithmetic is the same mode the native `-r` path uses for a
 * multi-argument scalar loss, so the two agree to the last bit. */
static Value vm_gradient_compute(VM* vm, Value f_val, Value x_val) {
    int arity = vm_closure_arity(vm, f_val);

    /* A vector with no coordinates has an empty gradient. */
    if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        const VmVector* vector = (const VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (vector && vector->len == 0) return vm_make_value_vector(vm, NULL, 0);
    }

    /* ADR-0027: a scalar point inside a live pass, or a point that is
     * already a carrier, runs as an order-1 level, so the enclosing
     * perturbations survive the flattening below. */
    if ((x_val.type == VAL_DUAL || x_val.type == VAL_INT || x_val.type == VAL_FLOAT ||
         x_val.type == VAL_RATIONAL || x_val.type == VAL_BIGNUM) &&
        vm_ad_runs_as_level(vm, x_val))
        return vm_derivative_level(vm, f_val, x_val);

    int is_collection = 0;
    int64_t point_n = 0;
    double* point = vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
    if (!point || point_n <= 0) return FLOAT_VAL(0);
    int n = (int)point_n;

    /* Scalar point → scalar derivative (single dual pass).
     *
     * SW-85: vm_ad_extract_point() has already flattened the point into
     * `double* point`, so exactness has to be recovered from the ORIGINAL
     * x_val, not from point[0] — by the time it is a double it is too late.
     * `gradient` at an exact scalar point is the same divergence `derivative`
     * had, and PARITY.tsv's op:GRADIENT row records it as the same fix. */
    if (!is_collection && n == 1) {
        VmRational* xr = vm_exact_rational_of(vm, x_val);
        if (xr) {
            VmDual* ed = vm_dual_make_exact_seed(&vm->heap.regions, xr);
            if (ed) {
                int32_t dp = heap_alloc(&vm->heap);
                if (dp >= 0) {
                    vm->heap.objects[dp]->type = HEAP_DUAL;
                    vm->heap.objects[dp]->opaque.ptr = ed;
                    Value earg = (Value){.type = VAL_DUAL, .as.ptr = dp};
                    Value eres = vm_ad_call_closure(vm, f_val, &earg, 1);
                    if (eres.type == VAL_DUAL && eres.as.ptr >= 0) {
                        VmDual* rd = (VmDual*)vm->heap.objects[eres.as.ptr]->opaque.ptr;
                        VmRational* et = vm_dual_exact_tangent(rd);
                        if (et) {
                            Value ev = vm_exact_rational_val(vm, et);
                            if (ev.type != VAL_NIL) return ev;
                        }
                        return FLOAT_VAL(rd ? rd->tangent : 0);
                    }
                    return FLOAT_VAL(vm_dual_tangent_of(vm, eres));
                }
            }
        }
        Value dual_arg = vm_make_dual_val(vm, point[0], 1.0);
        Value result = vm_ad_call_closure(vm, f_val, &dual_arg, 1);
        return FLOAT_VAL(vm_dual_tangent_of(vm, result));
    }

    double* grads = vm_ad_double_buf(vm, n);
    Value* gradient_values = (Value*)vm_alloc(&vm->heap.regions,
                                               (size_t)n * sizeof(Value));
    if (!grads || !gradient_values) return FLOAT_VAL(0);
    for (int i = 0; i < n; i++) gradient_values[i] = FLOAT_VAL(0.0);

    /* ADR-0027: inside a live pass, or at a point whose components are
     * carriers, every component pass runs as its own order-1 level over the
     * component's carrier, so enclosing perturbations are kept. */
    Value* comps = vm_ad_point_values(vm, x_val, n);
    int nested = vm->ad_live_passes > 0;
    for (int j = 0; comps && j < n && !nested; j++) nested = comps[j].type == VAL_DUAL;
    if (!nested && !vm->active_tape && arity == 1 && n > 1 && comps && x_val.type == VAL_VECTOR) {
        int inexact_real = 1;
        for (int j = 0; j < n; ++j) {
            if (comps[j].type != VAL_FLOAT) { inexact_real = 0; break; }
        }
        if (inexact_real && vm_gradient_first_order(vm, f_val)) {
            double* reverse = vm_real_reverse_components(vm, f_val, x_val, point, n, 1);
            if (!reverse) return NIL_VAL;
            for (int j = 0; j < n; ++j) gradient_values[j] = FLOAT_VAL(reverse[j]);
            return vm_make_value_vector(vm, gradient_values, n);
        }
    }
    if (nested && comps) {
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) return FLOAT_VAL(0);
        for (int i = 0; i < n && !vm->error; i++) {
            uint64_t epoch = vm_dual_next_taylor_epoch();
            VmDual* p = vm_ad_point_carrier(vm, comps[i]);
            Value seed = vm_make_taylor_val(vm, vm_dual_level_seed(&vm->heap.regions, p, 1, epoch));
            for (int j = 0; j < n; j++) args[j] = j == i ? seed : comps[j];
            Value result;
            if (arity == 1) {
                Value* items = vm_ad_arg_slots(vm, n);
                if (!items) return FLOAT_VAL(0);
                memcpy(items, args, (size_t)n * sizeof(Value));
                result = vm_ad_call_closure(vm, f_val, (Value[]){vm_make_value_vector(vm, items, n)}, 1);
            } else {
                result = vm_ad_call_closure(vm, f_val, args, n);
            }
            gradient_values[i] = vm_ad_level_read(vm, result, epoch, 1, 1,
                                                  vm_dual_exact_value(p) != NULL);
            grads[i] = 0.0;
        }
        return vm_make_value_vector(vm, gradient_values, n);
    }

    if (arity == 1) {
        /* Whole-collection loss: pass one vector of dual elements per pass. */
        for (int i = 0; i < n; i++) {
            Value arg = vm_ad_make_dual_vector(vm, point, n, i);
            if (vm->error) break;
            Value result = vm_ad_call_closure(vm, f_val, &arg, 1);
            grads[i] = vm_dual_tangent_of(vm, result);
        }
    } else {
        /* Spread: f takes N scalar args (arity == n, or unknown). */
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) return FLOAT_VAL(0);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++)
                args[j] = vm_make_dual_val(vm, point[j], (j == i) ? 1.0 : 0.0);
            Value result = vm_ad_call_closure(vm, f_val, args, n);
            grads[i] = vm_dual_tangent_of(vm, result);
        }
    }

    for (int i = 0; i < n; i++)
        if (gradient_values[i].type == VAL_FLOAT && grads[i] != 0.0)
            gradient_values[i] = FLOAT_VAL(grads[i]);
    return vm_make_value_vector(vm, gradient_values, n);
}

/** @brief Peek into a closure's bytecode to find the native function id (fid)
 *         it's a thin wrapper around, by scanning its first few instructions
 *         for an OP_NATIVE_CALL before an OP_RETURN. Used to recognize
 *         first-class references to builtins (e.g. for AD dual-number
 *         dispatch). Returns -1 if `fn` isn't such a wrapper closure. */
static int vm_closure_native_id(VM* vm, Value fn) {
    if (!vm || fn.type != VAL_CLOSURE || fn.as.ptr < 0 || fn.as.ptr >= vm->heap.capacity) return -1;
    HeapObject* cl = vm->heap.objects[fn.as.ptr];
    if (!cl || cl->type != HEAP_CLOSURE) return -1;
    int pc = cl->closure.func_pc;
    if (pc < 0 || pc >= vm->code_len) return -1;

    for (int i = 0; i < 8 && pc + i < vm->code_len; i++) {
        Instr ins = vm->code[pc + i];
        if (ins.op == OP_NATIVE_CALL) return ins.operand;
        if (ins.op == OP_RETURN) break;
    }
    return -1;
}

/**
 * @brief Central native-function dispatcher for the bytecode VM: given a
 *        native function id (fid) popped from an OP_NATIVE_CALL instruction,
 *        pops its arguments off the VM stack, performs the operation, and
 *        pushes the result. This single function is the implementation of
 *        essentially the entire R7RS-plus-extensions builtin surface — math,
 *        predicates, pairs/lists, strings, vectors, bytevectors, I/O, ports,
 *        hash tables, records, continuations/dynamic-wind, exceptions,
 *        parameters, promises, tensors/AD, complex/rational/bignum numerics,
 *        processes, sockets, regex, JSON, and every helper documented above
 *        in this file — organized as one giant `switch (fid)` over numbered
 *        ranges (see the banner comments before each range for their
 *        purpose). fids >= ESHKOL_VM_HOST_NATIVE_BASE are instead routed to
 *        embedder-registered host-native functions (see
 *        eshkol_vm_register_host_native()). Desktop-only fids are rejected
 *        under ESHKOL_VM_NATIVE_POLICY_HOST_ONLY. Also drains any due
 *        timers on every call via vm_timers_poll_due(). Errors are reported
 *        via `vm->error = 1` rather than by return value.
 */
/**
 * @brief Round @p x to the nearest integer using round-half-to-even (banker's
 *        rounding), as required by R7RS `round`. The C library `round()`
 *        rounds halves away from zero (2.5 → 3), which silently disagreed with
 *        the native/reference path (2.5 → 2, 3.5 → 4).
 */
static double vm_round_half_even(double x) {
    double f = floor(x);
    double diff = x - f;
    double r;
    if (diff < 0.5) r = f;
    else if (diff > 0.5) r = f + 1.0;
    else r = (fmod(f, 2.0) == 0.0) ? f : f + 1.0; /* exactly halfway: round to even */
    /* Preserve the sign of zero so (round -0.5) yields -0.0, matching the
     * reference path, rather than +0.0. */
    if (r == 0.0) return copysign(0.0, x);
    return r;
}

static VmParameter* vm_parameter_from_value(VM* vm, Value value) {
    if (!vm || !is_heap_type(vm, value, HEAP_PARAMETER)) return NULL;
    return (VmParameter*)vm->heap.objects[value.as.ptr]->opaque.ptr;
}

static Value vm_parameter_converter(VmParameter* parameter) {
    Value converter = NIL_VAL;
    vm_param_converter_ref(parameter, &converter);
    return converter;
}

static Value vm_parameter_apply_converter(VM* vm, VmParameter* parameter,
                                          Value value) {
    Value converter = vm_parameter_converter(parameter);
    if (converter.type == VAL_CLOSURE) {
        return vm_call_closure_from_native(vm, converter, &value, 1);
    }
    return value;
}

static void vm_unwind_parameter_bindings(VM* vm, int target_depth) {
    if (!vm) return;
    if (target_depth < 0) target_depth = 0;
    while (vm->n_parameter_bindings > target_depth) {
        Value parameter_value = vm->parameter_bindings[--vm->n_parameter_bindings];
        VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
        if (parameter) vm_param_pop(parameter);
    }
}

static int vm_record_parameter_binding(VM* vm, Value parameter_value) {
    if (!vm) return 0;
    if (!vm_ensure_parameter_binding_capacity(vm, vm->n_parameter_bindings + 1)) {
        fprintf(stderr, "ERROR: parameterize binding stack could not grow\n");
        vm->error = 1;
        return 0;
    }
    vm->parameter_bindings[vm->n_parameter_bindings++] = parameter_value;
    return 1;
}

static void vm_pop_recorded_parameter_binding(VM* vm, Value parameter_value) {
    if (!vm || vm->n_parameter_bindings <= 0) return;
    int top = vm->n_parameter_bindings - 1;
    if (vm->parameter_bindings[top].type == parameter_value.type &&
        vm->parameter_bindings[top].as.ptr == parameter_value.as.ptr) {
        vm->n_parameter_bindings = top;
    }
}

/* Parameters are entered in the VM's dynamic-wind stack as cleanup entries.
 * That makes an outer dynamic-wind's after thunk observe the restored
 * parameter value on exceptions and continuation escapes, just as the
 * compiled native dynamic-wind lowering does. */
static void vm_pop_parameter_binding(VM* vm, Value parameter_value) {
    VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
    if (parameter) vm_param_pop(parameter);
    vm_pop_recorded_parameter_binding(vm, parameter_value);
}

static void vm_run_wind_after(VM* vm, Value after) {
    if (after.type == VAL_CLOSURE) {
        vm_call_closure_from_native(vm, after, NULL, 0);
    } else if (after.type == VAL_PARAMETER_OBJ) {
        vm_pop_parameter_binding(vm, after);
    }
}

/* Procedure-call semantics for VAL_PARAMETER_OBJ.  The bytecode interpreter
 * calls this from OP_CALL/OP_TAIL_CALL; a zero-arity call reads the dynamic
 * stack and a one-or-more-arity call updates its current slot with the first
 * converted argument, matching the hosted native path's legacy setter API. */
static int vm_host_current_port_arity(VM *vm, Value parameter, int argc);

static Value vm_parameter_invoke(VM* vm, Value parameter_value,
                                 const Value* args, int argc) {
    if (!vm_host_current_port_arity(vm, parameter_value, argc)) return NIL_VAL;
    VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
    if (!parameter) {
        if (vm) vm->error = 1;
        return NIL_VAL;
    }
    if (argc == 0) {
        Value result;
        vm_param_ref(parameter, &result);
        return result;
    }
    Value converted = vm_parameter_apply_converter(vm, parameter, args[0]);
    vm_param_set(parameter, &converted);
    return converted;
}

/* Exact numeric comparator, defined below with the bignum helpers; needed here
 * so a heap-boxed number compares by value rather than by box identity (SW-31). */
static int vm_bignum_compare_vals(VM* vm, Value a, Value b);

/**
 * @brief `type-name`: classify a VM value as one of the shared runtime type
 *        names (lib/core/value_type_names.h), so the VM and the native
 *        runtime call every value by the same name.
 */
static eshkol_type_name_id_t vm_value_type_name_id(VM* vm, Value v) {
    switch ((int)v.type) {
        case VAL_NIL:          return ESHKOL_TYPE_NAME_NULL_LIST;
        case VAL_VOID:         return ESHKOL_TYPE_NAME_UNSPECIFIED;
        case VAL_INT:
        case VAL_BIGNUM:       return ESHKOL_TYPE_NAME_INTEGER;
        case VAL_RATIONAL:     return ESHKOL_TYPE_NAME_RATIONAL;
        case VAL_FLOAT:        return ESHKOL_TYPE_NAME_REAL;
        case VAL_COMPLEX:      return ESHKOL_TYPE_NAME_COMPLEX;
        case VAL_I128:         return ESHKOL_TYPE_NAME_I128;
        case VAL_DUAL:
        case VAL_HYPER_DUAL:   return ESHKOL_TYPE_NAME_DUAL_NUMBER;
        case VAL_BOOL:         return ESHKOL_TYPE_NAME_BOOLEAN;
        case VAL_CHAR:         return ESHKOL_TYPE_NAME_CHAR;
        case VAL_SYMBOL:       return vm_value_is_logic_var(vm, v)
                                          ? ESHKOL_TYPE_NAME_LOGIC_VAR
                                          : ESHKOL_TYPE_NAME_SYMBOL;
        case VAL_STRING:       return ESHKOL_TYPE_NAME_STRING;
        case VAL_VECTOR:       return ESHKOL_TYPE_NAME_VECTOR;
        case VAL_TENSOR:       return ESHKOL_TYPE_NAME_TENSOR;
        case VAL_BYTEVECTOR:   return ESHKOL_TYPE_NAME_BYTEVECTOR;
        case VAL_HASH:         return ESHKOL_TYPE_NAME_HASH_TABLE;
        case VAL_MULTI_VALUE:  return ESHKOL_TYPE_NAME_VALUES;
        case VAL_ERROR_OBJ:    return ESHKOL_TYPE_NAME_EXCEPTION;
        case VAL_PORT:         return ESHKOL_TYPE_NAME_PORT;
        case VAL_EOF:          return ESHKOL_TYPE_NAME_EOF_OBJECT;
        case VAL_PARAMETER_OBJ: return ESHKOL_TYPE_NAME_PARAMETER;
        case VAL_CLOSURE:      return ESHKOL_TYPE_NAME_PROCEDURE;
        case VAL_CONTINUATION: return ESHKOL_TYPE_NAME_CONTINUATION;
        case VAL_AD_TAPE:      return ESHKOL_TYPE_NAME_AD_TAPE;
        case VAL_KB:           return ESHKOL_TYPE_NAME_KNOWLEDGE_BASE;
        case VAL_FACTOR_GRAPH: return ESHKOL_TYPE_NAME_FACTOR_GRAPH;
        case VAL_WORKSPACE:    return ESHKOL_TYPE_NAME_WORKSPACE;
        case VAL_SUBST:        return ESHKOL_TYPE_NAME_SUBSTITUTION;
        case VAL_MANIFOLD:     return ESHKOL_TYPE_NAME_MANIFOLD;
        case VAL_FUTURE:       return ESHKOL_TYPE_NAME_FUTURE;
        case VAL_RIEMANNIAN_ADAM_STATE: return ESHKOL_TYPE_NAME_HEAP_OBJECT;
        case VAL_PAIR: {
            /* VAL_PAIR also carries the logic heap objects; the heap
             * object's own type says which. */
            if (!is_valid_heap_ptr(vm, v.as.ptr)) return ESHKOL_TYPE_NAME_UNKNOWN;
            switch ((int)vm->heap.objects[v.as.ptr]->type) {
                case HEAP_CONS:      return ESHKOL_TYPE_NAME_PAIR;
                case HEAP_FACT:      return ESHKOL_TYPE_NAME_FACT;
                case HEAP_LOGIC_VAR: return ESHKOL_TYPE_NAME_LOGIC_VAR;
                case HEAP_PROMISE:   return ESHKOL_TYPE_NAME_PROMISE;
                default:             return ESHKOL_TYPE_NAME_HEAP_OBJECT;
            }
        }
        default:               return ESHKOL_TYPE_NAME_UNKNOWN;
    }
}

/* eqv? on two inexact reals (R7RS 6.1): equal representations, so 0.0 and
 * -0.0 are distinct and a NaN equals itself -- the same bit comparison the
 * native eqv? emits. Shared by eq?/eqv? and equal? on flonums. */
static int vm_same_double_bits(double x, double y) {
    uint64_t bx, by;
    memcpy(&bx, &x, sizeof bx);
    memcpy(&by, &y, sizeof by);
    return bx == by;
}

static int vm_identity_equal(VM* vm, Value a, Value b) {
    if (a.type != b.type) return 0;
    switch ((int)a.type) {
        case VAL_NIL:   return 1;
        case VAL_BOOL:  return a.as.b == b.as.b;
        case VAL_INT:   return a.as.i == b.as.i;
        case VAL_CHAR:  return a.as.i == b.as.i;
        case VAL_FLOAT: return vm_same_double_bits(a.as.f, b.as.f);
        case VAL_SYMBOL: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        default: return a.as.ptr == b.as.ptr;
    }
}

/* Independently allocated numbers can be equivalent while retaining their
 * own object identity. Symbols retain the interned-name semantics above. */
static int vm_equivalent_value(VM* vm, Value a, Value b) {
    if (a.type != b.type) return 0;
    switch ((int)a.type) {
        case VAL_RATIONAL:
        case VAL_BIGNUM:
            return vm_bignum_compare_vals(vm, a, b) == 0;
        case VAL_I128:
            return memcmp(vm->heap.objects[a.as.ptr]->opaque.ptr,
                          vm->heap.objects[b.as.ptr]->opaque.ptr, sizeof(eshkol_i128_abi)) == 0;
        case VAL_COMPLEX: {
            VmComplex* az = (VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            VmComplex* bz = (VmComplex*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            return az && bz && vm_same_double_bits(az->real, bz->real) &&
                   vm_same_double_bits(az->imag, bz->imag);
        }
        default: return vm_identity_equal(vm, a, b);
    }
}

/**
 * @brief Deep structural equality (`equal?` per R7RS): recurses through pairs
 *        and vectors, compares strings by content and numbers by value.
 *        Numbers keep exactness distinctions (an exact int is not `equal?` to
 *        an inexact float), matching the native/reference path. The prior
 *        implementation compared pairs and vectors by heap identity, so
 *        freshly-built equal structures reported `#f`.
 */
/* ───────────────────────────────────────────────────────────────────────────
 * equal? carries its own stack
 *
 * A pair's spine was already iterated here; a datum nests in the CAR, and a
 * datum nests as deeply as the reader could read it, so the car descent and
 * the vector-element descent are carried on an explicit pending set too.  A
 * million-level quoted datum therefore compares on a constant number of
 * native frames.  The set starts inline and grows on the heap; if it cannot
 * grow, the comparison says so rather than answering from a partial walk.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef struct { Value a; Value b; } VmEqualPair;

typedef struct {
    VmEqualPair  inline_slots[32];
    VmEqualPair* slots;
    size_t       n;
    size_t       cap;
    int          heap;
    int          failed;
} VmEqualWork;

static void vm_equal_work_init(VmEqualWork* w) {
    w->slots = w->inline_slots;
    w->n = 0;
    w->cap = sizeof(w->inline_slots) / sizeof(w->inline_slots[0]);
    w->heap = 0;
    w->failed = 0;
}

static void vm_equal_work_free(VmEqualWork* w) {
    if (w->heap) free(w->slots);
    w->slots = w->inline_slots;
    w->heap = 0;
}

static int vm_equal_work_push(VmEqualWork* w, Value a, Value b) {
    if (w->n == w->cap) {
        const size_t next = w->cap * 2;
        VmEqualPair* grown;
        if (w->heap) {
            grown = (VmEqualPair*)realloc(w->slots, next * sizeof(VmEqualPair));
        } else {
            grown = (VmEqualPair*)malloc(next * sizeof(VmEqualPair));
            if (grown) memcpy(grown, w->slots, w->n * sizeof(VmEqualPair));
        }
        if (!grown) { w->failed = 1; return 0; }
        w->slots = grown;
        w->cap = next;
        w->heap = 1;
    }
    w->slots[w->n].a = a;
    w->slots[w->n].b = b;
    w->n++;
    return 1;
}

/* One step: answers for this pair outright, or queues the sub-pairs that
 * decide it.  A 0 return always means "not equal?". */
static int vm_deep_equal_step(VM* vm, Value a, Value b, VmEqualWork* work) {
    if (a.type != b.type) {
        /* Native #(...) literals use the tensor representation while
         * (vector ...) uses tagged vector slots. Preserve R7RS equal?
         * semantics across that internal boundary. */
        if ((a.type == VAL_VECTOR && b.type == VAL_TENSOR) ||
            (a.type == VAL_TENSOR && b.type == VAL_VECTOR)) {
            Value vv = a.type == VAL_VECTOR ? a : b;
            Value tv = a.type == VAL_TENSOR ? a : b;
            HeapObject* vo = vm->heap.objects[vv.as.ptr];
            HeapObject* to = vm->heap.objects[tv.as.ptr];
            VmVector* vector = (vo && vo->opaque.ptr) ? (VmVector*)vo->opaque.ptr : NULL;
            VmTensor* tensor = (to && to->opaque.ptr) ? (VmTensor*)to->opaque.ptr : NULL;
            if (!vector || !tensor || tensor->n_dims != 1 || vector->len != tensor->total)
                return 0;
            for (int i = 0; i < vector->len; ++i) {
                Value item = vector->items[i];
                double numeric;
                if (item.type == VAL_INT) numeric = (double)item.as.i;
                else if (item.type == VAL_FLOAT) numeric = item.as.f;
                else return 0;
                if (numeric != tensor->data[i]) return 0;
            }
            return 1;
        }
        return 0;
    }
    switch ((int)a.type) {
        case VAL_NIL:   return 1;
        case VAL_BOOL:  return a.as.b == b.as.b;
        case VAL_INT:   return a.as.i == b.as.i;
        case VAL_CHAR:  return a.as.i == b.as.i;
        case VAL_FLOAT: return vm_same_double_bits(a.as.f, b.as.f);
        case VAL_STRING: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        case VAL_SYMBOL: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        case VAL_PAIR: {
            /* Iterate the spine to avoid deep C recursion on long lists;
             * recurse only into each car. */
            while (a.type == VAL_PAIR && b.type == VAL_PAIR) {
                HeapObject* ao = vm->heap.objects[a.as.ptr];
                HeapObject* bo = vm->heap.objects[b.as.ptr];
                if (!ao || !bo) return 0;
                if (!vm_equal_work_push(work, ao->cons.car, bo->cons.car)) return 0;
                a = ao->cons.cdr;
                b = bo->cons.cdr;
            }
            /* The tails (a proper list's NIL included) decide it too. */
            return vm_equal_work_push(work, a, b);
        }
        case VAL_VECTOR: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmVector* av = (ao && ao->opaque.ptr) ? (VmVector*)ao->opaque.ptr : NULL;
            VmVector* bv = (bo && bo->opaque.ptr) ? (VmVector*)bo->opaque.ptr : NULL;
            if (!av || !bv) return av == bv;
            if (av->len != bv->len) return 0;
            int a_tensor_literal = ao->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL;
            int b_tensor_literal = bo->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL;
            if (a_tensor_literal || b_tensor_literal) {
                for (int i = 0; i < av->len; i++) {
                    Value ai = av->items[i], bi = bv->items[i];
                    double an, bn;
                    int a_numeric = ai.type == VAL_INT || ai.type == VAL_FLOAT;
                    int b_numeric = bi.type == VAL_INT || bi.type == VAL_FLOAT;
                    if (a_numeric && b_numeric) {
                        an = ai.type == VAL_INT ? (double)ai.as.i : ai.as.f;
                        bn = bi.type == VAL_INT ? (double)bi.as.i : bi.as.f;
                        if (an != bn) return 0; /* +/-0 equal; NaN unequal */
                    } else if (a_tensor_literal != b_tensor_literal) {
                        /* The native tensor/ordinary-vector bridge is 1-D
                         * and numeric; only two marked tensors descend. */
                        return 0;
                    } else if (!vm_equal_work_push(work, ai, bi)) {
                        return 0;
                    }
                }
                return 1;
            }
            for (int i = 0; i < av->len; i++)
                if (!vm_equal_work_push(work, av->items[i], bv->items[i])) return 0;
            return 1;
        }
        case VAL_BIGNUM: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmBignum* ab = (ao && ao->opaque.ptr) ? (VmBignum*)ao->opaque.ptr : NULL;
            VmBignum* bb = (bo && bo->opaque.ptr) ? (VmBignum*)bo->opaque.ptr : NULL;
            return ab && bb && bignum_compare(ab, bb) == 0;
        }
        case VAL_RATIONAL: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmRational* ar = (ao && ao->opaque.ptr) ? (VmRational*)ao->opaque.ptr : NULL;
            VmRational* br = (bo && bo->opaque.ptr) ? (VmRational*)bo->opaque.ptr : NULL;
            return ar && br && vm_rational_equal_exact(ar, br);
        }
        case VAL_I128: {
            eshkol_i128_abi* ap = (eshkol_i128_abi*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            eshkol_i128_abi* bp = (eshkol_i128_abi*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            return ap && bp && ap->lo == bp->lo && ap->hi == bp->hi;
        }
        case VAL_TENSOR: {
            /* Numeric vector literals compile to tensors in this VM, so
             * structural tensor equality is needed for equal? on such
             * "vectors" to match the native path. */
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmTensor* at = (ao && ao->opaque.ptr) ? (VmTensor*)ao->opaque.ptr : NULL;
            VmTensor* bt = (bo && bo->opaque.ptr) ? (VmTensor*)bo->opaque.ptr : NULL;
            if (!at || !bt) return at == bt;
            if (at->n_dims != bt->n_dims || at->total != bt->total) return 0;
            for (int i = 0; i < at->n_dims; i++)
                if (at->shape[i] != bt->shape[i]) return 0;
            for (int64_t i = 0; i < at->total; i++)
                if (at->data[i] != bt->data[i]) return 0;
            return 1;
        }
        case VAL_COMPLEX:
            /* equal? on numbers is eqv? (R7RS 6.1): by component value. */
            return vm_equivalent_value(vm, a, b);
        default:
            return a.as.ptr == b.as.ptr; /* eq? fallback for opaque types */
    }
}

/**
 * @brief Structural equality (R7RS equal?) on two VM values.
 *
 * Native stack use is constant in how deeply the values nest.  When the
 * pending set cannot grow, the VM reports it rather than answering from an
 * incomplete walk.
 */
static int vm_deep_equal(VM* vm, Value a, Value b) {
    VmEqualWork work;
    vm_equal_work_init(&work);
    int answer = vm_deep_equal_step(vm, a, b, &work);
    while (answer && work.n > 0) {
        const VmEqualPair pair = work.slots[--work.n];
        answer = vm_deep_equal_step(vm, pair.a, pair.b, &work);
    }
    if (work.failed) {
        fprintf(stderr, "ERROR: out of memory comparing two values structurally\n");
        vm->error = 1;
        answer = 0;
    }
    vm_equal_work_free(&work);
    return answer;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Scheme hash-table keys: hashed and compared by `equal?`
 *
 * A VM hash table stores pointers to boxed Values (vm_hash_box) and is made
 * with vm_hash_key_hash / vm_hash_key_equal (native 660). The hash is a
 * function of exactly what vm_deep_equal compares, so keys that are equal?
 * always hash alike: a string key is found by its characters, not by the
 * heap slot that holds it. Boxed numbers hash the components used in equality.
 * ═══════════════════════════════════════════════════════════════════════════ */
static uint64_t vm_hash_bignum(const VmBignum* b) {
    if (bignum_is_zero(b)) return eshkol_table_hash_pair(0, 0);
    return eshkol_table_hash_pair((uint64_t)b->sign,
        eshkol_table_hash(b->limbs, (size_t)b->n_limbs * sizeof(*b->limbs)));
}

static uint64_t vm_equal_hash(VM* vm, Value v, int depth, unsigned* remaining) {
    uint64_t h = (uint64_t)v.type;
    switch ((int)v.type) {
        case VAL_NIL:  return eshkol_table_hash_pair(h, 0);
        case VAL_BOOL: return eshkol_table_hash_pair(h, (uint64_t)(v.as.b != 0));
        case VAL_INT:
        case VAL_CHAR: return eshkol_table_hash_pair(h, (uint64_t)v.as.i);
        case VAL_FLOAT: {
            double f = v.as.f;
            uint64_t bits;
            memcpy(&bits, &f, sizeof(bits));
            return eshkol_table_hash_pair(h, bits);
        }
        case VAL_STRING:
        case VAL_SYMBOL: {
            VmString* str = vm_value_as_string(vm, v);
            if (!str) return h;
            return eshkol_table_hash_pair(h, eshkol_table_hash(str->data, (size_t)str->byte_len));
        }
        case VAL_PAIR: {
            /* Bound traversal of cyclic or shared structures. */
            while (v.type == VAL_PAIR && depth < 32 && *remaining) {
                --*remaining;
                HeapObject* o = vm->heap.objects[v.as.ptr];
                if (!o || o->type != HEAP_CONS) break;
                h = eshkol_table_hash_pair(h, vm_equal_hash(vm, o->cons.car, depth + 1, remaining));
                v = o->cons.cdr;
                if (v.type != VAL_PAIR)
                    return eshkol_table_hash_pair(h, vm_equal_hash(vm, v, depth + 1, remaining));
            }
            return eshkol_table_hash_pair(h, VAL_PAIR);
        }
        case VAL_VECTOR:
        case VAL_TENSOR: {
            // Numeric vector and tensor elements share the equality domain of doubles.
            HeapObject* o = vm->heap.objects[v.as.ptr];
            if (!o || !o->opaque.ptr) return eshkol_table_hash_pair(0x5e9, 0);
            VmVector* vec = v.type == VAL_VECTOR ? (VmVector*)o->opaque.ptr : NULL;
            VmTensor* tensor = vec ? NULL : (VmTensor*)o->opaque.ptr;
            int64_t length = vec ? vec->len : tensor->total;
            h = eshkol_table_hash_pair(0x5e9, (uint64_t)length);
            if (depth >= 32 || (tensor && !tensor->data)) return h;
            for (int64_t i = 0; i < length && *remaining; ++i) {
                --*remaining;
                double number;
                if (tensor) number = tensor->data[i];
                else {
                    Value item = vec->items[i];
                    if (item.type == VAL_FLOAT) number = item.as.f;
                    else if (item.type == VAL_INT) number = (double)item.as.i;
                    else {
                        h = eshkol_table_hash_pair(h, vm_equal_hash(vm, item, depth + 1, remaining));
                        continue;
                    }
                }
                if (number == 0.0) number = 0.0;
                h = eshkol_table_hash_pair(h, eshkol_table_hash(&number, sizeof(number)));
            }
            return h;
        }
        case VAL_BIGNUM:
            return vm_hash_bignum((VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr);
        case VAL_RATIONAL: {
            VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            return r->is_big
                ? eshkol_table_hash_pair(vm_hash_bignum(r->big_num), vm_hash_bignum(r->big_den))
                : eshkol_table_hash_pair((uint64_t)r->num, (uint64_t)r->denom);
        }
        case VAL_I128:
            return eshkol_table_hash(vm->heap.objects[v.as.ptr]->opaque.ptr, sizeof(eshkol_i128_abi));
        case VAL_COMPLEX: {
            VmComplex* z = (VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            const double components[] = {z->real, z->imag};
            return eshkol_table_hash(components, sizeof(components));
        }
        default:
            return eshkol_table_hash_pair(h, (uint64_t)(uint32_t)v.as.ptr);   /* identity */
    }
}

static uint64_t vm_hash_key_hash(void* ctx, const void* key) {
    unsigned remaining = 4096;
    return vm_equal_hash((VM*)ctx, *(const Value*)key, 0, &remaining);
}

static int vm_hash_key_equal(void* ctx, const void* a, const void* b) {
    return vm_deep_equal((VM*)ctx, *(const Value*)a, *(const Value*)b);
}

/** @brief Box a Value for storage in a VM hash table (keys and values). */
static Value* vm_hash_box(VM* vm, Value v) {
    Value* box = (Value*)vm_alloc(&vm->heap.regions, sizeof(Value));
    if (box) *box = v;
    return box;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Bignum-aware arithmetic helpers
 *
 * The base VM's arithmetic/comparison opcodes and native builtins coerced
 * operands through as_number(), which returns 0.0 for a VAL_BIGNUM. Any
 * expression whose exact result overflows int64 (e.g. (+ (expt 7 41) 13),
 * (modulo (expt 10 26) 3)) therefore silently produced a wrong small value on
 * the VM path while the native/JIT/AOT paths stayed correct. These helpers let
 * the ops promote to the arena bignum runtime (vm_bignum.c) whenever a bignum
 * operand appears or an int64 op overflows.
 * ═══════════════════════════════════════════════════════════════════════════ */

/** @brief True when either operand is a heap-boxed bignum. */
static inline int vm_either_bignum(Value a, Value b) {
    return a.type == VAL_BIGNUM || b.type == VAL_BIGNUM;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * R7RS numeric-tower TAG CLASSIFICATION (SW-31)
 *
 * Every numeric type predicate on the VM used to spell its own tag test inline,
 * and each spelled a DIFFERENT, shorter list than the tower actually has. The
 * result was a predicate family that denied whole numeric classes: (number? 1/3)
 * and (number? (expt 2 100)) were #f, (rational? 5) and (rational? 5.0) were #f,
 * (complex? 5) was #f, and (integer? 5.5) was #t because `integer?` was compiled
 * to the very same opcode as `number?`. Routing every predicate through these
 * four functions means a tag can only be forgotten in one place, and adding a
 * numeric tag later updates the whole family at once.
 *
 * Semantics follow R7RS 6.2.1's tower (number > complex > real > rational >
 * integer) and are pinned against the native engine, which was already correct:
 *   number?/complex?  every numeric tag
 *   real?             every numeric tag except COMPLEX
 *   rational?         every real that is FINITE (so 5.5 is rational, +inf.0 is not)
 *   integer?          every real with no fractional part (so 5.0 is an integer,
 *                     5.5 and 1/3 are not; a normalized rational never is)
 * ═══════════════════════════════════════════════════════════════════════════ */

/** @brief `number?` / `complex?` — every tag in the numeric tower. */
static inline int vm_tag_is_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_COMPLEX || v.type == VAL_I128;
}

/** @brief `real?` — the tower minus COMPLEX. */
static inline int vm_tag_is_real(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_I128;
}

/** @brief `rational?` — a real with a finite value (NaN and the infinities are
 *         real but not rational). */
static inline int vm_num_is_rational(Value v) {
    if (v.type == VAL_FLOAT) return isfinite(v.as.f);
    return vm_tag_is_real(v);
}

/** @brief `integer?` — a real whose value has no fractional part. An exact
 *         rational is always normalized, so a live VAL_RATIONAL never has
 *         denominator 1 and is never an integer. */
static int vm_num_is_integer(VM* vm, Value v) {
    if (v.type == VAL_INT || v.type == VAL_BIGNUM || v.type == VAL_I128) return 1;
    if (v.type == VAL_FLOAT) return isfinite(v.as.f) && v.as.f == floor(v.as.f);
    if (v.type == VAL_RATIONAL && vm) {
        VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!r) return 0;
        return r->is_big ? vm_bn_is_i64(r->big_den, 1) : (r->denom == 1);
    }
    return 0;
}

/** @brief `odd?` — parity of an integer-valued operand, exact for bignums.
 *         A bignum's parity is the low bit of its least significant limb; the
 *         old code truncated as_number()'s 0.0 and answered "even" for every
 *         bignum. */
static int vm_num_parity_is_odd(VM* vm, Value v) {
    if (v.type == VAL_INT || v.type == VAL_CHAR) return (v.as.i & 1) != 0;
    if (v.type == VAL_BIGNUM && vm) {
        VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!b || b->n_limbs == 0) return 0;   /* zero is even */
        return (b->limbs[0] & 1u) != 0;
    }
    double d = as_number_vm(vm, v);
    return fmod(d, 2.0) != 0.0;
}

/** @brief True when @p v is an exact number (used by the sign predicates so a
 *         heap-boxed exact value is compared exactly instead of through a
 *         double that reads it as 0.0). */
static inline int vm_tag_is_exact_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_I128;
}

/** @brief True when either operand is an EXACT value too wide for the plain
 *         int64/double compare paths — a bignum or a rational.
 *
 *  SW-18: the comparison opcodes guarded their exact path with
 *  vm_either_bignum() alone, so a pair of RATIONALs (or a rational against a
 *  fixnum) fell through to as_number_vm() and was compared as doubles.  Two
 *  distinct exact values that round to the same flonum then compared EQUAL:
 *  `(< (/ (expt 2 100) 3) (/ (+ (expt 2 100) 1) 3))` answered #f where native
 *  answers #t.  Comparison must be exact whenever both operands are exact;
 *  vm_bignum_compare_vals() routes a FLOAT operand back to doubles itself, so
 *  inexact contagion is preserved. */
static inline int vm_either_exact_wide(Value a, Value b) {
    return a.type == VAL_BIGNUM || b.type == VAL_BIGNUM ||
           a.type == VAL_RATIONAL || b.type == VAL_RATIONAL;
}

/** @brief True when either operand is a forward-mode differentiation
 *         carrier (VAL_DUAL or its second-order twin VAL_HYPER_DUAL).
 *
 * SW-158: every comparison dispatch (the vm_exec_lt/gt/le/ge/eq() opcode
 * bodies in vm_ops.c, and the first-class-closure copies at cases 146-150
 * below) must test this BEFORE vm_either_exact_wide(), mirroring the native
 * `<`/`>`/`<=`/`>=`/`=` fix (ArithmeticCodegen::compare, ESH-0410 pattern)
 * and the min/max dual arm already handled above at cases 33/34. Without
 * it, a comparison against an exact rational/bignum let
 * vm_either_exact_wide() steal the dispatch, and vm_bignum_compare_vals()
 * -- via vm_coerce_rational()/vm_coerce_bignum(), neither of which knows
 * about VAL_DUAL/VAL_HYPER_DUAL -- read the carrier's tag/heap index as if
 * it were an exact operand instead of extracting its primal. Every
 * conditional branching on a differentiand's comparison then silently took
 * the wrong side and `derivative`/`derivative-n`/`taylor` answered 0. */
static inline int vm_either_ad_carrier(Value a, Value b) {
    return a.type == VAL_DUAL || b.type == VAL_DUAL ||
           a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL;
}

/** @brief Coerce an integer-ish Value to a VmBignum*. VAL_BIGNUM returns its
 *         heap payload directly; VAL_INT/VAL_CHAR (and anything else, best
 *         effort) is materialised as a fresh bignum. NULL only on alloc
 *         failure. */
static VmBignum* vm_coerce_bignum(VM* vm, Value v) {
    if (v.type == VAL_BIGNUM)
        return (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    int64_t iv = (v.type == VAL_INT || v.type == VAL_CHAR)
        ? v.as.i : (int64_t)as_number(v);
    return bignum_from_int64(&vm->heap.regions, iv);
}

/** @brief Push a bignum result, demoting it back to a fixnum (VAL_INT) when it
 *         fits in int64 so downstream ops and eqv?/= keep matching the native
 *         fixnum path. Sets vm->error if @p b is NULL. */
static void vm_push_bignum_norm(VM* vm, VmBignum* b) {
    if (!b) { vm->error = 1; return; }
    int ov = 0;
    int64_t iv = bignum_to_int64(b, &ov);
    if (!ov) vm_push(vm, INT_VAL(iv));
    else VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b);
}

/** @brief Push an exact rational result in its canonical tagged form: an
 *         integer (fixnum or bignum) when the reduced denominator is 1,
 *         otherwise a VAL_RATIONAL heap box.  Sets vm->error if @p r is NULL.
 *
 *  SW-18: every exact rational result funnels through here so that "denominator
 *  reduced to 1" collapses to an integer on the bignum path exactly as it
 *  already did on the int64 path — otherwise `(/ (expt 2 100) 4)` would answer
 *  a rational-with-denominator-1 instead of the integer native prints. */
static void vm_push_rational_norm(VM* vm, VmRational* r) {
    if (!r) { vm->error = 1; return; }
    if (r->is_big) {
        if (vm_bn_is_i64(r->big_den, 1)) { vm_push_bignum_norm(vm, r->big_num); return; }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; return; }
        vm->heap.objects[ptr]->type = HEAP_RATIONAL;
        vm->heap.objects[ptr]->opaque.ptr = r;
        vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr});
        return;
    }
    if (r->denom == 1) { vm_push(vm, INT_VAL(r->num)); return; }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_RATIONAL;
    vm->heap.objects[ptr]->opaque.ptr = r;
    vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr});
}

/** @brief Materialize any exact operand as a VmRational for the exact rational
 *         layer: a VAL_RATIONAL yields its payload, a fixnum/char yields n/1,
 *         and a VAL_BIGNUM yields the bignum over 1.  @p scratch is written for
 *         the non-rational cases and returned. */
static const VmRational* vm_coerce_rational(VM* vm, Value v, VmRational* scratch) {
    if (v.type == VAL_RATIONAL)
        return (const VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    scratch->num = 0; scratch->denom = 1;
    scratch->is_big = 0; scratch->big_num = NULL; scratch->big_den = NULL;
    if (v.type == VAL_BIGNUM) {
        scratch->is_big = 1;
        scratch->big_num = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        scratch->big_den = bignum_from_int64(&vm->heap.regions, 1);
        if (!scratch->big_den) return NULL;
        return scratch;
    }
    scratch->num = (v.type == VAL_INT || v.type == VAL_CHAR)
                 ? v.as.i : (int64_t)as_number(v);
    return scratch;
}

static const VmRational* vm_taylor_exact_primal(VM* vm, Value v,
                                                VmDual* dual,
                                                VmRational* scratch) {
    if (dual && vm_dual_taylor_is_exact(dual))
        return vm_dual_taylor_exact_coeff(dual, 0);
    if (dual && vm_dual_is_level(dual))
        return vm_dual_exact_value(dual) ? vm_dual_exact_value(dual)
             : vm_rational_from_double_exact(&vm->heap.regions, dual->primal);
    if (dual && vm_dual_is_taylor(dual))
        return vm_rational_from_double_exact(&vm->heap.regions,
                                             vm_dual_taylor_coeff(dual, 0));
    if (v.type == VAL_FLOAT)
        return vm_rational_from_double_exact(&vm->heap.regions, v.as.f);
    if (v.type != VAL_INT && v.type != VAL_CHAR &&
        v.type != VAL_RATIONAL && v.type != VAL_BIGNUM)
        return NULL;
    return vm_coerce_rational(vm, v, scratch);
}

/** @brief MS-05 / SW-167: exact `sqrt` over the VM's exact tower.
 *
 *  R7RS 6.2.6: the square root of an exact number whose root is exact must
 *  itself be exact ((sqrt 16) => 4, not 4.0; (sqrt 1/4) => 1/2). Mirrors
 *  native eshkol_exact_sqrt_tagged (lib/core/rational.cpp): takes the n=2
 *  integer root of `a`'s numerator and denominator independently
 *  (bignum_iroot), and only reports success when BOTH verify exactly.
 *
 *  Precondition: `a` is non-negative (the caller has already routed a
 *  negative exact operand to vm_math_promote_negative's complex-promotion
 *  path instead, so this function never has to consider sign).
 *
 *  @return 1 and pushes the exact result on success; 0 (nothing pushed,
 *          nothing popped) when the exact root does not exist, so the
 *          caller falls back to its own inexact sqrt(). */
static int vm_exact_sqrt(VM* vm, Value a) {
    VmRegionStack* rs = &vm->heap.regions;
    VmRational scratch;
    const VmRational* r = vm_coerce_rational(vm, a, &scratch);
    if (!r) return 0;
    VmBignum* num_bn = vm_rat_num_bn(rs, r);
    VmBignum* den_bn = vm_rat_den_bn(rs, r);
    if (!num_bn || !den_bn) return 0;

    int num_exact = 0, den_exact = 0;
    VmBignum* num_root = bignum_iroot(rs, num_bn, 2, &num_exact);
    VmBignum* den_root = bignum_iroot(rs, den_bn, 2, &den_exact);
    if (num_exact && den_exact && num_root && den_root) {
        vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_root, den_root));
        return 1;
    }
    return 0;
}

/** @brief MS-05 / SW-167: `(expt base exponent)` for a fractional exact
 *  rational exponent over the VM's exact tower (an integer exponent is
 *  already exact via the bignum_pow_tagged-equivalent branches inlined at
 *  native call id 32's dispatch above this helper's call site).
 *
 *  Mirrors native eshkol_exact_rational_pow_tagged: for a NON-NEGATIVE
 *  `base` (VAL_INT / VAL_BIGNUM / VAL_RATIONAL), takes the exponent's
 *  denominator-th root of base's numerator and denominator independently,
 *  then raises each root to the exponent's numerator (sign inverts
 *  num/den). A negative base returns 0 unconditionally: R7RS does not
 *  promise an exact (or even real) result there, and expt has never
 *  promoted to complex the way sqrt/log do (there is no exact-complex
 *  tower to land an exact fractional power of a negative base in).
 *
 *  @return 1 and pushes the exact result on success; 0 (nothing pushed,
 *          nothing popped) otherwise, so the caller falls back to its own
 *          inexact pow(). */
static int vm_exact_rational_pow(VM* vm, Value base, Value exponent) {
    if (exponent.type != VAL_RATIONAL) return 0;
    if (as_number_vm(vm, base) < 0.0) return 0;

    VmRegionStack* rs = &vm->heap.regions;
    VmRational base_scratch;
    const VmRational* br = vm_coerce_rational(vm, base, &base_scratch);
    if (!br) return 0;
    const VmRational* er = (const VmRational*)vm->heap.objects[exponent.as.ptr]->opaque.ptr;

    VmBignum* p_bn = vm_rat_num_bn(rs, er);
    VmBignum* q_bn = vm_rat_den_bn(rs, er);
    if (!p_bn || !q_bn) return 0;

    int ov_q = 0;
    int64_t q_i64 = bignum_to_int64(q_bn, &ov_q);
    if (ov_q || q_i64 <= 0) return 0;

    int p_negative = bignum_sign(p_bn) < 0;
    VmBignum* p_abs = p_negative ? bignum_neg(rs, p_bn) : p_bn;
    int ov_p = 0;
    int64_t p_i64 = p_abs ? bignum_to_int64(p_abs, &ov_p) : 0;
    if (!p_abs || ov_p || p_i64 < 0) return 0;

    VmBignum* num_bn = vm_rat_num_bn(rs, br);
    VmBignum* den_bn = vm_rat_den_bn(rs, br);
    if (!num_bn || !den_bn) return 0;
    if (p_negative && bignum_is_zero(num_bn)) return 0;  /* 0^negative: undefined */

    int num_exact = 0, den_exact = 0;
    VmBignum* num_root = bignum_iroot(rs, num_bn, (uint64_t)q_i64, &num_exact);
    VmBignum* den_root = bignum_iroot(rs, den_bn, (uint64_t)q_i64, &den_exact);
    if (!num_exact || !den_exact || !num_root || !den_root) return 0;

    VmBignum* num_final = bignum_pow(rs, num_root, (uint64_t)p_i64);
    VmBignum* den_final = bignum_pow(rs, den_root, (uint64_t)p_i64);
    if (!num_final || !den_final) return 0;

    if (p_negative) vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, den_final, num_final));
    else            vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_final, den_final));
    return 1;
}

/** @brief Compute (a op b) exactly in the bignum domain and push the
 *         normalized result. @p op is one of '+','-','*','q' (quotient),
 *         'r' (remainder), 'm' (R7RS modulo). A float operand on +,-,* falls
 *         back to inexact float (R7RS contagion). Division by zero sets
 *         vm->error. */
static void vm_bignum_arith(VM* vm, Value a, Value b, char op) {
    /* Bignum mixed with an inexact float → inexact float.  Division is
     * included: inexactness is contagious, so `(/ <bignum> 0.0)` is IEEE-754
     * division yielding ±inf.0 / +nan.0 rather than an error. */
    if ((op == '+' || op == '-' || op == '*' || op == '/') &&
        (a.type == VAL_FLOAT || b.type == VAL_FLOAT)) {
        double x = (a.type == VAL_BIGNUM)
            ? bignum_to_double((VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)
            : as_number(a);
        double y = (b.type == VAL_BIGNUM)
            ? bignum_to_double((VmBignum*)vm->heap.objects[b.as.ptr]->opaque.ptr)
            : as_number(b);
        double r = (op == '+') ? x + y : (op == '-') ? x - y
                 : (op == '*') ? x * y : x / y;
        vm_push(vm, FLOAT_VAL(r));
        return;
    }
    VmRegionStack* rs = &vm->heap.regions;
    VmBignum* ab = vm_coerce_bignum(vm, a);
    VmBignum* bb = vm_coerce_bignum(vm, b);
    if (!ab || !bb) { vm->error = 1; return; }
    if ((op == '/' || op == 'q' || op == 'r' || op == 'm') && bignum_is_zero(bb)) {
        vm_raise_error_msg(vm, op == 'q' ? VM_QUOTIENT_DIV_ZERO
                             : op == 'r' ? VM_REMAINDER_DIV_ZERO
                             : op == 'm' ? VM_MODULO_DIV_ZERO
                             : VM_EXACT_DIV_ZERO);
        return;
    }
    VmBignum* r = NULL;
    switch (op) {
    case '+': r = bignum_add(rs, ab, bb); break;
    case '-': r = bignum_sub(rs, ab, bb); break;
    case '*': r = bignum_mul(rs, ab, bb); break;
    case 'q': r = bignum_div(rs, ab, bb); break;
    case 'r': r = bignum_mod(rs, ab, bb); break;
    case '/': {
        /* Exact bignum `/`.  A zero divisor is a fatal exact division by zero
         * (native raises "bignum division by zero").  An even division yields
         * the exact quotient; a non-even one yields an EXACT RATIONAL.
         *
         * SW-18 / ESH-0105: this used to answer the correctly-rounded double
         * for the non-even case, because VmRational was int64/int64 and could
         * not hold a bignum numerator — `(/ (expt 2 100) 3)` printed
         * 4.2255020007607644e+29 where native prints
         * 1267650600228229401496703205376/3.  R7RS 6.2.2 requires an exact
         * operation on exact operands to stay exact, and the rational
         * substrate is bignum-capable now, so the exact result is built
         * instead of rounded. */
        VmBignum* rem = bignum_mod(rs, ab, bb);
        if (rem && bignum_is_zero(rem)) { r = bignum_div(rs, ab, bb); break; }
        vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, ab, bb));
        return;
    }
    case 'm': {
        /* R7RS modulo: result carries the sign of the divisor. bignum_mod
         * returns the truncated remainder (sign of the dividend), so adjust
         * by adding the divisor when the signs disagree. */
        r = bignum_mod(rs, ab, bb);
        if (r && !bignum_is_zero(r) && bignum_sign(r) != bignum_sign(bb))
            r = bignum_add(rs, r, bb);
        break;
    }
    default:
        fprintf(stderr, "ERROR: unsupported bignum operation '%c'\n", op);
        vm->error = 1; return;
    }
    vm_push_bignum_norm(vm, r);
}

/** @brief Three-way compare of two integer-ish values through the bignum
 *         domain (-1/0/1). A float operand compares via double. */
static int vm_bignum_compare_vals(VM* vm, Value a, Value b) {
    /* A FLOAT operand cannot enter the integer bignum domain: vm_coerce_bignum()
     * would materialise it from (int64_t)as_number(), which truncates a flonum.
     * Inexactness is contagious, so comparing through doubles is correct there. */
    if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
        double x = as_number_vm(vm, a);
        double y = as_number_vm(vm, b);
        return (x < y) ? -1 : (x > y) ? 1 : 0;
    }
    /* SW-18: a RATIONAL against a BIGNUM is EXACT vs EXACT.  Routing it through
     * doubles made `(< (/ (expt 2 100) 3) (/ (+ (expt 2 100) 1) 3))` answer
     * "equal" — both operands round to the same flonum.  Compare in the exact
     * rational domain instead, which subsumes the integer case. */
    if (a.type == VAL_RATIONAL || b.type == VAL_RATIONAL) {
        VmRational a_scratch, b_scratch;
        const VmRational* ar = vm_coerce_rational(vm, a, &a_scratch);
        const VmRational* br = vm_coerce_rational(vm, b, &b_scratch);
        if (!ar || !br) return 0;
        return vm_rational_compare_exact(&vm->heap.regions, ar, br);
    }
    VmBignum* ab = vm_coerce_bignum(vm, a);
    VmBignum* bb = vm_coerce_bignum(vm, b);
    if (!ab || !bb) return 0;
    return bignum_compare(ab, bb);
}

/* ── i128 (native fixed-width 128-bit integer) VM helpers ──────────────────
 *
 * i128 is a DISTINCT wrapping fixed-width type off the numeric tower. The VM
 * boxes the {lo,hi} payload as a HEAP_I128 opaque on its region heap and shares
 * the exact arithmetic core in <eshkol/core/i128.h> with the native runtime, so
 * both substrates compute bit-identical results. Error policy matches the base
 * VM's own integer arithmetic (fatal vm->error on div-by-zero / bad operand /
 * out-of-range shift), rather than the native path's catchable raise. */
static int32_t vm_box_i128(VM* vm, __int128 value) {
    eshkol_i128_abi* pl =
        (eshkol_i128_abi*)vm_alloc(&vm->heap.regions, sizeof(eshkol_i128_abi));
    if (!pl) { vm->error = 1; return -1; }
    *pl = eshkol_i128_to_abi(value);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return -1; }
    vm->heap.objects[ptr]->type = HEAP_I128;
    vm->heap.objects[ptr]->opaque.ptr = pl;
    return ptr;
}

__int128 vm_unbox_i128(VM* vm, Value v) {
    return eshkol_i128_from_abi(
        *(eshkol_i128_abi*)vm->heap.objects[v.as.ptr]->opaque.ptr);
}

/* Coerce an operand to a native __int128. i128 unboxes; an exact fixnum widens
 * (the value, NOT a tower promotion). Anything else sets *ok = 0. */
static __int128 vm_coerce_i128(VM* vm, Value v, int* ok) {
    if (v.type == VAL_I128) { *ok = 1; return vm_unbox_i128(vm, v); }
    if (v.type == VAL_INT)  { *ok = 1; return (__int128)v.as.i; }
    *ok = 0;
    return 0;
}

/* Convert numeric division operands only after inexactness has been detected.
 * `as_number()` does not understand heap-backed bignums/rationals, and the
 * ordinary VM numeric coercion does not unbox i128. */
static double vm_division_number_to_double(VM* vm, Value v) {
    if (v.type == VAL_I128) return (double)vm_unbox_i128(vm, v);
    return as_number_vm(vm, v);
}

/* Box and push a computed __int128 result. */
void vm_push_i128(VM* vm, __int128 value) {
    int32_t ptr = vm_box_i128(vm, value);
    if (ptr < 0) return;   /* vm->error already set */
    vm_push(vm, (Value){.type = VAL_I128, .as.ptr = ptr});
}

/** Write one value to an arbitrary VM output port using either display or
 * R7RS external-representation syntax.  Keeping this port-aware serializer
 * beside native dispatch lets `(write value port)` work for file and string
 * ports instead of silently falling back to stdout. */
/* ───────────────────────────────────────────────────────────────────────────
 * Writing to a port carries its own stack
 *
 * Same shape as the console printer in vm_core.c: a list's spine was already
 * walked iteratively, and the CAR descent and the vector-element descent are
 * carried on an explicit work stack, so a datum nested as deeply as the
 * reader could read it is written in full on a constant number of native
 * frames.  A list or vector body carries its cursor rather than being
 * expanded up front, so a long sequence costs one item, not one per element.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef enum { VW_VALUE, VW_LIST_REST, VW_VECTOR_REST, VW_TEXT } VmWriteWorkKind;

typedef struct {
    VmWriteWorkKind kind;
    Value           value;
    int             index;
    const char*     text;
} VmWriteWork;

typedef struct {
    VmWriteWork  inline_slots[64];
    VmWriteWork* slots;
    size_t       n;
    size_t       cap;
    int          heap;
    int          failed;
} VmWriteStack;

static void vw_init(VmWriteStack* st) {
    st->slots = st->inline_slots;
    st->n = 0;
    st->cap = sizeof(st->inline_slots) / sizeof(st->inline_slots[0]);
    st->heap = 0;
    st->failed = 0;
}

static void vw_free(VmWriteStack* st) {
    if (st->heap) free(st->slots);
    st->slots = st->inline_slots;
    st->heap = 0;
}

static void vw_push(VmWriteStack* st, VmWriteWorkKind kind, Value v,
                    int index, const char* text) {
    if (st->failed) return;
    if (st->n == st->cap) {
        const size_t next = st->cap * 2;
        VmWriteWork* grown;
        if (st->heap) {
            grown = (VmWriteWork*)realloc(st->slots, next * sizeof(VmWriteWork));
        } else {
            grown = (VmWriteWork*)malloc(next * sizeof(VmWriteWork));
            if (grown) memcpy(grown, st->slots, st->n * sizeof(VmWriteWork));
        }
        if (!grown) { st->failed = 1; return; }
        st->slots = grown;
        st->cap = next;
        st->heap = 1;
    }
    st->slots[st->n].kind = kind;
    st->slots[st->n].value = v;
    st->slots[st->n].index = index;
    st->slots[st->n].text = text;
    st->n++;
}

/* Emits one value, queueing the parts of it that are themselves values. */
static void vm_write_value_step(VM* vm, Value value, VmPort* port,
                                int write_syntax, VmWriteStack* st) {
    char number[160];
    if (!vm || !port) return;
    switch ((int)value.type) {
    case VAL_NIL: vm_port_write_cstr(port, "()"); break;
    case VAL_INT:
        snprintf(number, sizeof(number), "%lld", (long long)value.as.i);
        vm_port_write_cstr(port, number);
        break;
    case VAL_FLOAT:
        eshkol_dtoa_shortest(number, sizeof(number), value.as.f);
        vm_port_write_cstr(port, number);
        break;
    case VAL_BOOL: vm_port_write_cstr(port, value.as.b ? "#t" : "#f"); break;
    case VAL_CHAR: {
        if (write_syntax) {
            if (value.as.i == ' ') { vm_port_write_cstr(port, "#\\space"); break; }
            if (value.as.i == '\n') { vm_port_write_cstr(port, "#\\newline"); break; }
            if (value.as.i == '\t') { vm_port_write_cstr(port, "#\\tab"); break; }
            vm_port_write_cstr(port, "#\\");
        }
        char bytes[4];
        int count = vm_utf8_encode((int)value.as.i, bytes);
        if (count > 0) vm_port_write_bytes(port, bytes, count);
        break;
    }
    case VAL_STRING:
    case VAL_SYMBOL: {
        VmString* string = vm_value_as_string(vm, value);
        int quote = write_syntax && value.type == VAL_STRING;
        /* `write` of a symbol whose name the R7RS 7.1.1 <identifier> grammar
         * cannot spell bare goes out between vertical lines, escaped — the
         * same decision, from the same shared predicate, that the native
         * writer makes, so both substrates emit the same bytes and both
         * round-trip through their own reader. `display` and bare-spellable
         * names fall through to the plain emit below. */
        if (write_syntax && value.type == VAL_SYMBOL && string && string->data &&
            eshkol_symbol_needs_bars(string->data, (size_t)string->byte_len)) {
            size_t body_len = eshkol_symbol_escaped_body_len(
                string->data, (size_t)string->byte_len);
            char* body = (char*)malloc(body_len + 1);
            if (body) {
                eshkol_symbol_escape_body(string->data,
                                          (size_t)string->byte_len, body);
                vm_port_write_cstr(port, "|");
                vm_port_write_bytes(port, body, (int)body_len);
                vm_port_write_cstr(port, "|");
                free(body);
                break;
            }
            /* allocation failure: fall through and emit the raw name */
        }
        if (quote) vm_port_write_cstr(port, "\"");
        if (string && string->data) {
            for (int i = 0; i < string->byte_len; ++i) {
                unsigned char ch = (unsigned char)string->data[i];
                if (quote && ch == '"') vm_port_write_cstr(port, "\\\"");
                else if (quote && ch == '\\') vm_port_write_cstr(port, "\\\\");
                else if (quote && ch == '\n') vm_port_write_cstr(port, "\\n");
                else if (quote && ch == '\r') vm_port_write_cstr(port, "\\r");
                else if (quote && ch == '\t') vm_port_write_cstr(port, "\\t");
                else vm_port_write_bytes(port, (const char*)&string->data[i], 1);
            }
        }
        if (quote) vm_port_write_cstr(port, "\"");
        break;
    }
    case VAL_PAIR: {
        /* A fact is a heap wrapper around its `(predicate arg ...)` datum;
         * write the datum, as the stdout printer and native both do, rather
         * than the wrapper (which would add a level of parentheses). */
        if (is_valid_heap_ptr(vm, value.as.ptr) &&
            vm->heap.objects[value.as.ptr]->type == HEAP_FACT) {
            vw_push(st, VW_VALUE, vm->heap.objects[value.as.ptr]->cons.car, 0, NULL);
            break;
        }
        vm_port_write_cstr(port, "(");
        vw_push(st, VW_LIST_REST, value, 0 /* this is the first element */, NULL);
        break;
    }
    case VAL_TENSOR:
        vm_write_tensor(vm, value, port);
        break;
    case VAL_VECTOR: {
        vm_port_write_cstr(port, "#(");
        vw_push(st, VW_VECTOR_REST, value, 0, NULL);
        break;
    }
    case VAL_COMPLEX: {
        VmComplex* z = (VmComplex*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!z) { vm_port_write_cstr(port, "<complex>"); break; }
        char real[48], imag[48];
        eshkol_dtoa_shortest(real, sizeof(real), z->real);
        eshkol_dtoa_shortest(imag, sizeof(imag), z->imag);
        if (z->real != 0.0) vm_port_write_cstr(port, real);
        if (z->imag == 1.0) vm_port_write_cstr(port, "+i");
        else if (z->imag == -1.0) vm_port_write_cstr(port, "-i");
        else {
            if (imag[0] != '-' && imag[0] != '+') vm_port_write_cstr(port, "+");
            vm_port_write_cstr(port, imag);
            vm_port_write_cstr(port, "i");
        }
        break;
    }
    case VAL_RATIONAL: {
        VmRational* rational = (VmRational*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!rational) { vm_port_write_cstr(port, "#<rational>"); break; }
        if (rational->is_big) {
            char* ns = bignum_to_string(&vm->heap.regions, rational->big_num);
            char* ds = bignum_to_string(&vm->heap.regions, rational->big_den);
            if (ns && ds) {
                vm_port_write_cstr(port, ns);
                if (!vm_bn_is_i64(rational->big_den, 1)) {
                    vm_port_write_cstr(port, "/");
                    vm_port_write_cstr(port, ds);
                }
            } else {
                vm_port_write_cstr(port, "#<rational>");
            }
        } else {
            snprintf(number, sizeof(number), "%lld/%lld", (long long)rational->num,
                     (long long)rational->denom);
            vm_port_write_cstr(port, number);
        }
        break;
    }
    case VAL_BIGNUM: {
        VmBignum* bignum = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        char* text = bignum ? bignum_to_string(&vm->heap.regions, bignum) : NULL;
        vm_port_write_cstr(port, text ? text : "#<bignum>");
        break;
    }
    case VAL_I128: {
        eshkol_i128_abi* pl = (eshkol_i128_abi*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!pl) { vm_port_write_cstr(port, "#<i128>"); break; }
        char text[ESHKOL_I128_STR_MAX];
        eshkol_i128_format(eshkol_i128_from_abi(*pl), text);
        vm_port_write_cstr(port, text);
        break;
    }
    case VAL_EOF: vm_port_write_cstr(port, "#<eof>"); break;
    case VAL_VOID: break;
    case VAL_CLOSURE: vm_print_closure(vm, value, port, write_syntax); break;
    default:
        snprintf(number, sizeof(number), "#<value:%d>", (int)value.type);
        vm_port_write_cstr(port, number);
        break;
    }
}

/**
 * @brief Writes a value to @p port, in display form or R7RS write form.
 *
 * Native stack use is constant in how deeply the value nests.  When the work
 * stack cannot grow, the remaining structure is elided rather than the
 * process ending, and the elision is visible in what was written.
 */
static void vm_write_value_port(VM* vm, Value value, VmPort* port,
                                int write_syntax) {
    if (!vm || !port) return;
    VmWriteStack st;
    vw_init(&st);
    vm_write_value_step(vm, value, port, write_syntax, &st);
    while (st.n > 0 && !st.failed) {
        const VmWriteWork w = st.slots[--st.n];
        switch (w.kind) {
        case VW_VALUE:
            vm_write_value_step(vm, w.value, port, write_syntax, &st);
            break;
        case VW_TEXT:
            vm_port_write_cstr(port, w.text);
            break;
        case VW_LIST_REST: {
            Value cursor = w.value;
            if (cursor.type == VAL_PAIR) {
                if (w.index) vm_port_write_cstr(port, " ");
                HeapObject* cell = vm->heap.objects[cursor.as.ptr];
                vw_push(&st, VW_LIST_REST, cell->cons.cdr, 1, NULL);
                vw_push(&st, VW_VALUE, cell->cons.car, 0, NULL);
            } else if (cursor.type != VAL_NIL) {
                vm_port_write_cstr(port, " . ");
                vw_push(&st, VW_TEXT, cursor, 0, ")");
                vw_push(&st, VW_VALUE, cursor, 0, NULL);
            } else {
                vm_port_write_cstr(port, ")");
            }
            break;
        }
        case VW_VECTOR_REST: {
            HeapObject* object = vm->heap.objects[w.value.as.ptr];
            VmVector* vector = object ? (VmVector*)object->opaque.ptr : NULL;
            if (vector && w.index < vector->len) {
                if (w.index) vm_port_write_cstr(port, " ");
                vw_push(&st, VW_VECTOR_REST, w.value, w.index + 1, NULL);
                vw_push(&st, VW_VALUE, vector->items[w.index], 0, NULL);
            } else {
                vm_port_write_cstr(port, ")");
            }
            break;
        }
        }
    }
    if (st.failed) vm_port_write_cstr(port, " ...");
    vw_free(&st);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Standard port parameters (R7RS 6.13.1)
 *
 * current-input-port, current-output-port and current-error-port are
 * parameter objects: `parameterize` rebinds them, and every read or write
 * that names no port uses the port the parameter currently holds. They are
 * made once per VM, with the process's standard ports as defaults, and the
 * prelude binds the three names to them (native 2242).
 * ═══════════════════════════════════════════════════════════════════════════ */
static VmPort* vm_std_port_default(int which) {
    return which == 0 ? vm_port_current_input()
         : which == 2 ? vm_port_current_error()
         : vm_port_current_output();
}

static Value vm_std_port_parameter(VM* vm, int which) {
    if (which < 0 || which > 2) return NIL_VAL;
    if (is_heap_type(vm, vm->std_port_params[which], HEAP_PARAMETER))
        return vm->std_port_params[which];
    int32_t port_slot = heap_alloc(&vm->heap);
    if (port_slot < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[port_slot]->type = HEAP_PORT;
    heap_note_object_type(&vm->heap, port_slot, HEAP_PORT);
    vm->heap.objects[port_slot]->opaque.ptr = vm_std_port_default(which);
    Value port = (Value){.type = VAL_PORT, .as.ptr = port_slot};
    Value no_converter = NIL_VAL;
    VmParameter* parameter = vm_param_make(&vm->heap.regions, &port, &no_converter);
    if (!parameter) { vm->error = 1; return NIL_VAL; }
    int32_t param_slot = heap_alloc(&vm->heap);
    if (param_slot < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[param_slot]->type = HEAP_PARAMETER;
    vm->heap.objects[param_slot]->opaque.ptr = parameter;
    vm->std_port_params[which] = (Value){.type = VAL_PARAMETER_OBJ, .as.ptr = param_slot};
    return vm->std_port_params[which];
}

/** @brief The port a read or write that names none uses: the current value
 *         of the standard port parameter, or the process port before the
 *         parameter exists. */
static VmPort* vm_current_port(VM* vm, int which) {
    if (vm && which >= 0 && which <= 2 &&
        is_heap_type(vm, vm->std_port_params[which], HEAP_PARAMETER)) {
        VmParameter* parameter =
            (VmParameter*)vm->heap.objects[vm->std_port_params[which].as.ptr]->opaque.ptr;
        Value current = NIL_VAL;
        if (parameter) vm_param_ref(parameter, &current);
        VmPort* port = vm_value_as_port(vm, current);
        if (port) return port;
    }
    return vm_std_port_default(which);
}

static VmPort* vm_current_output(VM* vm) { return vm_current_port(vm, 1); }
static VmPort* vm_current_input(VM* vm) { return vm_current_port(vm, 0); }

/** @brief `display` / `write` to the current output port. `write` always
 *         goes through the port writer (it owns R7RS write syntax, e.g. barred
 *         symbols); `display` to the process's standard output keeps the
 *         stdout printer, byte for byte, and any other port gets the port
 *         writer. */
static void vm_emit_current(VM* vm, Value v, int write_syntax) {
    VmPort* port = vm_current_output(vm);
    if (write_syntax || port != vm_port_current_output()) {
        vm_write_value_port(vm, v, port, write_syntax);
    } else {
        print_value_mode(vm, v, 0);
    }
    fflush(stdout);
}

static void vm_newline_current(VM* vm) {
    VmPort* port = vm_current_output(vm);
    if (port == vm_port_current_output()) {
        printf("\n");
        fflush(stdout);
    } else {
        vm_port_write_cstr(port, "\n");
    }
}


static void vm_dispatch_native(VM* vm, int fid);

/* Number text -> VM value, for every VM reader of number text: the
 * string->number natives and `read` (the source parser, vm_parser.c, builds
 * the same shapes as literal nodes). The grammar is the shared R7RS
 * recognizer (inc/eshkol/core/number_syntax.h); the value is built by the
 * VM's own constructors -- a reduced exact rational by native 330, a complex
 * number by make-rectangular (native 300) -- so a read or converted number is
 * the value the same literal evaluates to. On ESHKOL_NUMSYN_OK the number is
 * pushed; any other status pushes nothing. */
static eshkol_numsyn_status_t vm_push_number_from_text(VM* vm, const char* text, size_t len,
                                                       int radix) {
    eshkol_numsyn_t syn;
    eshkol_numsyn_status_t st = eshkol_number_syntax_parse(text, len, radix, &syn);
    if (st != ESHKOL_NUMSYN_OK) return st;
    for (int p = 0; p < (syn.form == ESHKOL_NUMSYN_REAL ? 1 : 2); ++p) {
        const eshkol_numsyn_part_t* part = &syn.part[p];
        if (part->kind == ESHKOL_NUMSYN_INTEGER || part->kind == ESHKOL_NUMSYN_RATIONAL) {
            const char* slash = strchr(part->text, '/');
            for (int half = 0; half < (slash ? 2 : 1); ++half) {
                char digits[512];
                const char* at = half ? slash + 1 : part->text;
                size_t n = half ? strlen(at) : (slash ? (size_t)(slash - part->text) : strlen(at));
                char* heap_digits = n < sizeof(digits) ? digits : (char*)malloc(n + 1);
                if (!heap_digits) { eshkol_number_syntax_free(&syn); return ESHKOL_NUMSYN_NO_MEMORY; }
                memcpy(heap_digits, at, n);
                heap_digits[n] = 0;
                errno = 0;
                char* end = NULL;
                long long v = strtoll(heap_digits, &end, 10);
                if (errno != ERANGE && end && *end == 0) {
                    vm_push(vm, INT_VAL((int64_t)v));
                } else {
                    VmBignum* bn = bignum_from_string(&vm->heap.regions, heap_digits);
                    int32_t ptr = bn ? heap_alloc(&vm->heap) : -1;
                    if (ptr < 0) {
                        if (heap_digits != digits) free(heap_digits);
                        eshkol_number_syntax_free(&syn);
                        return ESHKOL_NUMSYN_NO_MEMORY;
                    }
                    vm->heap.objects[ptr]->type = HEAP_BIGNUM;
                    vm->heap.objects[ptr]->opaque.ptr = bn;
                    vm_push(vm, (Value){.type = VAL_BIGNUM, .as.ptr = ptr});
                }
                if (heap_digits != digits) free(heap_digits);
            }
            if (slash) vm_dispatch_native(vm, 330);   /* exact-rational */
        } else {
            double v;
            if (part->kind == ESHKOL_NUMSYN_INFNAN) {
                v = part->text[1] == 'i' ? HUGE_VAL : (double)NAN;
                if (part->text[0] == '-') v = -v;
            } else {
                v = strtod(part->text, NULL);
            }
            vm_push(vm, FLOAT_VAL(v));
        }
    }
    if (syn.form != ESHKOL_NUMSYN_REAL) {
        if (syn.form == ESHKOL_NUMSYN_POLAR) {
            Value angle = vm_pop(vm), mag = vm_pop(vm);
            double m = as_number(mag), a = as_number(angle);
            vm_push(vm, FLOAT_VAL(m * cos(a)));
            vm_push(vm, FLOAT_VAL(m * sin(a)));
        }
        vm_dispatch_native(vm, 300);                  /* make-rectangular */
    }
    eshkol_number_syntax_free(&syn);
    return ESHKOL_NUMSYN_OK;
}

/* (string->number s [radix]) on the VM: the number, or #f for text that is
 * not a number or number syntax without a value. Surrounding blanks are
 * ignored, as natively (bignum.cpp). */
static void vm_string_to_number_value(VM* vm, Value s_val, int radix) {
    VmString* s = (s_val.type == VAL_STRING)
        ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
    if (!s || !s->data || (radix != 2 && radix != 8 && radix != 10 && radix != 16)) {
        vm_push(vm, BOOL_VAL(0));
        return;
    }
    const char* text = s->data;
    size_t len = (size_t)s->byte_len;
    while (len > 0 && (*text == ' ' || *text == '\t')) { text++; len--; }
    while (len > 0 && (text[len - 1] == ' ' || text[len - 1] == '\t')) len--;
    if (vm_push_number_from_text(vm, text, len, radix) != ESHKOL_NUMSYN_OK)
        vm_push(vm, BOOL_VAL(0));
}
/* ── Runtime datum reader -------------------------------------------------
 *
 * `read` over a VmPort, shared by source execution, cached ESKB execution and
 * the WebAssembly build. It has the native reader's semantics
 * (lib/core/runtime_reader_hosted.cpp):
 *
 *   - No depth limit: nesting lives on an explicit heap stack of frames, one
 *     per open list, vector or quotation, never on the C stack.
 *   - No token length limit of its own: each token grows in one reusable
 *     buffer, bounded by the documented input-size cap
 *     (eshkol_reader_max_source_bytes(): ESHKOL_MAX_SOURCE_BYTES,
 *     `--max-source-bytes=N`, 0 for none). A VM string holds at most
 *     INT32_MAX bytes, so with the cap removed a token stops there.
 *   - Every malformed input raises a condition `guard` catches. The reader
 *     records the failure, releases its frames, and raises once it has
 *     unwound. A token over the cap is refused at its first byte past the
 *     cap, without waiting for the rest of it. The port remembers where the
 *     refused datum stood; the next `read` on it first consumes the rest of
 *     that top-level datum, then reads the one after it.
 */
enum { VM_READER_LEX_NONE = 0, VM_READER_LEX_TOKEN, VM_READER_LEX_STRING, VM_READER_LEX_BAR };

typedef struct {
    VM* vm;
    VmPort* port;
    size_t limit;      /* bytes a token may hold */
    size_t len;        /* bytes in the current token */
    int failed;
    int fail_lex;
    size_t fail_depth;
} VmReader;

/* One reusable token buffer per thread; tokens never nest. */
static ESHKOL_RUNTIME_THREAD_LOCAL char* vm_reader_buf;
static ESHKOL_RUNTIME_THREAD_LOCAL size_t vm_reader_buf_cap;
/* The message of the condition being raised, whole. */
static ESHKOL_RUNTIME_THREAD_LOCAL char* vm_reader_message;

static void vm_reader_fail(VmReader* r, int lex, const char* fmt, ...) {
    va_list args;
    va_list sizing;
    int n;
    if (r->failed) return;
    r->failed = 1;
    r->fail_lex = lex;
    va_start(args, fmt);
    va_copy(sizing, args);
    n = vsnprintf(NULL, 0, fmt, sizing);
    va_end(sizing);
    vm_process_free(vm_reader_message);
    vm_reader_message = (char*)vm_process_realloc(NULL, n > 0 ? (size_t)n + 1 : 1);
    if (vm_reader_message) {
        if (n > 0) vsnprintf(vm_reader_message, (size_t)n + 1, fmt, args);
        else vm_reader_message[0] = '\0';
    }
    va_end(args);
}

static const char* vm_reader_text(void) { return vm_reader_buf ? vm_reader_buf : ""; }

static void vm_reader_token_begin(VmReader* r) {
    r->len = 0;
    if (vm_reader_buf) vm_reader_buf[0] = '\0';
}

/* Appends one byte to the current token; at the first byte past the limit,
 * or when memory runs out, records the failure and returns 0. */
static int vm_reader_push(VmReader* r, int byte, int lex) {
    if (r->len >= r->limit) {
        size_t cap = eshkol_reader_max_source_bytes();
        if (cap != 0 && cap == r->limit)
            vm_reader_fail(r, lex,
                           "read: token is longer than the %zu-byte input cap (raise it with "
                           "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; 0 removes the cap)",
                           cap);
        else
            vm_reader_fail(r, lex, "read: token is longer than a VM string holds (%zu bytes)",
                           r->limit);
        return 0;
    }
    if (r->len + 1 >= vm_reader_buf_cap) {
        size_t next_cap = vm_reader_buf_cap ? vm_reader_buf_cap * 2 : 256;
        char* grown = (char*)vm_process_realloc(vm_reader_buf, next_cap);
        if (!grown) {
            vm_reader_fail(r, lex, "read: out of memory holding a %zu-byte token", r->len + 1);
            return 0;
        }
        vm_reader_buf = grown;
        vm_reader_buf_cap = next_cap;
    }
    vm_reader_buf[r->len++] = (char)byte;
    vm_reader_buf[r->len] = '\0';
    return 1;
}

static void vm_reader_release_buffer(void) {
    if (vm_reader_buf_cap > 1024 * 1024) {
        vm_process_free(vm_reader_buf);
        vm_reader_buf = NULL;
        vm_reader_buf_cap = 0;
    }
}

static int vm_reader_delimiter(int ch) {
    return ch < 0 || isspace((unsigned char)ch) || ch == '(' || ch == ')' ||
           ch == '"' || ch == ';' || ch == '\'' || ch == '`' || ch == ',';
}

static int vm_reader_skip_space(VmPort* port) {
    for (;;) {
        int ch = vm_port_peek_byte(port);
        if (ch < 0) return -1;
        if (isspace((unsigned char)ch)) {
            (void)vm_port_read_byte(port);
            continue;
        }
        if (ch == ';') {
            do { ch = vm_port_read_byte(port); } while (ch >= 0 && ch != '\n');
            continue;
        }
        return ch;
    }
}

static void vm_reader_skip_quoted(VmPort* port, int close) {
    for (;;) {
        int c = vm_port_read_byte(port);
        if (c < 0 || c == close) return;
        if (c == '\\' && vm_port_read_byte(port) < 0) return;
    }
}

static void vm_reader_skip_token(VmPort* port) {
    while (!vm_reader_delimiter(vm_port_peek_byte(port))) (void)vm_port_read_byte(port);
}

/* Consumes what is left of a datum `read` refused on @p port: the rest of
 * the token it stopped in, then everything up to the `)` closing its
 * outermost list. */
static void vm_reader_skip_rest(VmPort* port) {
    size_t depth = port->reader_skip_depth;
    int lex = port->reader_skip_lex;
    port->reader_skip_lex = VM_READER_LEX_NONE;
    port->reader_skip_depth = 0;
    if (lex == VM_READER_LEX_TOKEN) vm_reader_skip_token(port);
    else if (lex == VM_READER_LEX_STRING) vm_reader_skip_quoted(port, '"');
    else if (lex == VM_READER_LEX_BAR) vm_reader_skip_quoted(port, '|');
    while (depth > 0) {
        int c = vm_reader_skip_space(port);
        if (c < 0) return;
        (void)vm_port_read_byte(port);
        if (c == '(') depth++;
        else if (c == ')') depth--;
        else if (c == '"') vm_reader_skip_quoted(port, '"');
        else if (c == '|') vm_reader_skip_quoted(port, '|');
        else if (c == '#') {
            int n = vm_port_peek_byte(port);
            if (n == '(') { (void)vm_port_read_byte(port); depth++; }
            else if (n == '\\') {
                (void)vm_port_read_byte(port);
                if (vm_port_read_byte(port) >= 0) vm_reader_skip_token(port);
            } else {
                vm_reader_skip_token(port);
            }
        } else if (c != '\'' && c != '`' && c != ',') {
            vm_reader_skip_token(port);
        }
    }
}

static Value vm_reader_string_value(VM* vm, const char* bytes, size_t len,
                                    int symbol) {
    if (!vm || !bytes || len > INT32_MAX) return NIL_VAL;
    VmString* string = vm_string_new(&vm->heap.regions, bytes, (int)len);
    int32_t ptr = string ? heap_alloc(&vm->heap) : -1;
    if (!string || ptr < 0) return NIL_VAL;
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = string;
    return (Value){.type = symbol ? VAL_SYMBOL : VAL_STRING, .as.ptr = ptr};
}

static Value vm_reader_text_value(VmReader* r, int symbol) {
    Value v = vm_reader_string_value(r->vm, vm_reader_text(), r->len, symbol);
    if (v.type == VAL_NIL)
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: out of memory holding a %zu-byte %s",
                       r->len, symbol ? "identifier" : "string");
    return v;
}

static Value vm_reader_cons(VmReader* r, Value car, Value cdr) {
    VM* vm = r->vm;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: out of memory building a list");
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_CONS;
    vm->heap.objects[ptr]->cons.car = car;
    vm->heap.objects[ptr]->cons.cdr = cdr;
    return (Value){.type = VAL_PAIR, .as.ptr = ptr};
}

/* Decodes one string escape, called with the backslash consumed: 0, or an
 * ESHKOL_STRING_ESCAPE_* failure status. */
static int vm_reader_decode_escape(VmPort* port, unsigned char out[4], size_t* out_len) {
    unsigned char raw[16];
    size_t n = 0;
    int next;
    size_t consumed = 0;
    int status;
    raw[n++] = '\\';
    next = vm_port_read_byte(port);
    if (next < 0) return ESHKOL_STRING_ESCAPE_INCOMPLETE;
    raw[n++] = (unsigned char)next;

    if (next == 'x' || next == 'X') {
        while (n < sizeof(raw) - 1) {
            next = vm_port_peek_byte(port);
            if (next < 0 || eshkol_string_escape_hex_digit((unsigned char)next) < 0) break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
        if (vm_port_peek_byte(port) == ';') raw[n++] = (unsigned char)vm_port_read_byte(port);
    } else if (next == 'u') {
        while (n < 6) {
            next = vm_port_read_byte(port);
            if (next < 0) break;
            raw[n++] = (unsigned char)next;
        }
    } else if (next >= '0' && next <= '7') {
        while (n < 4) {
            next = vm_port_peek_byte(port);
            if (next < '0' || next > '7') break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
    } else if (next == ' ' || next == '\t') {
        while (n < sizeof(raw) - 1) {
            next = vm_port_peek_byte(port);
            if (next != ' ' && next != '\t') break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
        if (next == '\n' || next == '\r') {
            raw[n++] = (unsigned char)vm_port_read_byte(port);
            if (raw[n - 1] == '\r' && vm_port_peek_byte(port) == '\n')
                raw[n++] = (unsigned char)vm_port_read_byte(port);
            while (n < sizeof(raw) - 1) {
                next = vm_port_peek_byte(port);
                if (next != ' ' && next != '\t') break;
                raw[n++] = (unsigned char)vm_port_read_byte(port);
            }
        }
    } else if (next == '\n' || next == '\r') {
        if (next == '\r' && vm_port_peek_byte(port) == '\n')
            raw[n++] = (unsigned char)vm_port_read_byte(port);
    }

    status = eshkol_decode_string_escape(raw, n, out, out_len, &consumed);
    return status == ESHKOL_STRING_ESCAPE_OK ? 0 : status;
}

static Value vm_reader_string(VmReader* r) {
    vm_reader_token_begin(r);
    for (;;) {
        int ch = vm_port_read_byte(r->port);
        if (ch < 0) {
            vm_reader_fail(r, VM_READER_LEX_NONE,
                           "read: unterminated string: end of input before the closing \"");
            return NIL_VAL;
        }
        if (ch == '"') break;
        if (ch == '\\') {
            unsigned char decoded[4] = {0, 0, 0, 0};
            size_t decoded_len = 0;
            int status = vm_reader_decode_escape(r->port, decoded, &decoded_len);
            if (status != 0) {
                vm_reader_fail(r, VM_READER_LEX_STRING, "read: %s string escape",
                               status == ESHKOL_STRING_ESCAPE_INCOMPLETE ? "incomplete"
                                                                         : "malformed");
                return NIL_VAL;
            }
            for (size_t i = 0; i < decoded_len; i++)
                if (!vm_reader_push(r, decoded[i], VM_READER_LEX_STRING)) return NIL_VAL;
            continue;
        }
        if (!vm_reader_push(r, ch, VM_READER_LEX_STRING)) return NIL_VAL;
    }
    return vm_reader_text_value(r, 0);
}

/* R7RS 7.1.1 production 2 — |<symbol element>*| — called with the opening bar
 * already consumed. Always yields a SYMBOL, never a number: `|1|` is the
 * symbol named "1", which is the whole point of the notation. Escapes match
 * the native reader's exactly (shared alphabet in symbol_syntax.h), so a
 * datum written on either substrate reads back on either substrate. */
static Value vm_reader_vertical_line_symbol(VmReader* r) {
    vm_reader_token_begin(r);
    for (;;) {
        int ch = vm_port_read_byte(r->port);
        if (ch < 0) break;
        if (ch == '|') return vm_reader_text_value(r, 1);
        if (ch != '\\') {
            if (!vm_reader_push(r, ch, VM_READER_LEX_BAR)) return NIL_VAL;
            continue;
        }
        int esc = vm_port_read_byte(r->port);
        if (esc < 0) break;
        if (esc == 'x' || esc == 'X') {
            unsigned long cp = 0;
            int digits = 0;
            int term = -1;
            char utf8[4];
            int n_bytes;
            while (digits < 8) {
                term = vm_port_read_byte(r->port);
                int d = (term < 0) ? -1 : eshkol_symbol_hex_value((unsigned char)term);
                if (d < 0) break;
                cp = (cp << 4) | (unsigned long)d;
                digits++;
            }
            if (digits == 0 || term != ';') {
                vm_reader_fail(r, term == '|' || term < 0 ? VM_READER_LEX_NONE : VM_READER_LEX_BAR,
                               "read: malformed hex escape in |...| identifier: expected "
                               "\\x<hex digits>;");
                return NIL_VAL;
            }
            n_bytes = eshkol_symbol_utf8_encode(cp, utf8);
            if (n_bytes == 0) {
                vm_reader_fail(r, VM_READER_LEX_BAR,
                               "read: hex escape \\x%lx; in |...| identifier is outside the "
                               "Unicode range (max 10FFFF)", cp);
                return NIL_VAL;
            }
            for (int i = 0; i < n_bytes; ++i)
                if (!vm_reader_push(r, (unsigned char)utf8[i], VM_READER_LEX_BAR)) return NIL_VAL;
            continue;
        }
        int decoded = eshkol_symbol_escape_value((unsigned char)esc);
        if (decoded < 0) {
            vm_reader_fail(r, VM_READER_LEX_BAR,
                           "read: unknown escape \\%c in |...| identifier: R7RS 7.1.1 allows "
                           "\\a \\b \\t \\n \\r \\| \\\\ and \\x<hex>;", (char)esc);
            return NIL_VAL;
        }
        if (!vm_reader_push(r, decoded, VM_READER_LEX_BAR)) return NIL_VAL;
    }
    vm_reader_fail(r, VM_READER_LEX_NONE,
                   "read: unterminated |...| identifier: end of input before the closing |");
    return NIL_VAL;
}

static int vm_reader_read_to_delimiter(VmReader* r) {
    while (!vm_reader_delimiter(vm_port_peek_byte(r->port)))
        if (!vm_reader_push(r, vm_port_read_byte(r->port), VM_READER_LEX_TOKEN)) return 0;
    return 1;
}

/* A token is classified by its length and bytes: it may contain a NUL byte,
 * so `#t<NUL>x` is a four-byte identifier, not `#t`. */
static int vm_reader_token_is(const char* text, size_t len, const char* word) {
    const size_t n = strlen(word);
    return len == n && memcmp(text, word, n) == 0;
}

static int vm_reader_excerpt(size_t len) { return len > 96 ? 96 : (int)len; }
static const char* vm_reader_more(size_t len) { return len > 96 ? "..." : ""; }

/* The character named after `#\`, as the native reader reads it: the first
 * character belongs to the literal even when it is a delimiter (`#\(`,
 * `#\ `), then the name runs to the next delimiter. */
static Value vm_reader_character(VmReader* r) {
    static const struct { const char* name; int64_t cp; } names[] = {
        {"alarm", 7}, {"backspace", 8}, {"delete", 127}, {"escape", 27},
        {"newline", '\n'}, {"null", 0}, {"nul", 0}, {"return", '\r'},
        {"space", ' '}, {"tab", '\t'},
    };
    vm_reader_token_begin(r);
    int first = vm_port_read_byte(r->port);
    if (first < 0) {
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: end of input after #\\");
        return NIL_VAL;
    }
    if (!vm_reader_push(r, first, VM_READER_LEX_TOKEN) || !vm_reader_read_to_delimiter(r))
        return NIL_VAL;
    const char* name = vm_reader_text();
    size_t len = r->len;
    uint32_t scalar = 0;
    int invalid = 0;
    if (len == 1) return (Value){.type = VAL_CHAR, .as.i = (unsigned char)name[0]};
    size_t hex_bytes = eshkol_char_hex_literal(name, len, &scalar, &invalid);
    if (hex_bytes == len && !invalid) return (Value){.type = VAL_CHAR, .as.i = (int64_t)scalar};
    if (hex_bytes == len) {
        vm_reader_fail(r, VM_READER_LEX_NONE,
                       "read: character literal #\\%.*s%s names no Unicode scalar value",
                       vm_reader_excerpt(len), name, vm_reader_more(len));
        return NIL_VAL;
    }
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        if (vm_reader_token_is(name, len, names[i].name))
            return (Value){.type = VAL_CHAR, .as.i = names[i].cp};
    if (eshkol_utf8_read_scalar(name, len, &scalar) == len)
        return (Value){.type = VAL_CHAR, .as.i = (int64_t)scalar};  /* #\λ */
    vm_reader_fail(r, VM_READER_LEX_NONE, "read: unknown character name #\\%.*s%s",
                   vm_reader_excerpt(len), name, vm_reader_more(len));
    return NIL_VAL;
}

/* A number, boolean or identifier whose first byte is @p first. */
static Value vm_reader_token(VmReader* r, int first) {
    if (first == '#' && vm_port_peek_byte(r->port) == '\\') {
        (void)vm_port_read_byte(r->port);
        return vm_reader_character(r);
    }
    vm_reader_token_begin(r);
    if (!vm_reader_push(r, first, VM_READER_LEX_TOKEN) || !vm_reader_read_to_delimiter(r))
        return NIL_VAL;
    const char* token = vm_reader_text();
    size_t len = r->len;
    if (vm_reader_token_is(token, len, "#t") || vm_reader_token_is(token, len, "#true"))
        return BOOL_VAL(1);
    if (vm_reader_token_is(token, len, "#f") || vm_reader_token_is(token, len, "#false"))
        return BOOL_VAL(0);

    /* A number exactly when the shared R7RS recognizer says so; number
     * syntax with no value (1/0, #e+inf.0) is a read error, not a symbol. */
    eshkol_numsyn_status_t st = vm_push_number_from_text(r->vm, token, len, 10);
    if (st == ESHKOL_NUMSYN_OK) return vm_pop(r->vm);
    if (st != ESHKOL_NUMSYN_NOT_A_NUMBER) {
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: %.*s%s: %s", vm_reader_excerpt(len),
                       token, vm_reader_more(len), eshkol_number_syntax_status_message(st));
        return NIL_VAL;
    }
    return vm_reader_text_value(r, 1);
}

enum { VM_READER_FRAME_LIST, VM_READER_FRAME_VECTOR, VM_READER_FRAME_QUOTE };

/* One open list, vector or quotation; its elements in a heap array the
 * frame owns. */
typedef struct {
    int kind;
    const char* quote;   /* quote, quasiquote, unquote, unquote-splicing */
    Value* items;
    size_t count, cap;
    int expect_tail, has_tail;
    Value tail;
} VmReaderFrame;

typedef struct {
    VmReaderFrame* frames;
    size_t count, cap;
} VmReaderStack;

static VmReaderFrame* vm_reader_open(VmReader* r, VmReaderStack* s, int kind, const char* quote) {
    if (s->count == s->cap) {
        size_t next_cap = s->cap ? s->cap * 2 : 16;
        VmReaderFrame* grown = (VmReaderFrame*)realloc(s->frames, next_cap * sizeof(*grown));
        if (!grown) {
            vm_reader_fail(r, VM_READER_LEX_NONE, "read: out of memory nesting %zu levels deep",
                           s->count + 1);
            return NULL;
        }
        s->frames = grown;
        s->cap = next_cap;
    }
    VmReaderFrame* f = &s->frames[s->count++];
    memset(f, 0, sizeof(*f));
    f->kind = kind;
    f->quote = quote;
    f->tail = NIL_VAL;
    return f;
}

static void vm_reader_close(VmReaderStack* s) {
    free(s->frames[--s->count].items);
}

static int vm_reader_append(VmReader* r, VmReaderFrame* f, Value v) {
    if (f->count == f->cap) {
        size_t next_cap = f->cap ? f->cap * 2 : 8;
        Value* grown = (Value*)realloc(f->items, next_cap * sizeof(Value));
        if (!grown) {
            vm_reader_fail(r, VM_READER_LEX_NONE, "read: out of memory holding %zu elements",
                           f->count + 1);
            return 0;
        }
        f->items = grown;
        f->cap = next_cap;
    }
    f->items[f->count++] = v;
    return 1;
}

static Value vm_reader_build_list(VmReader* r, VmReaderFrame* f) {
    Value result = f->has_tail ? f->tail : NIL_VAL;
    for (size_t i = f->count; i > 0 && !r->failed; i--)
        result = vm_reader_cons(r, f->items[i - 1], result);
    return result;
}

static Value vm_reader_build_vector(VmReader* r, VmReaderFrame* f) {
    VM* vm = r->vm;
    if (f->count > (size_t)INT_MAX) {
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: a vector of %zu elements is more than a VM "
                                              "vector holds", f->count);
        return NIL_VAL;
    }
    int32_t ptr = heap_alloc(&vm->heap);
    VmVector* vector = ptr >= 0 ? (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector)) : NULL;
    Value* items = (vector && f->count)
        ? (Value*)vm_alloc(&vm->heap.regions, f->count * sizeof(Value)) : NULL;
    if (ptr < 0 || !vector || (f->count && !items)) {
        vm_reader_fail(r, VM_READER_LEX_NONE, "read: out of memory building a vector");
        return NIL_VAL;
    }
    vector->len = (int)f->count;
    vector->cap = (int)f->count;
    vector->items = items;
    for (size_t i = 0; i < f->count; ++i) items[i] = f->items[i];
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vector;
    return (Value){.type = VAL_VECTOR, .as.ptr = ptr};
}

static size_t vm_reader_open_brackets(const VmReaderStack* s) {
    size_t n = 0;
    for (size_t i = 0; i < s->count; ++i)
        if (s->frames[i].kind != VM_READER_FRAME_QUOTE) n++;
    return n;
}

static const char* vm_reader_noun(const VmReaderFrame* f) {
    return f->kind == VM_READER_FRAME_LIST ? "list"
         : f->kind == VM_READER_FRAME_VECTOR ? "vector" : "quotation";
}

/* Reads one datum; iterative, nesting on @p s. */
static Value vm_reader_datum(VmReader* r, VmReaderStack* s, int* eof) {
    VmPort* port = r->port;
    Value value = NIL_VAL;
    int ch = vm_reader_skip_space(port);
    *eof = 0;
    if (ch < 0) { *eof = 1; return (Value){.type = VAL_EOF}; }
    (void)vm_port_read_byte(port);
    for (;;) {
        int have = 0;
        /* ---- start a datum at `ch` (already consumed) */
        if (ch < 0) {
            vm_reader_fail(r, VM_READER_LEX_NONE, "read: end of input inside a %s",
                           vm_reader_noun(&s->frames[s->count - 1]));
            break;
        }
        if (ch == '\'' || ch == '`' || ch == ',') {
            const char* q = ch == '\'' ? "quote" : ch == '`' ? "quasiquote" : "unquote";
            if (ch == ',' && vm_port_peek_byte(port) == '@') {
                (void)vm_port_read_byte(port);
                q = "unquote-splicing";
            }
            if (!vm_reader_open(r, s, VM_READER_FRAME_QUOTE, q)) break;
            ch = vm_reader_skip_space(port);
            if (ch >= 0) (void)vm_port_read_byte(port);
            continue;
        } else if (ch == '(') {
            if (!vm_reader_open(r, s, VM_READER_FRAME_LIST, NULL)) break;
        } else if (ch == ')') {
            size_t open = vm_reader_open_brackets(s);
            vm_reader_fail(r, VM_READER_LEX_NONE, "read: unexpected )");
            r->fail_depth = open ? open - 1 : 0;
            return NIL_VAL;
        } else if (ch == '#' && vm_port_peek_byte(port) == '(') {
            (void)vm_port_read_byte(port);
            if (!vm_reader_open(r, s, VM_READER_FRAME_VECTOR, NULL)) break;
        } else if (ch == '"') {
            value = vm_reader_string(r); have = 1;
        } else if (ch == '|') {
            value = vm_reader_vertical_line_symbol(r); have = 1;
        } else {
            value = vm_reader_token(r, ch); have = 1;
        }
        if (r->failed) break;

        /* ---- hand finished values to their frames; read list elements */
        for (;;) {
            if (have) {
                if (s->count == 0) return value;
                VmReaderFrame* top = &s->frames[s->count - 1];
                if (top->kind == VM_READER_FRAME_QUOTE) {
                    Value symbol = vm_reader_string_value(r->vm, top->quote, strlen(top->quote), 1);
                    Value tail = vm_reader_cons(r, value, NIL_VAL);
                    if (!r->failed) value = vm_reader_cons(r, symbol, tail);
                    vm_reader_close(s);
                    if (r->failed) break;
                    continue;
                }
                if (top->expect_tail) {
                    top->tail = value;
                    top->has_tail = 1;
                    top->expect_tail = 0;
                    int c = vm_reader_skip_space(port);
                    if (c != ')') {
                        vm_reader_fail(r, VM_READER_LEX_NONE,
                                       c < 0 ? "read: end of input inside a list"
                                             : "read: expected ) after the datum following a dot");
                        break;
                    }
                    (void)vm_port_read_byte(port);
                    value = vm_reader_build_list(r, top);
                    vm_reader_close(s);
                    if (r->failed) break;
                    continue;
                }
                if (!vm_reader_append(r, top, value)) break;
                have = 0;
            }
            VmReaderFrame* top = &s->frames[s->count - 1];
            int c = vm_reader_skip_space(port);
            if (c < 0) {
                vm_reader_fail(r, VM_READER_LEX_NONE, "read: end of input inside a %s",
                               vm_reader_noun(top));
                break;
            }
            (void)vm_port_read_byte(port);
            if (c == ')') {
                value = top->kind == VM_READER_FRAME_LIST ? vm_reader_build_list(r, top)
                                                          : vm_reader_build_vector(r, top);
                vm_reader_close(s);
                if (r->failed) break;
                have = 1;
                continue;
            }
            if (c == '.' && top->kind == VM_READER_FRAME_LIST &&
                vm_reader_delimiter(vm_port_peek_byte(port))) {
                if (top->count == 0) {
                    vm_reader_fail(r, VM_READER_LEX_NONE,
                                   "read: a dot in a list must follow at least one datum");
                    break;
                }
                top->expect_tail = 1;
                c = vm_reader_skip_space(port);
                if (c >= 0) (void)vm_port_read_byte(port);
                if (c == ')') {
                    size_t open = vm_reader_open_brackets(s);
                    vm_reader_fail(r, VM_READER_LEX_NONE, "read: expected a datum after the dot");
                    r->fail_depth = open ? open - 1 : 0;
                    return NIL_VAL;
                }
            }
            ch = c;
            break;
        }
        if (r->failed) break;
    }
    r->fail_depth = vm_reader_open_brackets(s);
    return NIL_VAL;
}

static Value vm_reader_from_port(VM* vm, VmPort* port) {
    if (!port) {
        vm_raise_error_msg(vm, "read: no input port");
        return NIL_VAL;
    }
    VmReader r;
    VmReaderStack stack = {NULL, 0, 0};
    size_t cap = eshkol_reader_max_source_bytes();
    int eof = 0;
    memset(&r, 0, sizeof(r));
    r.vm = vm;
    r.port = port;
    r.limit = (cap == 0 || cap > (size_t)INT32_MAX) ? (size_t)INT32_MAX : cap;

    if (port->reader_skip_lex != VM_READER_LEX_NONE || port->reader_skip_depth != 0)
        vm_reader_skip_rest(port);

    Value result = vm_reader_datum(&r, &stack, &eof);
    while (stack.count) vm_reader_close(&stack);
    free(stack.frames);
    vm_reader_release_buffer();
    if (!r.failed) return result;
    /* Released everything; remember the rest of the refused datum for the
     * next read, then raise an ordinary condition. */
    port->reader_skip_lex = r.fail_lex;
    port->reader_skip_depth = r.fail_depth;
    vm_raise_error_msg(vm, vm_reader_message ? vm_reader_message : "read: malformed input");
    vm_process_free(vm_reader_message);
    vm_reader_message = NULL;
    return NIL_VAL;
}

static int vm_is_promise_value(VM* vm, Value value, VmVector** out) {
    if (value.type != VAL_VECTOR || !is_valid_heap_ptr(vm, value.as.ptr)) return 0;
    HeapObject* object = vm->heap.objects[value.as.ptr];
    if (!object || object->type != HEAP_PROMISE || !object->opaque.ptr) return 0;
    VmVector* promise = (VmVector*)object->opaque.ptr;
    if (promise->len != 3) return 0;
    if (out) *out = promise;
    return 1;
}

static int vm_promise_state(const VmVector* promise) {
    if (!promise || promise->len != 3) return -1;
    if (promise->items[0].type == VAL_INT)
        return (int)promise->items[0].as.i;
    if (promise->items[0].type == VAL_BOOL)
        return promise->items[0].as.b ? 1 : 0;
    return -1;
}

static int vm_promise_mark_equal(Value a, Value b) {
    if (a.type != b.type) return 0;
    switch (a.type) {
    case VAL_NIL:
        return 1;
    case VAL_VECTOR:
        return a.as.ptr == b.as.ptr;
    default:
        return 0;
    }
}

static int vm_promise_mark_reachable(VM* vm, Value mark) {
    Value cursor = vm->promise_eval_head;
    while (!vm_promise_mark_equal(cursor, mark)) {
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, cursor, &promise)) return 0;
        int state = vm_promise_state(promise);
        if (state != 3 && state != 4) return 0;
        cursor = promise->items[2];
    }
    return 1;
}

static int vm_promise_eval_begin(VM* vm, Value value, int original_state) {
    VmVector* promise = NULL;
    if ((original_state != 0 && original_state != 2) ||
        !vm_is_promise_value(vm, value, &promise)) {
        vm->error = 1;
        return 0;
    }
    promise->items[2] = vm->promise_eval_head;
    promise->items[0] = INT_VAL(original_state == 0 ? 3 : 4);
    vm->promise_eval_head = value;
    return 1;
}

static int vm_promise_eval_commit_one(VM* vm, Value value, Value result) {
    VmVector* promise = NULL;
    if (!vm_promise_mark_equal(vm->promise_eval_head, value) ||
        !vm_is_promise_value(vm, value, &promise)) {
        vm->error = 1;
        return 0;
    }
    const int state = vm_promise_state(promise);
    if (state != 3 && state != 4) {
        vm->error = 1;
        return 0;
    }
    Value previous = promise->items[2];
    promise->items[1] = NIL_VAL;
    promise->items[2] = result;
    promise->items[0] = INT_VAL(1);
    vm->promise_eval_head = previous;
    return 1;
}

static int vm_promise_eval_commit_to(VM* vm, Value mark, Value result) {
    if (!vm_promise_mark_reachable(vm, mark)) {
        vm->error = 1;
        return 0;
    }
    while (!vm_promise_mark_equal(vm->promise_eval_head, mark)) {
        Value promise_value = vm->promise_eval_head;
        if (!vm_promise_eval_commit_one(vm, promise_value, result)) return 0;
    }
    return 1;
}

static void vm_promise_eval_unwind_to(VM* vm, Value mark) {
    /* A continuation captured inside a force whose evaluation has since
     * completed cannot recreate that expired dynamic extent.  Match the
     * hosted runtime: only roll back when the saved mark is still active. */
    if (!vm_promise_mark_reachable(vm, mark)) return;
    while (!vm_promise_mark_equal(vm->promise_eval_head, mark)) {
        Value promise_value = vm->promise_eval_head;
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, promise_value, &promise)) return;
        const int state = vm_promise_state(promise);
        Value previous = promise->items[2];
        promise->items[0] = INT_VAL(state == 4 ? 2 : 0);
        promise->items[2] = NIL_VAL;
        vm->promise_eval_head = previous;
    }
}

static void vm_escape_native_control(VM* vm) {
    if (vm->native_call_depth > 0 && vm->native_escape_context) {
        VmNativeEscape* target = vm->native_escape_context;
        while (target->previous &&
               (vm->frame_count < target->frame_floor ||
                (target->frame_floor > 0 &&
                 vm->frames[target->frame_floor - 1].generation != target->frame_generation))) {
            target = target->previous;
        }
        vm->native_escape_context = target;
        longjmp(target->destination, 1);
    }
}

/* Raise `exn` as the current exception and transfer control to the innermost
 * installed handler (unwinding dynamic-wind after-thunks, parameter bindings
 * and pending promises on the way), exactly like the `raise` native (fid 130).
 * With no handler on the stack this reports an unhandled exception and flags
 * vm->error. Shared by `raise` and by native builtins (e.g. linear-solve) that
 * need to signal a catchable condition. */
static void vm_dispatch_exception(VM* vm, Value exn) {
    vm->current_exception = exn;
    /* Control leaves the extent of every handler running for a
     * raise-continuable: retire those frames; the target is the next one. */
    while (vm->n_handlers > 0 && vm->handler_stack[vm->n_handlers - 1].running)
        vm_pop_handler(vm);
    if (vm->n_handlers > 0) {
        VmExceptionHandler handler = vm->handler_stack[vm->n_handlers - 1];
        int target_winds = handler.n_winds;
        if (handler.saved_value_count > 0 && handler.saved_values) {
            memcpy(vm->stack + handler.saved_value_base, handler.saved_values,
                   (size_t)handler.saved_value_count * sizeof(Value));
        }
        vm_pop_handler(vm);
        while (vm->n_winds > target_winds) {
            vm->n_winds--;
            Value after = vm->wind_stack[vm->n_winds].after;
            vm_run_wind_after(vm, after);
        }
        vm_unwind_parameter_bindings(
            vm, handler.n_parameter_bindings);
        vm_promise_eval_unwind_to(
            vm, handler.promise_mark);
        /* #341: retire every region handle opened after this handler was
         * installed, mirroring the native raise path (which additionally frees
         * the regions and promotes the raised value out of them — there is
         * nothing to free or promote here, the VM close is bookkeeping-only).
         * Doing it keeps handle liveness after a caught exception observably
         * identical on both substrates. */
        eshkol_region_handle_seq_unwind_to(
            handler.region_handle_mark);
        /* Stage-1 evacuator: close every `with-region` the raise is jumping
         * out of, innermost first, BEFORE the operand stack is cut back. The
         * raised condition is promoted out of each region on the way because
         * vm->current_exception (set at the top of this function) is a mark
         * root — the same guarantee native gets by passing the in-flight value
         * to eshkol_region_unwind_to(). Doing it before the sp/fp restore also
         * means anything the abandoned frames still hold is treated as live,
         * which errs toward retention rather than toward a freed value. */
        vm_region_bracket_unwind_to(
            vm, handler.region_bracket_mark);
        /* Captures of slots in the abandoned frames keep their last values. */
        vm_close_frame_upvalues(vm, handler.sp);
        vm->sp = handler.sp;
        vm->fp = handler.fp;
        vm->frame_count = handler.frame_count;
        vm->pc = handler.pc;
        if (vm_open_handler_region(vm) < 0) {
            vm->error = 1;
            return;
        }
        vm->handler_call_pending = 1;
        vm_escape_native_control(vm);
    } else if (vm_coroutine_unhandled(vm, exn)) {
        return;
    } else if (vm->isolated_worker) {
        vm->error = 1;   /* settled by the caller; see VM.isolated_worker */
    } else {
        /* Report the condition on stderr ONLY, and report what it actually says.
         * print_value() writes to stdout and renders every error object as the
         * opaque "<error-object>", so an unhandled raise used to (a) throw away
         * the message the raiser built — "tensor-ref: index out of bounds",
         * "tensor-shape: nested vector is ragged - dimension 1 has length 1 but
         * 2 was expected" — and (b) append a fabricated value to the PROGRAM's
         * stdout on a run that failed, which is exactly what the parity gate's
         * out-of-subset stage treats as a mis-execution. */
        if (exn.type == VAL_ERROR_OBJ && is_valid_heap_ptr(vm, exn.as.ptr)) {
            VmError* err = (VmError*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
            if (err) {
                fprintf(stderr, "ERROR: unhandled exception: %s%s%s\n",
                        err->type[0] ? err->type : "error",
                        err->message[0] ? ": " : "",
                        err->message[0] ? err->message : "");
            } else {
                fprintf(stderr, "ERROR: unhandled exception: <error-object>\n");
            }
        } else {
            /* A raise of a plain datum, e.g. (raise 42). Render the scalar
             * cases directly to stderr rather than calling print_value(), which
             * would put them on the program's stdout. */
            char buf[64];
            switch ((int)exn.type) {
            case VAL_NIL:    fprintf(stderr, "ERROR: unhandled exception: ()\n"); break;
            case VAL_INT:    fprintf(stderr, "ERROR: unhandled exception: %lld\n",
                                     (long long)exn.as.i); break;
            case VAL_BOOL:   fprintf(stderr, "ERROR: unhandled exception: #%c\n",
                                     exn.as.b ? 't' : 'f'); break;
            case VAL_FLOAT:  eshkol_dtoa_shortest(buf, sizeof buf, exn.as.f);
                             fprintf(stderr, "ERROR: unhandled exception: %s\n", buf); break;
            case VAL_STRING:
            case VAL_SYMBOL: {
                const char* text = NULL;
                if (is_valid_heap_ptr(vm, exn.as.ptr)) {
                    VmString* s = (VmString*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
                    if (s && s->data) text = s->data;
                }
                fprintf(stderr, "ERROR: unhandled exception: %s\n", text ? text : "");
                break;
            }
            default:
                fprintf(stderr, "ERROR: unhandled exception: <value of type %d>\n",
                        (int)exn.type);
                break;
            }
        }
        vm->error = 1;
    }
}

/* R7RS 6.11: a handler installed by with-exception-handler is for a
 * non-continuable raise. If that handler returns, raise a secondary condition
 * after the original handler has been removed, leaving an enclosing handler
 * as the only possible catcher. */
static void vm_raise_secondary_exception(VM* vm) {
    char original[256];
    original[0] = '\0';
    Value exn = vm->current_exception;
    if (exn.type == VAL_ERROR_OBJ && is_valid_heap_ptr(vm, exn.as.ptr)) {
        VmError* err = (VmError*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
        if (err) snprintf(original, sizeof(original), "%s", err->message);
    } else if ((exn.type == VAL_STRING || exn.type == VAL_SYMBOL) &&
               is_valid_heap_ptr(vm, exn.as.ptr)) {
        VmString* str = (VmString*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
        if (str && str->data) snprintf(original, sizeof(original), "%s", str->data);
    } else if (exn.type == VAL_INT) {
        snprintf(original, sizeof(original), "%lld", (long long)exn.as.i);
    } else if (exn.type == VAL_BOOL) {
        snprintf(original, sizeof(original), "#%c", exn.as.b ? 't' : 'f');
    } else {
        snprintf(original, sizeof(original), "condition");
    }

    char message[320];
    snprintf(message, sizeof(message),
             "handler returned from non-continuable raise: %s", original);
    VmError* err = vm_error_make(&vm->heap.regions, "error", message, NULL, 0);
    Value secondary = NIL_VAL;
    if (err) {
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr >= 0) {
            vm->heap.objects[ptr]->type = HEAP_ERROR;
            vm->heap.objects[ptr]->opaque.ptr = err;
            secondary = (Value){.type = VAL_ERROR_OBJ, .as.ptr = ptr};
        }
    }
    vm_dispatch_exception(vm, secondary);
}

/*
 * Raise `msg` as a catchable error condition, exactly as `(error msg)` would.
 *
 * This is the VM half of the uniform out-of-range contract for indexed
 * accessors (R7RS 6.9: an out-of-range index is an error).  The AOT/JIT
 * codegen guards (lib/backend/llvm_codegen.cpp emitBoundsCheckRaise, plus the
 * pre-existing vector-ref / vector-set! / string-ref / tensor-ref guards in
 * lib/backend/collection_codegen.cpp) and the C runtime helpers in
 * lib/core/runtime_bytevector.cpp raise the same condition with the same
 * message text, so a `guard` around an out-of-range access behaves
 * byte-for-byte identically on every substrate.  Before this existed the VM
 * silently fabricated a value (-1 for bytevector-u8-ref, () for vector-ref,
 * 0 for string-ref/tensor-ref) and kept running.
 *
 * Pushes nothing: control transfers to the innermost handler, or the
 * unhandled-exception path flags vm->error.  Callers must `break` immediately.
 */
static void vm_raise_error_msg_with_irritants(VM* vm, const char* msg,
                                              Value irritants) {
    vm->error = 0;
    VmError* e = vm_error_make(&vm->heap.regions, "error", msg, NULL, 0);
    if (e) vm_error_set_value_irritants(e, &irritants);
    Value exn = NIL_VAL;
    if (e) {
        int32_t ep = heap_alloc(&vm->heap);
        if (ep >= 0) {
            vm->heap.objects[ep]->type = HEAP_ERROR;
            vm->heap.objects[ep]->opaque.ptr = e;
            exn = (Value){.type = VAL_ERROR_OBJ, .as.ptr = ep};
        }
    }
    vm_dispatch_exception(vm, exn);
}

static void vm_raise_error_msg(VM* vm, const char* msg) {
    vm_raise_error_msg_with_irritants(vm, msg, NIL_VAL);
}

static int vm_tensor_has_reverse(VM* vm, const VmTensor* t) {
    size_t extent = (size_t)(t->storage_extent ? t->storage_extent : t->total);
    int* slots = ad_tensor_nodes((AdTape*)vm->active_tape, t->storage_id, extent, 0);
    if (!slots) return 0;
    for (int64_t i = 0; i < t->total; ++i)
        if (slots[t->storage_offset + i] >= 0) return 1;
    return 0;
}

static int vm_record_matmul(VM* vm, const VmTensor* a, const VmTensor* b, VmTensor* out) {
    AdTape* tape = (AdTape*)vm->active_tape;
    if (!tape || !out->total || (!vm_tensor_has_reverse(vm, a) && !vm_tensor_has_reverse(vm, b)))
        return 1;
    if (out->total >= INT_MAX - tape->len || tape->product_count >= INT_MAX ||
        (uint64_t)a->total > SIZE_MAX - (uint64_t)b->total) return 0;
    size_t needed = (size_t)a->total + (size_t)b->total;
    AdMatrixProduct* products = (AdMatrixProduct*)ad_reserve_array(
        tape, tape->products, tape->product_count, &tape->product_capacity, 1, sizeof(*products));
    if (!products) return 0;
    tape->products = products;
    AdMatrixInput* inputs = (AdMatrixInput*)ad_reserve_array(
        tape, tape->matrix_inputs, tape->input_count, &tape->input_capacity, needed, sizeof(*inputs));
    if (!inputs) return 0;
    tape->matrix_inputs = inputs;
    size_t cursor = tape->input_count;
    const VmTensor* operands[] = {a, b};
    for (int side = 0; side < 2; ++side) {
        const VmTensor* t = operands[side];
        for (int64_t i = 0; i < t->total; ++i)
            inputs[cursor++] = (AdMatrixInput){vm_tensor_read_node(vm, t, i), t->data[i]};
    }
    int trigger = ad_tape_push(tape, AD_MATMUL_BACKWARD, 0.0, (int)tape->product_count, -1, 0.0);
    if (trigger < 0) return 0;
    /* The output is freshly allocated, so failure cannot publish partial
     * matrix nodes through an existing tensor alias. */
    for (int64_t i = 0; i < out->total; ++i) {
        int node = ad_tape_push(tape, AD_MATMUL_ELEMENT, out->data[i], trigger, -1, 0.0);
        if (node < 0 || !vm_tensor_write_node(vm, out, i, node)) {
            tape->len = trigger;
            return 0;
        }
    }
    products[tape->product_count++] = (AdMatrixProduct){
        a->n_dims == 1 ? 1 : a->shape[0], a->shape[a->n_dims - 1],
        b->n_dims == 1 ? 1 : b->shape[1], tape->input_count};
    tape->input_count = cursor;
    tape->matrix_tape_nodes += (size_t)out->total + 1;
    return 1;
}

static void vm_push_matmul(VM* vm, VmTensor* a, VmTensor* b) {
    const int mm_tangent = vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b);
    /* Try GPU first, fall through to CPU */
    VmTensor* out = vm_gpu_try_matmul(&vm->heap.regions, a, b);
    if (!out) out = vm_tensor_matmul(&vm->heap.regions, a, b);
    if (!out) { vm_raise_error_msg(vm, "tensor operation: invalid shape or allocation limit"); return; }
    out->dtype = vm_tensor_promote_dtype(a, b);
    if (mm_tangent) {
        VmRegionStack* rs = &vm->heap.regions;
        if (vm_tensor_has_series(a) || vm_tensor_has_series(b)) {
            /* ADR-0057: full nested/higher-order matmul over VmDual carriers. */
            if (a->n_dims == 2 && b->n_dims == 2 && vm_tensor_init_dual_carrier(vm, out)) {
                int64_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
                for (int64_t i = 0; i < M; i++) {
                    for (int64_t j = 0; j < N; j++) {
                        VmDual* acc = vm_dual_make(rs, 0.0, 0.0);
                        for (int64_t k = 0; k < K && acc; k++) {
                            VmDual da = vm_tensor_dual_elem(a, i * K + k);
                            VmDual db = vm_tensor_dual_elem(b, k * N + j);
                            VmDual* prod = vm_dual_mul(rs, &da, &db);
                            acc = prod ? vm_dual_add(rs, acc, prod) : NULL;
                        }
                        if (!acc) {
                            vm_raise_error_msg(vm, "matmul: could not propagate nested derivative");
                            return;
                        }
                        vm_tensor_store_dual(out, i * N + j, acc);
                    }
                }
            } else {
                vm_raise_error_msg(vm, "matmul: nested higher-order derivative requires 2D tensors on the VM");
                return;
            }
        } else {
            /* d(AB) = dA B + A dB */
            VmTensor* ta = vm_tensor_tangent_of(vm, a, "matmul");
            VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "matmul") : NULL;
            if (!ta || !tb) return;
            VmTensor* l = vm_tensor_matmul(rs, ta, b);
            VmTensor* r = vm_tensor_matmul(rs, a, tb);
            VmTensor* tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
            if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
                vm_raise_error_msg(vm, "matmul: could not propagate the derivative");
                return;
            }
        }
    }
    if (!vm_record_matmul(vm, a, b, out)) {
        if (!vm->error) vm_raise_error_msg(vm, "matmul: derivative tape allocation failed");
        return;
    }
    VM_PUSH_TENSOR(vm, out);
}

/** @brief The capability gate at a VM sink.
 *
 * Consults the one process-wide capability policy (lib/core/capability_policy.cpp,
 * the same store the native runtime reads) and, when the policy does not grant
 * @p capability, raises a catchable VM error naming the capability and the
 * operation. Returns 1 when the caller must not proceed, 0 when it may.
 *
 * With no policy installed this is a single allow query that always permits,
 * so a program that installs no policy reaches the sink exactly as before.
 *
 * @param capability Capability the sink requires, e.g. "subprocess".
 * @param operation  Operation named in the error, e.g. "process-spawn".
 * @return 1 if the operation was refused (an error has been raised); else 0.
 */
static int vm_capability_denied(VM* vm, const char* capability, const char* operation) {
    if (eshkol_capability_require(capability)) return 0;
    char message[192];
    snprintf(message, sizeof(message), "capability denied: %s (%s)",
             capability, operation ? operation : "");
    vm_raise_error_msg(vm, message);
    return 1;
}
typedef int64_t (*VmSqliteOpenFn)(const char*);
typedef void (*VmSqliteCloseFn)(int64_t);
typedef int64_t (*VmSqlitePrepareFn)(int64_t, const char*);
typedef int (*VmSqliteHandleFn)(int64_t);
typedef void (*VmSqliteVoidHandleFn)(int64_t);
typedef int (*VmSqliteBindTextFn)(int64_t, int, const char*);
typedef int (*VmSqliteBindIntFn)(int64_t, int, int64_t);
typedef int (*VmSqliteBindDoubleFn)(int64_t, int, double);
typedef int (*VmSqliteBindNullFn)(int64_t, int);
typedef int (*VmSqliteCopyColumnFn)(int64_t, int, char*, size_t);
typedef int64_t (*VmSqliteColumnI64Fn)(int64_t, int);
typedef int (*VmSqliteColumnIntFn)(int64_t, int);
typedef double (*VmSqliteColumnDoubleFn)(int64_t, int);
typedef int (*VmSqliteCopyErrorFn)(int64_t, char*, size_t);

static int vm_sqlite_pop_i64(VM* vm, const char* who, int64_t* result) {
    Value value = vm_pop(vm);
    if (value.type == VAL_INT) { *result = value.as.i; return 1; }
    if (value.type == VAL_BIGNUM && is_valid_heap_ptr(vm, value.as.ptr)) {
        VmBignum* b = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        int overflow = 0;
        int64_t integer = b ? bignum_to_int64(b, &overflow) : 0;
        if (b && !overflow) { *result = integer; return 1; }
    }
    char msg[160]; snprintf(msg, sizeof(msg), "%s: expected exact signed 64-bit integer", who);
    vm_raise_error_msg(vm, msg); return 0;
}

static int vm_sqlite_pop_i32(VM* vm, const char* who, int* result) {
    int64_t value;
    if (!vm_sqlite_pop_i64(vm, who, &value)) return 0;
    if (value < INT32_MIN || value > INT32_MAX) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: integer outside signed 32-bit range", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = (int)value; return 1;
}

static int vm_sqlite_pop_string(VM* vm, const char* who, VmString** result) {
    Value value = vm_pop(vm);
    VmString* string = vm_value_as_string(vm, value);
    if (!string || !string->data) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: expected a string", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = string; return 1;
}

/* agent.sqlite's established C ABI obtains text byte length from an Eshkol
 * object header immediately before the char pointer. Native tagged strings
 * have that header; VM VmString::data is a plain arena buffer. Copy only for
 * this synchronous SQLITE_TRANSIENT bind and synthesize the same header so
 * embedded NULs and multibyte UTF-8 retain their exact byte length without
 * changing the shared 21-function C ABI. */
#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
typedef struct {
    uint32_t payload_size;
    uint16_t layout_id;
    uint8_t  subtype;
    uint8_t  flags;
    uint64_t object_id;
    void*    home;
    uint64_t aux;
} VmSqliteStringHeader;
_Static_assert(sizeof(VmSqliteStringHeader) == 32, "native Eshkol ABI v2 string header changed");
#else
typedef struct {
    uint8_t subtype;
    uint8_t flags;
    uint16_t ref_count;
    uint32_t size;
} VmSqliteStringHeader;
_Static_assert(sizeof(VmSqliteStringHeader) == 8, "native Eshkol string header ABI changed");
#endif

static char* vm_sqlite_header_string_copy(const VmString* string) {
    if (!string || !string->data || string->byte_len < 0 ||
        (uint64_t)string->byte_len >= UINT32_MAX ||
        (uint64_t)string->byte_len > SIZE_MAX - sizeof(VmSqliteStringHeader) - 1)
        return NULL;
    const size_t byte_len = (size_t)string->byte_len;
    VmSqliteStringHeader* header = (VmSqliteStringHeader*)malloc(
        sizeof(*header) + byte_len + 1);
    if (!header) return NULL;
    memset(header, 0, sizeof(*header));
    header->subtype = 1; /* HEAP_SUBTYPE_STRING in inc/eshkol/eshkol.h */
    header->flags = 0;
#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
    header->payload_size = (uint32_t)(byte_len + 1);
#else
    header->ref_count = 0;
    header->size = (uint32_t)(byte_len + 1);
#endif
    char* data = (char*)(header + 1);
    if (byte_len) memcpy(data, string->data, byte_len);
    data[byte_len] = '\0';
    return data;
}

static int vm_sqlite_pop_double(VM* vm, const char* who, double* result) {
    Value value = vm_pop(vm);
    if (value.type != VAL_INT && value.type != VAL_FLOAT && value.type != VAL_RATIONAL &&
        value.type != VAL_BIGNUM) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: expected a real number", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = as_number_vm(vm, value); return 1;
}

static int vm_sqlite_store_buffer(VM* vm, Value target, const char* bytes, size_t length) {
    if (!vm_value_as_string(vm, target) || !is_valid_heap_ptr(vm, target.as.ptr)) return 0;
    /* SQLite writes into a temporary `make-string` buffer. Replace its
     * backing value with a fresh UTF-8-aware VmString after the C call, so
     * byte counts from SQLite never leave stale codepoint metadata behind. */
    VmString* updated = vm_string_new(&vm->heap.regions, bytes, (int64_t)length);
    if (!updated) return 0;
    vm->heap.objects[target.as.ptr]->opaque.ptr = updated;
    return 1;
}

static const char* vm_sqlite_extern_symbol(int fid) {
    static const char* const symbols[] = {
        "eshkol_sqlite_open", "eshkol_sqlite_close", "eshkol_sqlite_exec",
        "eshkol_sqlite_prepare", "eshkol_sqlite_step", "eshkol_sqlite_reset",
        "eshkol_sqlite_finalize", "eshkol_sqlite_bind_text", "eshkol_sqlite_bind_int",
        "eshkol_sqlite_bind_double", "eshkol_sqlite_bind_null", "eshkol_sqlite_column_text",
        "eshkol_sqlite_column_bytes", "eshkol_sqlite_column_int", "eshkol_sqlite_column_double",
        "eshkol_sqlite_column_count", "eshkol_sqlite_column_name", "eshkol_sqlite_column_type",
        "eshkol_sqlite_last_error", "eshkol_sqlite_last_insert_rowid", "eshkol_sqlite_changes"
    };
    int index = fid - VM_NATIVE_SQLITE_BASE;
    return index >= 0 && index < (int)(sizeof(symbols) / sizeof(symbols[0]))
        ? symbols[index] : NULL;
}

/* Container boundary for the accessor family (SW-221), the VM twin of
 * TaggedValueCodegen::requireContainer. An accessor reads its operand by the
 * container's layout, so it must first establish that the operand IS that
 * container. The accessors used to test for their own type and answer a
 * fabricated value for anything else: (vector-ref (list 1 2 3) 0) answered
 * (), (vector-length (list 1 2 3)) 0, (string-ref (list 1 2) 0) the NUL
 * character. Returns 1 when @p v is one of the @p accepted kinds; otherwise
 * raises a catchable error "<who>: expected <expected>" and returns 0, and the
 * caller must return WITHOUT pushing (the raise restored the handler's stack). */
enum {
    VM_CONTAINER_VECTOR     = 1u << 0,
    VM_CONTAINER_TENSOR     = 1u << 1,
    VM_CONTAINER_STRING     = 1u << 2,
    VM_CONTAINER_BYTEVECTOR = 1u << 3,
};
static int vm_require_container(VM* vm, Value v, unsigned accepted,
                                const char* who, const char* expected) {
    int ok = 0;
    if ((accepted & VM_CONTAINER_VECTOR) && v.type == VAL_VECTOR) ok = 1;
    if ((accepted & VM_CONTAINER_TENSOR) && v.type == VAL_TENSOR) ok = 1;
    if ((accepted & VM_CONTAINER_STRING) && v.type == VAL_STRING) ok = 1;
    if ((accepted & VM_CONTAINER_BYTEVECTOR) && is_heap_type(vm, v, HEAP_BYTEVECTOR)) ok = 1;
    if (ok) return 1;
    char msg[160];
    snprintf(msg, sizeof(msg), "%s: expected %s", who, expected);
    vm_raise_error_msg(vm, msg);
    return 0;
}

/* The accessor implementations shared with the inline opcodes (vm_ops.c). */
static void vm_exec_vec_ref(VM* vm);
static void vm_exec_vec_set(VM* vm);
static void vm_exec_vec_len(VM* vm);
static void vm_exec_str_ref(VM* vm);
static void vm_exec_str_len(VM* vm);

/*
 * Shared int64 bit twiddling for arithmetic-shift / bit-shift-left /
 * bit-shift-right.  The shift amount is clamped to [0, 63] exactly like the
 * native codegen (llvm_codegen.cpp emitArithmeticShiftTagged), so an
 * out-of-word-width count can neither invoke C shift UB nor diverge between
 * substrates.  The left shift goes through uint64_t for the same reason.
 */
static int64_t vm_arith_shift_i64(int64_t val, int64_t count) {
    if (count >= 0) {
        if (count > 63) count = 63;
        return (int64_t)((uint64_t)val << count);
    }
    if (count <= -63) return val >> 63;
    int64_t amt = -count;
    return val >> amt;   /* arithmetic (sign-propagating) right shift */
}

/*
 * Population count for `(popcount n)` / `(bit-count n)`, matching
 * codegenPopcount(): the number of 1 bits for val >= 0, and the
 * width-independent R6RS `bitwise-bit-count` convention -1 - popcount(~val)
 * for val < 0 (Eshkol models a negative integer as an infinite
 * two's-complement bit string).  Portable SWAR — no compiler builtins.
 */
/*
 * Push `(arithmetic-shift a count)` — the shared body of arithmetic-shift,
 * bit-shift-left and bit-shift-right — promoting to the exact bignum domain
 * whenever int64 cannot hold the answer, so the VM matches the native
 * codegen's emitArithmeticShiftTagged() (and the documented
 * `(arithmetic-shift 1 64) => 18446744073709551616`).
 *
 * A bignum operand always takes the exact path; an int64 operand takes it only
 * when a left shift would overflow.  Right shifts of an int64 are always exact
 * on the fast path.
 */
static void vm_push_shift_exact(VM* vm, Value a, int64_t count) {
    static const int64_t VM_MAX_EXACT_SHIFT_BITS = 1048576;
    if (a.type != VAL_BIGNUM) {
        int64_t val = (int64_t)as_number(a);
        if (count < 0) {                       /* right shift: always exact */
            vm_push(vm, INT_VAL(vm_arith_shift_i64(val, count)));
            return;
        }
        if (val == 0) { vm_push(vm, INT_VAL(0)); return; }
        if (count <= 62) {
            int64_t shifted = (int64_t)((uint64_t)val << count);
            if ((shifted >> count) == val) {   /* no bits lost */
                vm_push(vm, INT_VAL(shifted));
                return;
            }
        }
        /* Left shift overflows int64 — fall through to the exact path. */
    }

    if (count > VM_MAX_EXACT_SHIFT_BITS) {
        vm_raise_error_msg(vm, "arithmetic-shift: shift count exceeds maximum bit limit");
        return;
    }

    VmBignum* ab = vm_coerce_bignum(vm, a);
    if (!ab) { vm->error = 1; return; }
    if (count < 0) {
        if (count <= -VM_MAX_EXACT_SHIFT_BITS) {
            uint64_t ab_bits = (uint64_t)(ab->n_limbs > 0 ? ab->n_limbs : 0) * 32ULL;
            uint64_t rshift = (count == INT64_MIN)
                ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)(-count);
            if (rshift >= ab_bits) {
                vm_push(vm, INT_VAL(ab->sign < 0 ? -1 : 0));
                return;
            }
        }
        VmBignum* r = bignum_shift_right(&vm->heap.regions, ab, (int)(-count));
        vm_push_bignum_norm(vm, r);
        return;
    }
    VmBignum* r = bignum_shift_left(&vm->heap.regions, ab, (int)count);
    vm_push_bignum_norm(vm, r);
}

static int64_t vm_popcount_i64(int64_t val) {
    uint64_t v = (uint64_t)(val < 0 ? ~val : val);
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    int64_t bits = (int64_t)((v * 0x0101010101010101ULL) >> 56);
    return val < 0 ? -1 - bits : bits;
}

/* R7RS delay-force trampoline.  Both ordinary and delay-force evaluations
 * join the VM-wide intrusive chain so exceptions and continuations can roll
 * them back in O(1) auxiliary memory.  Successful delay-force chains are
 * path-compressed to the final value. */
static Value vm_force_promise_value(VM* vm, Value initial) {
    const Value mark = vm->promise_eval_head;
    Value current = initial;
    Value final = initial;

    for (;;) {
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, current, &promise)) {
            final = current;
            break;
        }

        const int state = vm_promise_state(promise);
        if (state == 1) {
            final = promise->items[2];
            break;
        }
        if (state == 3 || state == 4) {
            fprintf(stderr, "ERROR: re-entrant force of an evaluating promise\n");
            vm->error = 1;
            final = NIL_VAL;
            break;
        }
        if (state != 0 && state != 2) {
            fprintf(stderr, "ERROR: invalid promise state %d\n", state);
            vm->error = 1;
            final = NIL_VAL;
            break;
        }

        Value thunk = promise->items[1];
        if (thunk.type != VAL_CLOSURE) {
            fprintf(stderr, "ERROR: unforced promise has no callable thunk\n");
            vm->error = 1;
            final = NIL_VAL;
            break;
        }

        if (!vm_promise_eval_begin(vm, current, state)) {
            final = NIL_VAL;
            break;
        }
        Value result = vm_call_closure_from_native(vm, thunk, NULL, 0);
        if (vm->error) {
            final = NIL_VAL;
            break;
        }

        if (state == 0) {
            if (!vm_promise_eval_commit_one(vm, current, result)) {
                final = NIL_VAL;
                break;
            }
            final = result;
            break;
        }

        current = result;
    }

    if (!vm->error) {
        (void)vm_promise_eval_commit_to(vm, mark, final);
    } else {
        vm_promise_eval_unwind_to(vm, mark);
    }
    return final;
}

/**
 * @brief Task #113 — complex-operand dispatch for the scalar math builtins.
 *
 * The unary math opcodes all reduce their operand with `as_number()`, which
 * answers 0 for a VAL_COMPLEX: `(sqrt (make-rectangular -1.0 0.0))` computed
 * sqrt(0) and printed 0, `(exp z)` printed 1. Silently wrong on every complex
 * input. This routes the complex case to the shared transcendental core
 * (<eshkol/core/complex_math.h>) that the native back end also calls, so both
 * engines return the same bits.
 *
 * @param vm Interpreter state.
 * @param a Already-popped operand.
 * @param fid Native call id of the math builtin.
 * @return 1 when @p a was complex and a result (or a fatal error) has been
 *         pushed/recorded; 0 when the caller must handle @p a itself.
 */
/* ── The complex/derivative boundary (ADR-0025) ──
 *
 * The VM's forward carrier is a first-order dual. A real value entering a
 * complex operation is lifted here, and only here: a dual becomes a complex
 * with a tangent in its real part, so the derivative survives. Taylor towers
 * remain attached to the component carrier; the separate hyper-dual lane is
 * still rejected rather than being read as its primal. */
static int vm_real_with_tangent(VM* vm, Value v, double* primal, double* tangent, const char* who) {
    *tangent = 0.0;
    if (v.type == VAL_HYPER_DUAL) {
        char msg[200];
        snprintf(msg, sizeof msg, "%s: a second-order derivative cannot pass through a complex number on the VM; use the native backend", who);
        vm_raise_error_msg(vm, msg);
        return 0;
    }
    if (v.type == VAL_DUAL) {
        VmDual d = vm_dual_operand(vm, v);
        /* A tower or level carries its perturbations in coefficients a
         * (primal, tangent) pair cannot hold: reading it here would be a
         * silently wrong derivative. Callers that can take a carrier take it
         * before reaching this point. */
        if (d.kind != VM_DUAL_KIND_SCALAR) {
            char msg[200];
            snprintf(msg, sizeof msg, "%s: a higher-order or nested derivative cannot pass through this operation on the VM", who);
            vm_raise_error_msg(vm, msg);
            return 0;
        }
        *primal = d.primal;
        *tangent = d.tangent;
        return 1;
    }
    /* SW-199: as_number() knows only the immediate tags and read an exact
     * rational part as 0. */
    *primal = as_number_vm(vm, v);
    return 1;
}

static int vm_complex_operand(VM* vm, Value v, VmComplex* out, const char* who) {
    memset(out, 0, sizeof *out);
    if (v.type == VAL_COMPLEX) {
        *out = *(VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return 1;
    }
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && is_valid_heap_ptr(vm, v.as.ptr)) {
        /* ADR-0025/0027: a real carrier of any kind becomes the real part,
         * whole. */
        VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (d) {
            out->creal = d;
            out->real = as_number_vm(vm, v);
            out->dreal = d->kind == VM_DUAL_KIND_SCALAR ? d->tangent : 0.0;
            return 1;
        }
    }
    return vm_real_with_tangent(vm, v, &out->real, &out->dreal, who);
}

/** @brief A real operand as a carrier for the carrier-aware real functions:
 *         a dual is itself, a number a scalar constant. */
static VmDual* vm_real_carrier(VM* vm, Value v) {
    return vm_ad_point_carrier(vm, v);
}

/* A real result with a tangent is a dual; without one, a plain float. */
static Value vm_real_result(VM* vm, double value, double tangent) {
    return tangent != 0.0 ? vm_make_dual_val(vm, value, tangent) : FLOAT_VAL(value);
}

/* A real elementary function f with derivative fp at x, applied to a real
 * operand that may carry a first-order tangent: pushes f(x), with tangent
 * fp(x) dx when one is present. The one rule for every real function the VM
 * has no dual kernel for, so none of them reads a dual as its primal. */
static void vm_push_real_unary(VM* vm, Value a, double (*f)(double), double (*fp)(double), const char* who,
                               VmDual* (*carrier_fn)(VmRegionStack*, const VmDual*, int), int carrier_op) {
    if (vm->active_tape) {
        int input_slot = vm->sp;
        if (a.type == VAL_DUAL || a.type == VAL_HYPER_DUAL || a.type == VAL_COMPLEX ||
            (input_slot >= 0 && input_slot < STACK_SIZE && vm->ad_node_map[input_slot] >= 0)) {
            char message[192];
            snprintf(message, sizeof(message),
                "reverse-gradient: %s is unsupported for tracked real scalars on the VM", who);
            vm_raise_error_msg(vm, message);
            return;
        }
        if (input_slot >= 0 && input_slot < STACK_SIZE) vm->ad_node_map[input_slot] = -1;
    }
    double x, dx;
    if (a.type == VAL_DUAL && carrier_fn) {
        /* Any carrier kind: the function's own carrier rule (ADR-0027). */
        VmDual* r = carrier_fn(&vm->heap.regions, vm_real_carrier(vm, a), carrier_op);
        if (!r) { vm_raise_error_msg(vm, "carrier allocation failed"); return; }
        vm_push(vm, vm_ad_coeff_value(vm, r));
        return;
    }
    if (!vm_real_with_tangent(vm, a, &x, &dx, who)) return;
    vm_push(vm, vm_real_result(vm, f(x), dx != 0.0 ? fp(x) * dx : 0.0));
}


/* ── asinh acosh atanh log2 log10 exp2 cbrt square (SW-220) ──
 * First-class VM values, on every number kind. A plain real takes the libm
 * function, so its value is bit-identical to native; a carrier (dual, tower,
 * level) or a complex number is composed from the VM's own log / sqrt / exp
 * and arithmetic, which already carry every derivative order and the complex
 * principal branches. */
static void vm_op_arith(VM* vm, char op);
static void vm_dispatch_native(VM* vm, int fid);
static Value vm_math_bin(VM* vm, Value a, Value b, char op) {
    vm_push(vm, a); vm_push(vm, b); vm_op_arith(vm, op);
    return vm->error ? NIL_VAL : vm_pop(vm);
}
static Value vm_math_un(VM* vm, Value a, int fid) {
    vm_push(vm, a); vm_dispatch_native(vm, fid);
    return vm->error ? NIL_VAL : vm_pop(vm);
}
enum { VM_MX_ASINH, VM_MX_ACOSH, VM_MX_ATANH, VM_MX_LOG2, VM_MX_LOG10,
       VM_MX_EXP2, VM_MX_CBRT, VM_MX_SQUARE };
static void vm_math_ext(VM* vm, Value a, int which) {
    if (which == VM_MX_SQUARE) { vm_push(vm, vm_math_bin(vm, a, a, '*')); return; }
    if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE &&
        vm->ad_node_map[vm->sp] >= 0) {
        vm->ad_node_map[vm->sp] = -1;
        vm_raise_error_msg(vm, "reverse-gradient: this math operator is unsupported for tracked real scalars on the VM");
        return;
    }
    if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = -1;
    int carrier = a.type == VAL_DUAL || a.type == VAL_COMPLEX || a.type == VAL_HYPER_DUAL;
    if (!carrier) {
        double x = as_number_vm(vm, a), r = 0.0;
        VmRational* e = vm_exact_rational_of(vm, a);
        /* An exact argument whose value is exact stays exact, as on native:
         * exp2 of an exact integer, log2/log10 of an exact power, cbrt of an
         * exact cube. */
        if (e && !e->is_big && e->denom == 1) {
            int64_t n = e->num;
            if (which == VM_MX_EXP2 && n >= 0 && n < 63) { vm_push(vm, INT_VAL((int64_t)1 << n)); return; }
            if (which == VM_MX_EXP2 && n < 0 && n > -63) {
                Value q = vm_exact_rational_val(vm, vm_rational_make(vm_active_arena(&vm->heap.regions), 1, (int64_t)1 << -n));
                if (q.type != VAL_NIL) { vm_push(vm, q); return; }
            }
            if ((which == VM_MX_LOG2 || which == VM_MX_LOG10) && n > 0) {
                int64_t b = which == VM_MX_LOG2 ? 2 : 10, m = n, k = 0;
                while (m % b == 0) { m /= b; k++; }
                if (m == 1) { vm_push(vm, INT_VAL(k)); return; }
            }
        }
        if (which == VM_MX_CBRT && e) {
            VmDual* c = vm_dual_cbrt(&vm->heap.regions, vm_ad_point_carrier(vm, a));
            vm_push(vm, vm_ad_coeff_value(vm, c));
            return;
        }
        switch (which) {
            case VM_MX_ASINH: r = asinh(x); break;
            case VM_MX_ACOSH: r = acosh(x); break;
            case VM_MX_ATANH: r = atanh(x); break;
            case VM_MX_LOG2:  r = log2(x); break;
            case VM_MX_LOG10: r = log10(x); break;
            case VM_MX_EXP2:  r = exp2(x); break;
            default:          r = cbrt(x); break;
        }
        vm_push(vm, FLOAT_VAL(r));
        return;
    }
    if (a.type == VAL_DUAL) {
        /* A real carrier: the function's own carrier rule. */
        VmRegionStack* rs = &vm->heap.regions;
        VmDual* d = vm_ad_point_carrier(vm, a);
        VmDual* c = NULL;
        switch (which) {
            case VM_MX_ASINH: c = vm_dual_inverse_trig(rs, d, 4); break;
            case VM_MX_ACOSH: c = vm_dual_inverse_trig(rs, d, 5); break;
            case VM_MX_ATANH: c = vm_dual_inverse_trig(rs, d, 3); break;
            case VM_MX_CBRT:  c = vm_dual_cbrt(rs, d); break;
            default: break;
        }
        if (c) { vm_push(vm, vm_ad_coeff_value(vm, c)); return; }
    }
    Value one = FLOAT_VAL(1.0), r = NIL_VAL;
    switch (which) {
    case VM_MX_ASINH:   /* log(x + sqrt(x^2 + 1)) */
        r = vm_math_un(vm, vm_math_bin(vm, a, vm_math_un(vm,
                vm_math_bin(vm, vm_math_bin(vm, a, a, '*'), one, '+'), 25), '+'), 24);
        break;
    case VM_MX_ACOSH:   /* log(x + sqrt(x - 1) sqrt(x + 1)) */
        r = vm_math_un(vm, vm_math_bin(vm, a, vm_math_bin(vm,
                vm_math_un(vm, vm_math_bin(vm, a, one, '-'), 25),
                vm_math_un(vm, vm_math_bin(vm, a, one, '+'), 25), '*'), '+'), 24);
        break;
    case VM_MX_ATANH:   /* (log(1 + x) - log(1 - x)) / 2 */
        r = vm_math_bin(vm, vm_math_bin(vm,
                vm_math_un(vm, vm_math_bin(vm, one, a, '+'), 24),
                vm_math_un(vm, vm_math_bin(vm, one, a, '-'), 24), '-'), FLOAT_VAL(2.0), '/');
        break;
    case VM_MX_LOG2:
        r = vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(log(2.0)), '/');
        break;
    case VM_MX_LOG10:
        r = vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(log(10.0)), '/');
        break;
    case VM_MX_EXP2:
        r = vm_math_un(vm, vm_math_bin(vm, a, FLOAT_VAL(log(2.0)), '*'), 23);
        break;
    default:            /* cbrt: exp(log(x) / 3) on a complex; real carriers
                         * keep the real cube root of a negative value */
        r = vm_math_un(vm, vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(3.0), '/'), 23);
        break;
    }
    if (!vm->error) vm_push(vm, r);
}

static double vm_d_atan(double x)  { return 1.0 / (1.0 + x * x); }
static double vm_d_asin(double x)  { return 1.0 / sqrt(1.0 - x * x); }
static double vm_d_acos(double x)  { return -1.0 / sqrt(1.0 - x * x); }
static double vm_d_sinh(double x)  { return cosh(x); }
static VmDual* vm_dual_hyperbolic(VmRegionStack* rs, const VmDual* a, int sinh_op) {
    return sinh_op ? vm_dual_sinh(rs, a) : vm_dual_cosh(rs, a);
}
static double vm_d_cosh(double x)  { return sinh(x); }

/* Push a complex result, or raise the operation's no-derivative message. */
static void vm_push_complex_result(VM* vm, VmComplex* result) {
    if (vm->heap.regions.dual_error) {
        const char* msg = vm->heap.regions.dual_error;
        vm->heap.regions.dual_error = NULL;
        vm_raise_error_msg(vm, msg);
        return;
    }
    if (!result) {
        if (vm->heap.regions.complex_error) {
            const char* msg = vm->heap.regions.complex_error;
            vm->heap.regions.complex_error = NULL;
            vm_raise_error_msg(vm, msg);
        } else {
            vm->error = 1;
        }
        return;
    }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = result;
    vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = ptr});
}

static Value vm_complex_value(VM* vm, VmComplex* result) {
    if (!result) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = result;
    return (Value){.type = VAL_COMPLEX, .as.ptr = ptr};
}

static int vm_math_complex_value(VM* vm, Value a, int fid) {
    VmComplex z;
    VmComplex* result = NULL;
    int32_t ptr;
    if (vm->active_tape && a.type == VAL_COMPLEX) {
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        vm_raise_error_msg(vm, "reverse-gradient: complex operations are unsupported on the VM");
        return 1;
    }
    if (a.type != VAL_COMPLEX) return 0;
    z = *(VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
    switch (fid) {
        case 20:  result = vm_complex_sin (&vm->heap.regions, &z); break;
        case 21:  result = vm_complex_cos (&vm->heap.regions, &z); break;
        case 22:  result = vm_complex_tan (&vm->heap.regions, &z); break;
        case 23:  result = vm_complex_exp (&vm->heap.regions, &z); break;
        case 24:  result = vm_complex_log (&vm->heap.regions, &z); break;
        case 25:  result = vm_complex_sqrt(&vm->heap.regions, &z); break;
        case 29:  result = vm_complex_asin(&vm->heap.regions, &z); break;
        case 30:  result = vm_complex_acos(&vm->heap.regions, &z); break;
        case 31:  result = vm_complex_atan(&vm->heap.regions, &z); break;
        case 720: result = vm_complex_cosh(&vm->heap.regions, &z); break;
        case 721: result = vm_complex_sinh(&vm->heap.regions, &z); break;
        case 722: result = vm_complex_tanh(&vm->heap.regions, &z); break;
        default: return 0;
    }
    (void)ptr;
    vm_push_complex_result(vm, result);
    return 1;
}

static int vm_complex_arity(int fid) {
    return (fid == 300 || fid == 301 || (fid >= 307 && fid <= 310) ||
            fid == 318 || fid == 319) ? 2 : 1;
}

static void vm_complex_native_value(VM* vm, int fid) {
    do {
        /* The complex-number family is not on the reverse tape. In
         * particular, a real-part projection after make-rectangular used to
         * look like an untracked real constant and silently report zero.
         * Refuse any operation that consumes a tracked argument, including
         * constructors, predicates, and projections. */
        if (vm->active_tape) {
            int arity = vm_complex_arity(fid);
            int tracked = 0;
            for (int i = 0; i < arity && vm->sp - 1 - i >= 0; ++i)
                if (vm->ad_node_map[vm->sp - 1 - i] >= 0) tracked = 1;
            if (tracked) {
                vm_raise_error_msg(vm,
                    "reverse-gradient: complex-number operations are unsupported for tracked values");
                break;
            }
        }
        if (fid == 300) { /* make-rectangular */
            Value imag = vm_pop(vm), real = vm_pop(vm);
            /* ADR-0025/0027: a derivative entering a complex number is kept,
             * whole: each part is a carrier of any kind. */
            if (real.type == VAL_DUAL || imag.type == VAL_DUAL) {
                vm_push_complex_result(vm, vm_complex_from_parts(&vm->heap.regions,
                    vm_real_carrier(vm, real), vm_real_carrier(vm, imag)));
                break;
            }
            double re, dre, im, dim;
            if (!vm_real_with_tangent(vm, real, &re, &dre, "make-rectangular") ||
                !vm_real_with_tangent(vm, imag, &im, &dim, "make-rectangular")) break;
            vm_push_complex_result(vm, vm_complex_new_d(&vm->heap.regions, re, im, dre, dim));
        } else if (fid == 301) { /* make-polar */
            /* Arguments are pushed left-to-right, so angle is on top.  This
             * must be handled before the unary complex-operation path: that
             * path used to pop angle as the magnitude and then magnitude as
             * the angle, silently constructing the wrong complex number. */
            Value angle = vm_pop(vm), magnitude = vm_pop(vm);
            if (angle.type == VAL_DUAL || magnitude.type == VAL_DUAL) {
                VmRegionStack* rs = &vm->heap.regions;
                VmDual* md = vm_real_carrier(vm, magnitude);
                VmDual* td = vm_real_carrier(vm, angle);
                VmDual* re = md && td ? vm_dual_mul(rs, md, vm_dual_cos(rs, td)) : NULL;
                VmDual* im = md && td ? vm_dual_mul(rs, md, vm_dual_sin(rs, td)) : NULL;
                vm_push_complex_result(vm, vm_complex_from_parts(rs, re, im));
                break;
            }
            double m, dm, t, dt;
            if (!vm_real_with_tangent(vm, magnitude, &m, &dm, "make-polar") ||
                !vm_real_with_tangent(vm, angle, &t, &dt, "make-polar")) break;
            /* d(m cos t) = dm cos t - m sin t dt;  d(m sin t) = dm sin t + m cos t dt */
            vm_push_complex_result(vm, vm_complex_new_d(&vm->heap.regions,
                m * cos(t), m * sin(t),
                dm * cos(t) - m * sin(t) * dt,
                dm * sin(t) + m * cos(t) * dt));
        } else if (fid == 302) { /* real-part */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                /* SW-200: the part's carrier is the part; reading only its
                 * first-order tangent dropped every higher coefficient. */
                vm_push(vm, z->creal ? vm_ad_coeff_value(vm, z->creal)
                                     : vm_real_result(vm, z->real, z->dreal));
            } else if (z_val.type == VAL_DUAL || z_val.type == VAL_HYPER_DUAL) {
                vm_push(vm, z_val);   /* a real carrier is its own real part */
            } else { vm_push(vm, FLOAT_VAL(as_number_vm(vm, z_val))); }
        } else if (fid == 303) { /* imag-part */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                vm_push(vm, z->cimag ? vm_ad_coeff_value(vm, z->cimag)
                                     : vm_real_result(vm, z->imag, z->dimag));
            } else { vm_push(vm, FLOAT_VAL(0.0)); }
        } else if (fid == 304) { /* magnitude */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX && vm_complex_has_level_parts(
                    (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr)) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                VmRegionStack* rs = &vm->heap.regions;
                if (z->real == 0.0 && z->imag == 0.0) {
                    vm_raise_error_msg(vm, "magnitude: not differentiable at 0");
                    break;
                }
                VmDual* re = vm_cpx_component(rs, z, 0);
                VmDual* im = vm_cpx_component(rs, z, 1);
                VmDual* r = vm_dual_sqrt(rs, vm_dual_add(rs, vm_dual_mul(rs, re, re),
                                                         vm_dual_mul(rs, im, im)));
                vm_push(vm, vm_ad_coeff_value(vm, r));
            } else if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                double dm = vm_complex_magnitude_tangent(&vm->heap.regions, z);
                if (vm->heap.regions.complex_error) { const char* msg = vm->heap.regions.complex_error; vm->heap.regions.complex_error = NULL; vm_raise_error_msg(vm, msg); break; }
                vm_push(vm, vm_real_result(vm, vm_complex_magnitude(z), dm));
            } else if (z_val.type == VAL_DUAL) {
                vm_push(vm, z_val); vm_dispatch_native(vm, 35);   /* abs keeps the tangent */
            } else { vm_push(vm, FLOAT_VAL(fabs(as_number(z_val)))); }
        } else if (fid == 317) { /* complex? */
            Value v = vm_pop(vm);
            /* SW-31: R7RS 6.2.1 — EVERY number is complex, not only a boxed one. */
            vm_push(vm, BOOL_VAL(vm_tag_is_number(v)));
        } else {
            int is_binary = (fid >= 307 && fid <= 310) || fid == 318 || fid == 319;
            if (is_binary) {
                Value b_val = vm_pop(vm), a_val = vm_pop(vm);
                VmComplex a_z, b_z;
                if (!vm_complex_operand(vm, a_val, &a_z, "complex arithmetic") ||
                    !vm_complex_operand(vm, b_val, &b_z, "complex arithmetic")) break;
                VmComplex* result = NULL;
                switch (fid) {
                    case 307: result = vm_complex_add(&vm->heap.regions, &a_z, &b_z); break;
                    case 308: result = vm_complex_sub(&vm->heap.regions, &a_z, &b_z); break;
                    case 309: result = vm_complex_mul(&vm->heap.regions, &a_z, &b_z); break;
                    case 310: result = vm_complex_div(&vm->heap.regions, &a_z, &b_z); break;
                    case 318: result = vm_complex_expt(&vm->heap.regions, &a_z, &b_z); break;
                    case 319: vm_push(vm, BOOL_VAL(a_z.real == b_z.real && a_z.imag == b_z.imag)); break;
                }
                if (fid != 319) vm_push_complex_result(vm, result);
            } else {
                Value a_val = vm_pop(vm);
                if (fid == 306 && (a_val.type == VAL_DUAL || a_val.type == VAL_HYPER_DUAL)) {
                    vm_push(vm, a_val);   /* the conjugate of a real carrier is itself */
                    break;
                }
                VmComplex a_z;
                if (!vm_complex_operand(vm, a_val, &a_z, "complex operation")) break;
                VmComplex* result = NULL;
                switch (fid) {
                    case 305: {
                        if (vm_complex_has_level_parts(&a_z)) {
                            VmRegionStack* rs = &vm->heap.regions;
                            if (a_z.real == 0.0 && a_z.imag == 0.0) {
                                vm_raise_error_msg(vm, "angle: not differentiable at 0");
                                break;
                            }
                            VmDual* r = vm_dual_atan2(rs, vm_cpx_component(rs, &a_z, 1),
                                                      vm_cpx_component(rs, &a_z, 0));
                            vm_push(vm, vm_ad_coeff_value(vm, r));
                            break;
                        }
                        double da = vm_complex_angle_tangent(&vm->heap.regions, &a_z);
                        if (vm->heap.regions.complex_error) { const char* msg = vm->heap.regions.complex_error; vm->heap.regions.complex_error = NULL; vm_raise_error_msg(vm, msg); break; }
                        vm_push(vm, vm_real_result(vm, vm_complex_angle(&a_z), da));
                        break;
                    }
                    case 306: result = vm_complex_conjugate(&vm->heap.regions, &a_z); break;
                    case 311: result = vm_complex_sqrt(&vm->heap.regions, &a_z); break;
                    case 312: result = vm_complex_exp(&vm->heap.regions, &a_z); break;
                    case 313: result = vm_complex_log(&vm->heap.regions, &a_z); break;
                    case 314: result = vm_complex_sin(&vm->heap.regions, &a_z); break;
                    case 315: result = vm_complex_cos(&vm->heap.regions, &a_z); break;
                    case 316: result = vm_complex_tan(&vm->heap.regions, &a_z); break;
                }
                if (fid != 305) vm_push_complex_result(vm, result);
            }
        }
    } while (0);
}

static void vm_complex_kernel(VM* vm, int fid) {
    if (fid >= 300 && fid <= 319) vm_complex_native_value(vm, fid);
    else vm_math_complex_value(vm, vm_pop(vm), fid);
}

/* A complex number has two real coordinates. Reuse the established
 * forward rules of this pure primitive to record its local real Jacobian
 * on the outer tape. Only tracked input coordinates are seeded. Original
 * operands and the primal result remain VM roots during the local calls. */
static void vm_trace_complex_primitive(VM* vm, int fid, int arity) {
    AdTape* tape = (AdTape*)vm->active_tape;
    int sp = vm->sp, base = sp - arity, pc = vm->pc;
    if (base < 0 || sp + 1 + arity > STACK_SIZE) {
        vm_raise_error_msg(vm, "complex derivative: operand stack capacity exceeded");
        return;
    }
    int parents[4] = {-1, -1, -1, -1};
    for (int i = 0; i < arity; ++i) {
        Value v = vm->stack[base + i];
        if (v.type == VAL_COMPLEX) {
            for (int part = 0; part < 2; ++part)
                parents[2*i + part] = heap_ad_pair_field_node(
                    &vm->heap, v.as.ptr, vm->ad_tape_generation, part);
        } else {
            parents[2*i] = vm->ad_node_map[base + i];
        }
        vm_push(vm, v);
    }
    vm->active_tape = NULL;
    vm_complex_kernel(vm, fid);
    if (vm->error || vm->pc != pc || vm->sp != sp + 1) {
        vm->active_tape = tape;
        return;
    }
    Value primal = vm->stack[sp];
    int is_complex = primal.type == VAL_COMPLEX;
    double partial[2][4] = {{0}};
    for (int axis = 0; axis < 2 * arity && primal.type != VAL_BOOL; ++axis) {
        if (parents[axis] < 0) continue;
        for (int i = 0; i < arity; ++i) {
            Value v = vm->stack[base + i];
            if (i != axis / 2) {
                vm_push(vm, v);
            } else if (v.type == VAL_COMPLEX) {
                const VmComplex* z = (VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                vm_push_complex_result(vm, vm_complex_new_d(&vm->heap.regions,
                    z->real, z->imag, (axis & 1) ? 0.0 : 1.0, (axis & 1) ? 1.0 : 0.0));
            } else {
                vm_push(vm, vm_make_dual_val(vm, as_number_vm(vm, v), 1.0));
            }
            if (vm->error || vm->pc != pc) { vm->active_tape = tape; return; }
        }
        vm_complex_kernel(vm, fid);
        if (vm->error || vm->pc != pc || vm->sp != sp + 2) {
            vm->active_tape = tape;
            return;
        }
        Value tangent = vm_pop(vm);
        if (tangent.type == VAL_COMPLEX) {
            const VmComplex* z = (VmComplex*)vm->heap.objects[tangent.as.ptr]->opaque.ptr;
            partial[0][axis] = z->dreal;
            partial[1][axis] = z->dimag;
        } else {
            partial[0][axis] = vm_dual_tangent_of(vm, tangent);
        }
    }
    vm->active_tape = tape;
    vm->stack[base] = primal;
    vm->sp = base + 1;
    for (int i = base; i < sp + 1 + arity; ++i) vm->ad_node_map[i] = -1;
    if (primal.type == VAL_BOOL) return;
    int nodes[2] = {-1, -1};
    const VmComplex* z = is_complex ? (VmComplex*)vm->heap.objects[primal.as.ptr]->opaque.ptr : NULL;
    for (int part = 0; part < (is_complex ? 2 : 1); ++part) {
        int begin = tape->n_edges;
        for (int axis = 0; axis < 2 * arity; ++axis) {
            if (partial[part][axis] == 0.0) continue;
            if (!ad_append_weight(tape, parents[axis], partial[part][axis])) {
                tape->n_edges = begin;
                vm_raise_error_msg(vm, "complex derivative: tape allocation failed");
                return;
            }
        }
        double value = z ? (part ? z->imag : z->real) : as_number_vm(vm, primal);
        if (!vm_ad_finish_weights(vm, begin, value, &nodes[part])) return;
    }
    if (is_complex) {
        if (!heap_ad_pair_nodes_set(&vm->heap, primal.as.ptr, vm->ad_tape_generation, nodes[0], nodes[1]))
            vm_raise_error_msg(vm, "complex derivative: component storage allocation failed");
    } else {
        vm->ad_node_map[base] = nodes[0];
    }
}

static int vm_math_complex_dispatch(VM* vm, Value a, int fid) {
    if (a.type == VAL_COMPLEX && vm->active_tape &&
        ((AdTape*)vm->active_tape)->allow_complex_intermediates) {
        vm_push(vm, a);
        vm_trace_complex_primitive(vm, fid, 1);
        return 1;
    }
    return vm_math_complex_value(vm, a, fid);
}


/* Build a packed string/symbol when the compiler supplied the exact pack
 * count in the native-call id.  The old ids 100/101 are still handled by the
 * legacy stack scan below so previously serialized ESKB remains readable. */
static void vm_dispatch_packed_literal(VM* vm, int n_packs, int symbol) {
    int len_pos;
    int64_t slen64;
    int slen;
    char* buf;
    VmString* s;
    int32_t ptr;

    if (!vm || n_packs < 0 || n_packs > ESHKOL_VM_PACKED_LITERAL_MAX_PACKS ||
        vm->sp <= n_packs) {
        if (vm) vm->error = 1;
        return;
    }
    len_pos = vm->sp - n_packs - 1;
    if (vm->stack[len_pos].type != VAL_INT) {
        vm->error = 1;
        return;
    }
    slen64 = vm->stack[len_pos].as.i;
    if (slen64 < 0 || slen64 > ESHKOL_VM_PACKED_STRING_MAX_BYTES ||
        (slen64 + 7) / 8 != n_packs) {
        vm->error = 1;
        return;
    }
    slen = (int)slen64;
    buf = (char*)malloc((size_t)slen + 1);
    if (!buf) {
        vm->error = 1;
        return;
    }
    for (int p = n_packs - 1; p >= 0; p--) {
        Value pack_v = vm_pop(vm);
        if (pack_v.type != VAL_INT) {
            free(buf);
            vm->error = 1;
            return;
        }
        uint64_t pack = (uint64_t)pack_v.as.i;
        for (int b = 0; b < 8 && p * 8 + b < slen; b++)
            buf[p * 8 + b] = (char)((pack >> (b * 8)) & 0xFFu);
    }
    vm_pop(vm); /* length */
    buf[slen] = 0;
    s = vm_string_new(&vm->heap.regions, buf, slen);
    free(buf);
    if (!s) {
        vm->error = 1;
        return;
    }
    ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = s;
    vm_push(vm, (Value){.type = symbol ? VAL_SYMBOL : VAL_STRING, .as.ptr = ptr});
}

/* Packed append: [string, length, pack0 .. packN-1] -> [string]. Writes the
 * length bytes carried by the packs onto the end of the string below them,
 * in place. The compiler emits it for the second and later pieces of a long
 * literal, whose string was built a statement earlier by a packed literal and
 * is not shared, so a literal of any length is built at a constant stack
 * depth. The capacity doubles, so building a literal costs time linear in its
 * length. */
static void vm_dispatch_packed_append(VM* vm, int n_packs) {
    if (!vm || n_packs < 0 || n_packs > ESHKOL_VM_PACKED_LITERAL_MAX_PACKS ||
        vm->sp <= n_packs + 1) {
        if (vm) vm->error = 1;
        return;
    }
    const int len_pos = vm->sp - n_packs - 1;
    const Value target = vm->stack[len_pos - 1];
    if (vm->stack[len_pos].type != VAL_INT || target.type != VAL_STRING ||
        target.as.ptr < 0 || target.as.ptr >= vm->heap.next_free ||
        !vm->heap.objects[target.as.ptr] ||
        vm->heap.objects[target.as.ptr]->type != HEAP_STRING) {
        vm->error = 1;
        return;
    }
    const int64_t len64 = vm->stack[len_pos].as.i;
    VmString* s = (VmString*)vm->heap.objects[target.as.ptr]->opaque.ptr;
    if (!s || len64 < 0 || len64 > ESHKOL_VM_PACKED_STRING_MAX_BYTES ||
        (len64 + 7) / 8 != n_packs || s->byte_len > INT_MAX - (int)len64) {
        vm->error = 1;
        return;
    }
    const int len = (int)len64, old_len = s->byte_len, need = old_len + len;
    if (need > s->byte_capacity) {
        int capacity = s->byte_capacity <= INT_MAX / 2 ? s->byte_capacity * 2 : INT_MAX;
        if (capacity < need) capacity = need;
        char* data = (char*)vm_alloc(&vm->heap.regions, (size_t)capacity + 1);
        if (!data) {
            /* Out of room for the literal: a catchable condition, so a
             * program can guard the limit instead of dying on it. */
            vm_raise_error_msg(vm, "string literal: allocation failed");
            return;
        }
        memcpy(data, s->data, (size_t)old_len);
        s->data = data;
        s->byte_capacity = capacity;
    }
    /* The packs are read in place, lowest first, and popped together once
     * every one has been checked, so the bytes land in order through one
     * destination pointer. */
    unsigned char* dst = (unsigned char*)s->data + old_len;
    const Value* packs = &vm->stack[len_pos + 1];
    size_t remaining = (size_t)len;
    for (int p = 0; p < n_packs; ++p, dst += 8, remaining -= 8) {
        if (packs[p].type != VAL_INT) {
            vm->error = 1;
            return;
        }
        uint64_t pack = (uint64_t)packs[p].as.i;
        size_t bytes = remaining < 8 ? remaining : 8;
        for (size_t b = 0; b < bytes; ++b) dst[b] = (unsigned char)(pack >> (8 * b));
    }
    vm->sp = len_pos; /* the packs and the length; the string stays on top */
    s->data[need] = 0;
    s->byte_len = need;
    s->char_len += vm_utf8_char_count(s->data + old_len, len);
}

/**
 * @brief Task #113 — R7RS real-to-complex promotion for `sqrt` and `log`.
 *
 * The square root (and natural log) of a NEGATIVE EXACT real is not a real
 * number: docs/reference/language/numeric-tower.md documents
 * `(display (sqrt -1))` printing `+i`, and the native back end has promoted
 * since the numeric tower landed. The VM answered NaN, so the two engines
 * disagreed on a documented example.
 *
 * Promotion is exactness-aware, exactly as on the native side: an INEXACT
 * negative keeps IEEE semantics (NaN for sqrt, -inf for log), so the
 * documented floating-point behaviour and the infinity/NaN suite are
 * untouched.
 *
 * @param vm Interpreter state.
 * @param a Already-popped operand.
 * @param is_sqrt Non-zero for `sqrt`, zero for `log`.
 * @return 1 when a promoted complex result has been pushed.
 */
static int vm_math_promote_negative(VM* vm, Value a, int is_sqrt) {
    double x, re, im;
    VmComplex* z;
    int32_t ptr;
    if (a.type != VAL_INT && a.type != VAL_BIGNUM && a.type != VAL_RATIONAL) return 0;
    x = as_number_vm(vm, a);
    if (!(x < 0.0)) return 0;
    if (is_sqrt) { re = 0.0; im = sqrt(-x); }
    else         { re = log(-x); im = 3.14159265358979323846; }
    z = vm_complex_new(&vm->heap.regions, re, im);
    if (!z) { vm->error = 1; return 1; }
    ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return 1; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = z;
    vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = ptr});
    return 1;
}

/**
 * @brief Was this operand OMITTED by the caller?
 *
 * ESHKOL_ABSENT_ARG. A builtin whose BUILTINS[] row declares a caller minimum
 * below its opcode's operand count has DOCUMENTED OPTIONAL parameters —
 * `(substring s 1)`, `(read-line)`, `(make-vector 3)` are legal calls that the
 * native engine has always accepted. The VM's builtin bodies load a fixed
 * number of operands, so the call site fills the omitted slots with the VM's
 * unspecified value (OP_VOID) rather than leaving them unwritten, and the op
 * below applies the DOCUMENTED DEFAULT for whichever of its parameters came
 * back absent.
 *
 * A source expression never evaluates to VAL_VOID, so an op cannot mistake a
 * real argument for an omitted one. The default belongs here and nowhere else:
 * `substring`'s missing `end` is the string's length, `make-vector`'s missing
 * fill is 0, `read-line`'s missing port is the current input — facts only the
 * operation knows, which is why lowering a row's minimum without teaching its
 * op the default would turn a refused call into a wrong answer.
 *
 * @see BuiltinDef and vm_builtin_row_min_arity() in lib/backend/eshkol_vm.c
 * @see scripts/gen_builtin_min_arity.py, which derives the minima
 */
static inline int vm_native_absent(Value v) { return v.type == VAL_VOID; }

/**
 * @brief Render @p n to its R7RS exact/inexact external representation as a
 *        heap VmString — shared by `number->string` (native calls 563/569)
 *        and print_value_mode()'s VAL_RATIONAL/VAL_BIGNUM display cases, so
 *        a bignum integer or a bignum-backed rational formats identically
 *        (and exactly) through either path off one bignum_to_string() call
 *        per limb array, rather than two independent formatters.
 *
 *        Before this, `number->string` routed every value through
 *        as_number() (VAL_INT/FLOAT/CHAR only — a double 0.0 default for
 *        anything else) and then a plain-double formatter, so
 *        `(number->string (/ (expt 7 30) (expt 11 25)))`, an exact
 *        bignum-backed rational, printed "0" (SW-157).
 */
static VmString* vm_number_value_to_string(VM* vm, Value n) {
    VmRegionStack* rs = &vm->heap.regions;
    if (n.type == VAL_RATIONAL || n.type == VAL_BIGNUM) {
        HeapObject* obj = is_valid_heap_ptr(vm, n.as.ptr) ? vm->heap.objects[n.as.ptr] : NULL;
        if (obj && obj->opaque.ptr) {
            if (n.type == VAL_BIGNUM) {
                char* s = bignum_to_string(rs, (const VmBignum*)obj->opaque.ptr);
                if (s) return vm_string_from_cstr(rs, s);
            } else {
                VmRational* r = (VmRational*)obj->opaque.ptr;
                if (r->is_big) {
                    char* ns = bignum_to_string(rs, r->big_num);
                    char* ds = bignum_to_string(rs, r->big_den);
                    if (ns && ds) {
                        size_t nl = strlen(ns), dl = strlen(ds);
                        char* buf = (char*)vm_alloc(rs, nl + 1 + dl + 1);
                        if (buf) {
                            memcpy(buf, ns, nl);
                            buf[nl] = '/';
                            memcpy(buf + nl + 1, ds, dl);
                            buf[nl + 1 + dl] = 0;
                            return vm_string_from_cstr(rs, buf);
                        }
                    }
                } else {
                    char buf[48];
                    if (r->denom == 1) snprintf(buf, sizeof(buf), "%lld", (long long)r->num);
                    else snprintf(buf, sizeof(buf), "%lld/%lld", (long long)r->num, (long long)r->denom);
                    return vm_string_from_cstr(rs, buf);
                }
            }
        }
        /* Heap object missing/malformed: fall through to the double path
         * below so the call still answers rather than crashing. */
    }
    return vm_number_to_string(rs, as_number_vm(vm, n));
}

static int vm_ad_reject_untraced_input(VM* vm, int slot, const char* operation) {
    if (!vm || !vm->active_tape || slot < 0 || slot >= STACK_SIZE) return 0;
    int node = vm->ad_node_map[slot];
    if (node == -1) { vm->ad_node_map[slot] = -1; return 0; }
    vm->ad_node_map[slot] = -1;
    char message[192];
    snprintf(message, sizeof(message),
        "reverse-gradient: %s is unsupported for tracked real scalars on the VM", operation);
    vm_raise_error_msg(vm, message);
    return 1;
}


/* Checkpoint digests use the VM's existing portable SHA-256 implementation.
 * Entropy keeps the native core CSPRNG; a WASM host without that facility
 * raises instead of substituting deterministic or weak random data. */
#if !defined(__EMSCRIPTEN__)
extern int eshkol_random_bytes(char*, size_t);
extern int eshkol_random_hex(char*, size_t);
#endif

static void vm_dispatch_content_extern(VM* vm, int fid) {
    int64_t capacity;
    if (!vm_sqlite_pop_i64(vm, "content extern output size", &capacity)) return;
    Value target = vm_pop(vm);
    VmString* output = vm_value_as_string(vm, target);
    if (!output || !output->data || capacity < 0 || capacity > output->byte_len) {
        vm_raise_error_msg(vm, "content extern: output size exceeds string buffer");
        return;
    }
    int output_length = output->byte_len;
    if (fid == VM_NATIVE_RANDOM_BYTES_EXTERN || fid == VM_NATIVE_RANDOM_HEX_EXTERN) {
        if (fid == VM_NATIVE_RANDOM_HEX_EXTERN && capacity >= output_length) {
            vm_raise_error_msg(vm, "random-hex-raw: buffer needs room for terminator");
            return;
        }
#if defined(__EMSCRIPTEN__)
        vm_raise_error_msg(vm, "secure random extern is unavailable on this VM host");
        return;
#else
        char* buffer = (char*)malloc((size_t)output_length + 1);
        if (!buffer) { vm_raise_error_msg(vm, "content extern: output allocation failed"); return; }
        memcpy(buffer, output->data, (size_t)output_length + 1);
        int rc = fid == VM_NATIVE_RANDOM_BYTES_EXTERN
            ? eshkol_random_bytes(buffer, (size_t)capacity)
            : eshkol_random_hex(buffer, (size_t)capacity);
        if (rc == 0 && !vm_sqlite_store_buffer(vm, target, buffer, (size_t)output_length)) {
            free(buffer); vm_raise_error_msg(vm, "content extern: output update failed"); return;
        }
        free(buffer); vm_push(vm, INT_VAL(rc)); return;
#endif
    }

    int64_t data_length, key_length = 0;
    VmString *data, *key = NULL;
    if (!vm_sqlite_pop_i64(vm, "content extern data size", &data_length) ||
        !vm_sqlite_pop_string(vm, "content extern data", &data)) return;
    if (data_length < 0 || data_length > data->byte_len) {
        vm_raise_error_msg(vm, "content extern: data size exceeds string"); return;
    }
    if (fid == VM_NATIVE_HMAC_SHA256_EXTERN) {
        if (!vm_sqlite_pop_i64(vm, "content extern key size", &key_length) ||
            !vm_sqlite_pop_string(vm, "content extern key", &key)) return;
        if (key_length < 0 || key_length > key->byte_len) {
            vm_raise_error_msg(vm, "content extern: key size exceeds string"); return;
        }
    }
    if (capacity < 65) { vm_push(vm, INT_VAL(-1)); return; }
    unsigned char digest[32];
    VmSha256 hash;
    if (key) {
        unsigned char block[64] = {0}, inner[32], pad[64];
        if (key_length > 64) {
            vm_sha256_init(&hash);
            vm_sha256_update(&hash, (const unsigned char*)key->data, (size_t)key_length);
            vm_sha256_final(&hash, block);
        } else memcpy(block, key->data, (size_t)key_length);
        for (int i = 0; i < 64; ++i) pad[i] = block[i] ^ 0x36;
        vm_sha256_init(&hash); vm_sha256_update(&hash, pad, sizeof(pad));
        vm_sha256_update(&hash, (const unsigned char*)data->data, (size_t)data_length);
        vm_sha256_final(&hash, inner);
        for (int i = 0; i < 64; ++i) pad[i] = block[i] ^ 0x5c;
        vm_sha256_init(&hash); vm_sha256_update(&hash, pad, sizeof(pad));
        vm_sha256_update(&hash, inner, sizeof(inner)); vm_sha256_final(&hash, digest);
    } else {
        vm_sha256_init(&hash);
        vm_sha256_update(&hash, (const unsigned char*)data->data, (size_t)data_length);
        vm_sha256_final(&hash, digest);
    }
    char* buffer = (char*)malloc((size_t)output_length + 1);
    if (!buffer) { vm_raise_error_msg(vm, "content extern: output allocation failed"); return; }
    memcpy(buffer, output->data, (size_t)output_length + 1);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        buffer[2*i] = hex[digest[i] >> 4]; buffer[2*i+1] = hex[digest[i] & 15];
    }
    buffer[64] = 0;
    int ok = vm_sqlite_store_buffer(vm, target, buffer, (size_t)output_length);
    free(buffer);
    if (!ok) { vm_raise_error_msg(vm, "content extern: output update failed"); return; }
    vm_push(vm, INT_VAL(0));
}

static void vm_dispatch_sqlite_extern(VM* vm, int fid) {
    const char* missing = "SQLite extern is unavailable on this VM host";
    switch (fid) {
    case VM_NATIVE_SQLITE_OPEN: {
        Value v = vm_pop(vm); VmString* s = vm_value_as_string(vm, v);
        VmSqliteOpenFn fn = (VmSqliteOpenFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_open");
        if (!fn) { vm_raise_error_msg(vm, missing); break; }
        if (!s || !s->data) { vm_raise_error_msg(vm, "sqlite-open-raw: expected string"); break; }
        vm_push(vm, INT_VAL(fn(s->data))); break;
    }
    case VM_NATIVE_SQLITE_CLOSE:
    case VM_NATIVE_SQLITE_FINALIZE: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "SQLite close/finalize", &h)) break;
        if (fid == VM_NATIVE_SQLITE_CLOSE) {
            VmSqliteCloseFn fn = (VmSqliteCloseFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_close");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } fn(h);
        } else {
            VmSqliteVoidHandleFn fn = (VmSqliteVoidHandleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_finalize");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } fn(h);
        }
        vm_push(vm, (Value){.type = VAL_VOID, .as.i = 0}); break;
    }
    case VM_NATIVE_SQLITE_EXEC:
    case VM_NATIVE_SQLITE_PREPARE: {
        VmString* sql; int64_t h;
        if (!vm_sqlite_pop_string(vm, "SQLite SQL", &sql) || !vm_sqlite_pop_i64(vm, "SQLite SQL", &h)) break;
        if (fid == VM_NATIVE_SQLITE_EXEC) {
            VmSqliteExecFn fn = (VmSqliteExecFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_exec");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, sql->data)));
        } else {
            VmSqlitePrepareFn fn = (VmSqlitePrepareFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_prepare");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, sql->data)));
        }
        break;
    }
    case VM_NATIVE_SQLITE_STEP:
    case VM_NATIVE_SQLITE_RESET:
    case VM_NATIVE_SQLITE_COLUMN_COUNT:
    case VM_NATIVE_SQLITE_CHANGES: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "SQLite handle operation", &h)) break;
        const char* name = fid == VM_NATIVE_SQLITE_STEP ? "eshkol_sqlite_step" :
            fid == VM_NATIVE_SQLITE_RESET ? "eshkol_sqlite_reset" :
            fid == VM_NATIVE_SQLITE_COLUMN_COUNT ? "eshkol_sqlite_column_count" : "eshkol_sqlite_changes";
        VmSqliteHandleFn fn = (VmSqliteHandleFn)(uintptr_t)vm_runtime_symbol(name);
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h))); break;
    }
    case VM_NATIVE_SQLITE_BIND_TEXT: {
        VmString* text; int i; int64_t h;
        if (!vm_sqlite_pop_string(vm, "sqlite-bind-text-raw", &text) || !vm_sqlite_pop_i32(vm, "sqlite-bind-text-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-text-raw", &h)) break;
        VmSqliteBindTextFn fn = (VmSqliteBindTextFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_text");
        if (!fn) { vm_raise_error_msg(vm, missing); break; }
        char* tagged_text = vm_sqlite_header_string_copy(text);
        if (!tagged_text) { vm_raise_error_msg(vm, "sqlite-bind-text-raw: text allocation failed"); break; }
        int rc = fn(h, i, tagged_text);
        free((VmSqliteStringHeader*)tagged_text - 1);
        vm_push(vm, INT_VAL(rc)); break;
    }
    case VM_NATIVE_SQLITE_BIND_INT: {
        int64_t v, h; int i;
        if (!vm_sqlite_pop_i64(vm, "sqlite-bind-int-raw", &v) || !vm_sqlite_pop_i32(vm, "sqlite-bind-int-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-int-raw", &h)) break;
        VmSqliteBindIntFn fn = (VmSqliteBindIntFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_int");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i, v))); break;
    }
    case VM_NATIVE_SQLITE_BIND_DOUBLE: {
        double v; int i; int64_t h;
        if (!vm_sqlite_pop_double(vm, "sqlite-bind-double-raw", &v) || !vm_sqlite_pop_i32(vm, "sqlite-bind-double-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-double-raw", &h)) break;
        VmSqliteBindDoubleFn fn = (VmSqliteBindDoubleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_double");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i, v))); break;
    }
    case VM_NATIVE_SQLITE_BIND_NULL: {
        int i; int64_t h;
        if (!vm_sqlite_pop_i32(vm, "sqlite-bind-null-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-null-raw", &h)) break;
        VmSqliteBindNullFn fn = (VmSqliteBindNullFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_null");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i))); break;
    }
    case VM_NATIVE_SQLITE_COLUMN_TEXT:
    case VM_NATIVE_SQLITE_COLUMN_NAME:
    case VM_NATIVE_SQLITE_LAST_ERROR: {
        int64_t cap; if (!vm_sqlite_pop_i64(vm, "SQLite output capacity", &cap)) break;
        Value target = vm_pop(vm); int index = 0; int64_t h = 0;
        if (fid != VM_NATIVE_SQLITE_LAST_ERROR && (!vm_sqlite_pop_i32(vm, "SQLite column index", &index) || !vm_sqlite_pop_i64(vm, "SQLite column handle", &h))) break;
        if (fid == VM_NATIVE_SQLITE_LAST_ERROR && !vm_sqlite_pop_i64(vm, "sqlite-last-error-raw", &h)) break;
        VmString* old = vm_value_as_string(vm, target);
        if (!old || cap <= 0 || (uint64_t)cap > (uint64_t)old->byte_len || (uint64_t)cap > SIZE_MAX) { vm_raise_error_msg(vm, "SQLite output capacity exceeds Scheme buffer"); break; }
        char* buf = (char*)calloc((size_t)cap, 1); if (!buf) { vm_raise_error_msg(vm, "SQLite output allocation failed"); break; }
        int n = -1;
        if (fid == VM_NATIVE_SQLITE_COLUMN_TEXT) { VmSqliteCopyColumnFn fn = (VmSqliteCopyColumnFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_text"); if (fn) n = fn(h,index,buf,(size_t)cap); }
        else if (fid == VM_NATIVE_SQLITE_COLUMN_NAME) { VmSqliteCopyColumnFn fn = (VmSqliteCopyColumnFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_name"); if (fn) n = fn(h,index,buf,(size_t)cap); }
        else { VmSqliteCopyErrorFn fn = (VmSqliteCopyErrorFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_last_error"); if (fn) n = fn(h,buf,(size_t)cap); }
        if (n < 0 && !vm_runtime_symbol(fid == VM_NATIVE_SQLITE_COLUMN_TEXT ? "eshkol_sqlite_column_text" : fid == VM_NATIVE_SQLITE_COLUMN_NAME ? "eshkol_sqlite_column_name" : "eshkol_sqlite_last_error")) { free(buf); vm_raise_error_msg(vm, missing); break; }
        if (n >= 0 && (uint64_t)n < (uint64_t)cap && !vm_sqlite_store_buffer(vm,target,buf,(size_t)n)) { free(buf); vm_raise_error_msg(vm,"SQLite output string update failed"); break; }
        free(buf); vm_push(vm, INT_VAL(n)); break;
    }
    case VM_NATIVE_SQLITE_COLUMN_BYTES:
    case VM_NATIVE_SQLITE_COLUMN_INT:
    case VM_NATIVE_SQLITE_COLUMN_DOUBLE:
    case VM_NATIVE_SQLITE_COLUMN_TYPE: {
        int i; int64_t h;
        if (!vm_sqlite_pop_i32(vm, "SQLite column access", &i) || !vm_sqlite_pop_i64(vm, "SQLite column access", &h)) break;
        if (fid == VM_NATIVE_SQLITE_COLUMN_DOUBLE) { VmSqliteColumnDoubleFn fn = (VmSqliteColumnDoubleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_double"); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,FLOAT_VAL(fn(h,i))); }
        else if (fid == VM_NATIVE_SQLITE_COLUMN_TYPE) { VmSqliteColumnIntFn fn = (VmSqliteColumnIntFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_type"); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h,i))); }
        else { const char* n = fid == VM_NATIVE_SQLITE_COLUMN_BYTES ? "eshkol_sqlite_column_bytes" : "eshkol_sqlite_column_int"; VmSqliteColumnI64Fn fn = (VmSqliteColumnI64Fn)(uintptr_t)vm_runtime_symbol(n); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h,i))); }
        break;
    }
    case VM_NATIVE_SQLITE_LAST_INSERT_ROWID: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "sqlite-last-insert-rowid-raw", &h)) break;
        typedef int64_t (*Fn)(int64_t); Fn fn = (Fn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_last_insert_rowid");
        if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h))); break;
    }
    default: vm_raise_error_msg(vm, "unknown SQLite VM extern"); break;
    }
}

#include "vm_char_string_ext.c"
#include "vm_host_ext.c"
#include "vm_ml_ext.c"
#include "vm_dnc_ext.c"

/**
 * @brief Natives whose effect on EXISTING heap objects is fully covered by the
 *        region write barrier: they only read, build new objects, write to the
 *        operand stack or to VM-lifetime tables that are mark roots, or store
 *        through heap_write_barrier. Each id below was checked against its
 *        case in vm_dispatch_native.
 *
 * Any other native called while a region is open counts as an unbarriered
 * mutation (heap_note_unbarriered), and every region open at that moment
 * marks from the whole heap at its exit instead of from its remembered set.
 * Adding an id here is a claim about that native's stores; an id left out
 * costs only exit time.
 */
static int vm_native_store_audited(int fid) {
    if (fid >= ESHKOL_VM_PACKED_STRING_FID_BASE && fid < ESHKOL_VM_PACKED_STRING_FID_LIMIT)
        return 1;                           /* new string literal */
    if (fid >= ESHKOL_VM_PACKED_SYMBOL_FID_BASE && fid < ESHKOL_VM_PACKED_SYMBOL_FID_LIMIT)
        return 1;                           /* new or interned symbol */
    switch (fid) {
    case 42: case 43: case 44:              /* odd?, even?, zero?: read a number */
    case 51:                                /* number->string: new string */
    case 134:                               /* equal?: deep read, no store */
    case 203: case 204:                     /* null?, pair? */
    case 215:                               /* string->number: new number */
    case 551: case 553: case 554: case 555: case 560:
                                            /* string-ref, substring, append,
                                               contains, =?: read, or a new
                                               string; never a store into one */
    case 660: case 661:                     /* make-hash-table, hash-ref */
    case 662:                               /* hash-set!: barriered above */
    case 20: case 21: case 22: case 23: case 24: case 25: case 26: case 27:
    case 28: case 29: case 30: case 31: case 32: case 33: case 34: case 35:
    case 36: case 37: case 38:              /* numeric functions: new numbers */
    case 60:                                /* newline */
    case 71:                                /* length */
    case 77: case 78: case 79: case 80: case 81: case 82: case 83: /* c[ad]+r */
    case 135: case 136:                     /* append, reverse: new pairs */
    case 140:                               /* vector->list */
    case 146: case 147: case 148: case 149: case 150: /* numeric comparisons */
    case 151:                               /* open-slot registration: no Value store */
    case 152:                               /* close open slots: barriered */
    case 186:                               /* list-ref */
    case 200: case 201: case 202:           /* car, cdr, cons */
    case 205:                               /* not */
    case 211:                               /* display: malloc-backed port buffers */
    case 213:                               /* exact->inexact */
    case 218:                               /* make-vector */
    case 219: case 220: case 221:           /* vector-ref, vector-set! (barriered), -length */
    case 227:                               /* list->vector */
    case 229: case 230:                    /* set-car!/set-cdr! (barriered) */
    case 237: case VM_NATIVE_ERROR_WITH_IRRITANTS: /* error: raises a new object */
    case 252:                               /* open-slot propagation: barriered */
    case 550:                               /* string-length */
    case 1973:                              /* current-time-ns: pushes an integer */
    case 2213: case 2214:                   /* with-region bracket */
        return 1;
    default:
        return 0;
    }
}

static void vm_apply_width_error(VM* vm) {
    char msg[192];
    snprintf(msg, sizeof(msg),
             "call: the procedure declares more than %d fixed parameters, "
             "more than a call through a procedure value dispatches on; call it by name",
             ESHKOL_MAX_VALUE_CALL_PARAMETERS);
    vm_raise_error_msg(vm, msg);
}

/* A variadic entry immediately packs its rest arguments. Construct that
 * same fresh list here instead of expanding the caller's list onto the VM
 * stack and then packing it again. Prefix operands already occupy stack
 * slots. The result occupies only the fixed slots and one rest slot. */
static int vm_apply_variadic(VM* vm, Value func, int prefix, Value list) {
    if (func.type != VAL_CLOSURE || !is_heap_type(vm, func, HEAP_CLOSURE)) return 0;
    const HeapObject* closure = vm->heap.objects[func.as.ptr];
    const int pc = closure->closure.func_pc;
    if (closure->closure.arity != VM_FUNC_ARITY_VARIADIC ||
        pc < 0 || pc >= vm->code_len || vm->code[pc].op != OP_PACK_REST) return 0;
    const int fixed = vm->code[pc].operand;
    if (fixed < 0) return 0;

    /* A proper list has at most one link per heap slot. Validate before
     * allocating so cycles and dotted tails both raise a catchable error. */
    int count = 0;
    Value end = list;
    while (end.type == VAL_PAIR && count < vm->heap.next_free &&
           is_heap_type(vm, end, HEAP_CONS)) {
        end = vm->heap.objects[end.as.ptr]->cons.cdr;
        ++count;
    }
    if (end.type != VAL_NIL) {
        vm_raise_error_msg(vm, "apply: final argument must be a proper list");
        return 1;
    }
    if (fixed > ESHKOL_MAX_VALUE_CALL_PARAMETERS) {
        vm_apply_width_error(vm);
        return 1;
    }
    if (prefix + count < fixed) return 0; /* use the normal minimum-arity error */
    const int base = vm->sp - prefix;
    if (base >= STACK_SIZE - fixed) {
        vm_raise_error_msg(vm, "apply: argument list exceeds VM stack capacity");
        return 1;
    }
    Value rest = NIL_VAL;
    int32_t last = -1;
    for (int i = 0; i < prefix + count; ++i) {
        Value item;
        int ad = -1;
        if (i < prefix) {
            if (i < fixed) continue;
            item = vm->stack[base + i];
            if (vm->active_tape) ad = vm->ad_node_map[base + i];
        } else {
            const HeapObject* cell = vm->heap.objects[list.as.ptr];
            if (vm->active_tape)
                ad = heap_ad_pair_field_node(&vm->heap, list.as.ptr, vm->ad_tape_generation, 0);
            item = cell->cons.car;
            list = cell->cons.cdr;
            if (i < fixed) {
                vm->stack[base + i] = item;
                vm->ad_node_map[base + i] = ad;
                continue;
            }
        }
        const int32_t slot = heap_alloc(&vm->heap);
        if (slot < 0) { vm->error = 1; return 1; }
        HeapObject* copy = vm->heap.objects[slot];
        copy->type = HEAP_CONS;
        copy->cons.car = item;
        copy->cons.cdr = NIL_VAL;
        if (vm->active_tape &&
            !heap_ad_pair_nodes_set(&vm->heap, slot, vm->ad_tape_generation, ad, -1)) {
            vm->error = 1;
            return 1;
        }
        if (last < 0) rest = PAIR_VAL(slot);
        else vm->heap.objects[last]->cons.cdr = PAIR_VAL(slot);
        last = slot;
    }
    vm->sp = base + fixed;
    vm->ad_node_map[vm->sp] = -1;
    vm_push(vm, rest);
    if (vm_enter_call(vm, fixed + 1, vm->pc) > 0)
        ++vm->pc; /* OP_PACK_REST has already run */
    return 1;
}

