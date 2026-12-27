/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Tensor math runtime helpers.
 */

#include "arena_memory.h"
#include "taylor_opcodes.h"
#include <eshkol/tensor_validation.h>
#include <eshkol/core/tensor_inverse_checked.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" int32_t eshkol_tensor_inverse_checked_abi(
        const void* input, double* work, void* inverse, int64_t n) {
    return eshkol_tensor_inverse_checked(input, work, inverse, n);
}

// These helpers are called from LLVM-generated code through extern "C" names.
// They operate on raw double arrays in row-major order.

extern "C" void eshkol_type_error_with_operand(const char* proc_name,
                                                const char* expected_type,
                                                const eshkol_tagged_value_t* actual);
extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type,
                                      const char* fmt, ...);

namespace {

/* Forward-mode tensor boundaries use the same 64-byte jet layout emitted by
 * AutodiffCodegen::packDualToTagged. Coefficient s belongs to the monomial
 * whose bits name its perturbations (bit 0 = e1, bit 1 = e2, bit 2 = the
 * reverse seed ep), each nilpotent, so c[3] is the mixed e1e2 term a Hessian
 * reads. The rules below are the complete truncated algebra: a product's
 * coefficient s sums x[a] y[s\a] over the subsets a of s, a quotient follows
 * the division recurrence, and a unary f composes its Taylor coefficients
 * with the nilpotent part. Single-perturbation coefficients are evaluated in
 * exactly the order the VM's first-order tensor duals mirror
 * (lib/backend/vm_tensor_ops.c, docs/VM_PARITY.md), so first-order results
 * stay bit-identical across engines. */
struct tensor_dual_jet {
    double c[8];
};

static tensor_dual_jet jet_zero(double value = 0.0) {
    tensor_dual_jet out{};
    out.c[0] = value;
    return out;
}

extern "C" int eshkol_is_taylor_tagged(const eshkol_tagged_value_t* tv);

static tensor_dual_jet jet_from_tagged(const eshkol_tagged_value_t& value,
                                      const char* op_name) {
    const uint8_t base = (uint8_t)(value.type & 0x0F);
    if (base == ESHKOL_VALUE_DUAL_NUMBER) {
        if (!value.data.ptr_val) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                                 "%s: null forward dual element",
                                 op_name ? op_name : "tensor AD");
        }
        return *(const tensor_dual_jet*)(uintptr_t)value.data.ptr_val;
    }
    if (base == ESHKOL_VALUE_DOUBLE) return jet_zero(value.data.double_val);
    if (base == ESHKOL_VALUE_INT64) return jet_zero((double)value.data.int_val);
    if (eshkol_is_taylor_tagged(&value)) {
        /* A jet tensor may hold Taylor towers (ADR-0020 amendment 2): element
         * reads return them whole, but these kernels carry a first-order f64
         * jet only. Refuse by name rather than read the tower as a number. */
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: a Taylor-mode derivative (derivative-n, taylor, or an "
                             "exact point) has no rule in this tensor operation; read the "
                             "elements with tensor-ref or vector-ref instead",
                             op_name ? op_name : "tensor AD");
    }
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                         "%s: tensor AD requires numeric elements",
                         op_name ? op_name : "tensor AD");
    return jet_zero();
}

static tensor_dual_jet jet_add(const tensor_dual_jet& a,
                               const tensor_dual_jet& b) {
    tensor_dual_jet out{};
    for (int i = 0; i < 8; ++i) out.c[i] = a.c[i] + b.c[i];
    return out;
}

static tensor_dual_jet jet_sub(const tensor_dual_jet& a,
                               const tensor_dual_jet& b) {
    tensor_dual_jet out{};
    for (int i = 0; i < 8; ++i) out.c[i] = a.c[i] - b.c[i];
    return out;
}

/* The product and quotient rules below are written as plain multiplies and
 * adds, and the build compiles them that way: CMakeLists.txt sets
 * -ffp-contract=off for the whole project because these kernels feed the
 * cross-engine parity contract (docs/VM_PARITY.md).  Letting a compiler fuse
 * `a*b + c` here rounds once on AArch64/x86-64-with-FMA and twice on
 * WebAssembly, which has no scalar f64 FMA instruction — a one-ulp
 * native-vs-WASM divergence in the same source.  If a future kernel wants a
 * fused product, it must say so with an explicit fma() call. */
static inline bool jet_single_perturbation(int s) { return (s & (s - 1)) == 0; }

/* Sum over the proper, nonempty subsets a of s of x[a] * y[s ^ a]: the
 * cross terms a product gains at a multi-perturbation coefficient. */
static double jet_cross_terms(const double* x, const double* y, int s) {
    double acc = 0.0;
    for (int a = (s - 1) & s; a > 0; a = (a - 1) & s) acc += x[a] * y[s ^ a];
    return acc;
}

static tensor_dual_jet jet_mul(const tensor_dual_jet& a,
                               const tensor_dual_jet& b) {
    tensor_dual_jet out{};
    for (int s = 1; s < 8; ++s) {
        out.c[s] = a.c[s] * b.c[0] + a.c[0] * b.c[s];
        if (!jet_single_perturbation(s)) out.c[s] += jet_cross_terms(a.c, b.c, s);
    }
    out.c[0] = a.c[0] * b.c[0];
    return out;
}

static tensor_dual_jet jet_div(const tensor_dual_jet& a,
                               const tensor_dual_jet& b,
                               const char* op_name) {
    if (b.c[0] == 0.0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: division by zero in forward dual tensor",
                             op_name ? op_name : "tensor AD");
    }
    tensor_dual_jet out{};
    const double inv = 1.0 / b.c[0];
    const double inv2 = inv * inv;
    out.c[0] = a.c[0] * inv;
    /* q_s = (a_s - sum over nonempty t subset of s of b_t q_{s\t}) / b_0; at a
     * single perturbation this is a_s/b_0 - a_0 b_s/b_0^2. Subsets of s are
     * numerically smaller than s, so ascending s sees every q it reads. */
    for (int s = 1; s < 8; ++s) {
        if (jet_single_perturbation(s)) {
            out.c[s] = a.c[s] * inv - a.c[0] * b.c[s] * inv2;
        } else {
            double acc = a.c[s];
            for (int t = s; t > 0; t = (t - 1) & s) acc -= b.c[t] * out.c[s ^ t];
            out.c[s] = acc * inv;
        }
    }
    return out;
}

/* n (x) n and n (x) n (x) n for the nilpotent part n of a jet (n[0] = 0). Only
 * multi-perturbation coefficients of a power of n are nonzero. */
static void jet_nilpotent_powers(const tensor_dual_jet& a, double* n2, double* n3) {
    double n[8];
    std::memcpy(n, a.c, sizeof(n));
    n[0] = 0.0;
    for (int s = 0; s < 8; ++s) n2[s] = s == 0 ? 0.0 : jet_cross_terms(n, n, s);
    for (int s = 0; s < 8; ++s) n3[s] = s == 0 ? 0.0 : jet_cross_terms(n2, n, s);
}

static tensor_dual_jet jet_unary_sqrt(const tensor_dual_jet& a,
                                      const char* op_name) {
    if (a.c[0] < 0.0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: square root domain error in forward dual tensor",
                             op_name ? op_name : "tensor AD");
    }
    tensor_dual_jet out{};
    const double root = std::sqrt(a.c[0]);
    out.c[0] = root;
    if (root == 0.0) return out;
    /* sqrt(x0 + n) = root + n/(2 root) - n^2/(8 root^3) + n^3/(16 root^5). */
    double n2[8], n3[8];
    jet_nilpotent_powers(a, n2, n3);
    const double root3 = root * root * root;
    const double g2 = -1.0 / (8.0 * root3);
    const double g3 = 1.0 / (16.0 * root3 * root * root);
    for (int s = 1; s < 8; ++s) {
        out.c[s] = a.c[s] / (2.0 * root);
        if (!jet_single_perturbation(s)) out.c[s] += g2 * n2[s] + g3 * n3[s];
    }
    return out;
}

static tensor_dual_jet jet_unary_exp(const tensor_dual_jet& a) {
    tensor_dual_jet out{};
    const double value = std::exp(a.c[0]);
    out.c[0] = value;
    /* exp(x0 + n) = value (1 + n + n^2/2 + n^3/6). */
    double n2[8], n3[8];
    jet_nilpotent_powers(a, n2, n3);
    for (int s = 1; s < 8; ++s) {
        out.c[s] = value * a.c[s];
        if (!jet_single_perturbation(s))
            out.c[s] += value * (0.5 * n2[s] + n3[s] / 6.0);
    }
    return out;
}

static tensor_dual_jet jet_max(const tensor_dual_jet& a,
                               const tensor_dual_jet& b) {
    return a.c[0] > b.c[0] ? a : b;
}

static tensor_dual_jet tensor_jet_at(const eshkol_tensor_t* tensor,
                                     int64_t index, const char* op_name) {
    if (!tensor || index < 0 || (uint64_t)index >= tensor->total_elements) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: tensor element index out of bounds",
                             op_name ? op_name : "tensor AD");
    }
    if (tensor->dtype == ESHKOL_TENSOR_DTYPE_DUAL) {
        const auto* elems = (const eshkol_tagged_value_t*)tensor->elements;
        return jet_from_tagged(elems[index], op_name);
    }
    double value = 0.0;
    std::memcpy(&value, tensor->elements + index, sizeof(value));
    return jet_zero(value);
}

static eshkol_tagged_value_t jet_to_tagged(arena_t* arena,
                                           const tensor_dual_jet& jet,
                                           const char* op_name) {
    void* storage = arena_allocate(arena, sizeof(tensor_dual_jet));
    if (!storage) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: failed to allocate forward dual result",
                             op_name ? op_name : "tensor AD");
    }
    std::memcpy(storage, &jet, sizeof(jet));
    eshkol_tagged_value_t result{};
    result.type = ESHKOL_VALUE_DUAL_NUMBER;
    result.flags = ESHKOL_VALUE_INEXACT_FLAG;
    result.data.ptr_val = (uint64_t)(uintptr_t)storage;
    return result;
}

static eshkol_tensor_t* dual_tensor_result(arena_t* arena,
                                           const eshkol_tensor_t* shape_like,
                                           uint64_t total,
                                           const char* op_name) {
    if (!arena || !shape_like || shape_like->num_dimensions == 0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: invalid tensor shape for forward dual result",
                             op_name ? op_name : "tensor AD");
    }
    auto* result = arena_allocate_tensor_with_header(arena);
    if (!result) return nullptr;
    const size_t dims_bytes = (size_t)shape_like->num_dimensions * sizeof(uint64_t);
    result->dimensions = (uint64_t*)arena_allocate(arena, dims_bytes);
    result->elements = (int64_t*)arena_allocate(
        arena, (size_t)total * sizeof(eshkol_tagged_value_t));
    if (!result->dimensions || !result->elements) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: failed to allocate forward dual tensor",
                             op_name ? op_name : "tensor AD");
    }
    std::memcpy(result->dimensions, shape_like->dimensions, dims_bytes);
    result->num_dimensions = shape_like->num_dimensions;
    result->total_elements = total;
    result->dtype = ESHKOL_TENSOR_DTYPE_DUAL;
    return result;
}

static tensor_dual_jet parameter_jet(const eshkol_tagged_value_t* source,
                                     int64_t index, const char* op_name) {
    if (!source) return jet_zero();
    const uint8_t base = (uint8_t)(source->type & 0x0F);
    if (base == ESHKOL_VALUE_HEAP_PTR && source->data.ptr_val) {
        void* ptr = (void*)(uintptr_t)source->data.ptr_val;
        const auto* header = ESHKOL_GET_HEADER(ptr);
        if (header && header->subtype == HEAP_SUBTYPE_TENSOR) {
            const auto* tensor = (const eshkol_tensor_t*)ptr;
            if (tensor->total_elements == 0) return jet_zero();
            return tensor_jet_at(tensor, index % (int64_t)tensor->total_elements,
                                 op_name);
        }
    }
    return jet_from_tagged(*source, op_name);
}

}  // namespace

extern "C" void eshkol_taylor_binary_tagged(arena_t* arena,
                                            const eshkol_tagged_value_t* left,
                                            const eshkol_tagged_value_t* right,
                                            int op, eshkol_tagged_value_t* result);

/* The full sum of a jet tensor (ADR-0020 amendment 2). Its slots are tagged
 * values: numbers, first-order dual jets, or Taylor towers -- a classic tower
 * or a nested level carrier (ADR-0027). The sum is the language's own `+`
 * folded over the slots: a tower operand goes through the one generic Taylor
 * entry, eshkol_taylor_binary_tagged, which keeps every coefficient whole and
 * exact while its inputs are; two jets or a jet and a number use the jet sum.
 * The fold starts from the first slot, not from 0.0, so an all-exact tower
 * sum is not made inexact by its seed. */
extern "C" void eshkol_jet_tensor_sum(arena_t* arena, const eshkol_tensor_t* tensor,
                                      eshkol_tagged_value_t* out) {
    if (!out) return;
    if (!tensor || tensor->total_elements == 0 || !tensor->elements) {
        // The empty sum is the ring's zero: exact 0 for an exact tensor.
        *out = (tensor && tensor->dtype == ESHKOL_TENSOR_DTYPE_EXACT)
                   ? eshkol_make_int64(0, true) : eshkol_make_double(0.0);
        return;
    }
    const auto* slots = reinterpret_cast<const eshkol_tagged_value_t*>(tensor->elements);
    eshkol_tagged_value_t acc = slots[0];
    for (uint64_t i = 1; i < tensor->total_elements; ++i) {
        const eshkol_tagged_value_t& e = slots[i];
        if (eshkol_is_taylor_tagged(&acc) || eshkol_is_taylor_tagged(&e)) {
            eshkol_tagged_value_t next{};
            eshkol_taylor_binary_tagged(arena, &acc, &e, /*add=*/0, &next);
            acc = next;
        } else if ((acc.type & 0x0F) == ESHKOL_VALUE_DUAL_NUMBER ||
                   (e.type & 0x0F) == ESHKOL_VALUE_DUAL_NUMBER) {
            acc = jet_to_tagged(arena, jet_add(jet_from_tagged(acc, "tensor-sum"),
                                               jet_from_tagged(e, "tensor-sum")),
                                "tensor-sum");
        } else {
            // Two plain numbers: the language's own `+`, which keeps an exact
            // sum exact (an exact tensor, ADR-0058) and follows contagion.
            eshkol_tagged_value_t next{};
            eshkol_taylor_binary_tagged(arena, &acc, &e, /*add=*/0, &next);
            acc = next;
        }
    }
    *out = acc;
}

extern "C" int64_t eshkol_broadcast_source_index(
    int64_t flat, const int64_t* out_dims, int64_t out_ndim,
    const int64_t* src_dims, int64_t src_ndim);
extern "C" void eshkol_shape_error(const char* proc_name,
                                   const int64_t* a_dims, int64_t a_ndim,
                                   const int64_t* b_dims, int64_t b_ndim);
extern "C" void eshkol_enforce_tensor_elements(int64_t num_elements);
extern "C" int eshkol_ad_node_probe(const arena_t* arena, uint64_t bits, int32_t expect_type);

/* A forward-mode jet cannot be carried through a reverse-mode tape value: the
 * reverse sweep accumulates f64 adjoints, so the jet's derivative would be
 * dropped. One refusal, raised wherever the jet rule meets such an operand. */
[[noreturn]] static void refuse_jet_meets_reverse(const char* name) {
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
        "%s: a forward-mode derivative cannot pass through a reverse-mode tensor "
        "value (a nested derivative over a gradient through this operation has no "
        "rule); differentiate the outer level with gradient or restructure the "
        "computation", name);
    std::abort();
}

/* One element of either tensor layout as a tagged number: a jet tensor's slot
 * is already tagged; every other dtype stores f64 bit patterns. A slot holding
 * a live reverse-mode node (a scalarised tensor recorded on the tape) is
 * refused rather than read as a number. */
static eshkol_tagged_value_t tensor_slot_tagged(const eshkol_tensor_t* t, int64_t index,
                                                const arena_t* arena, const char* name) {
    if (eshkol_tensor_dtype_is_tagged(t->dtype)) {
        return reinterpret_cast<const eshkol_tagged_value_t*>(t->elements)[index];
    }
    uint64_t bits = 0;
    std::memcpy(&bits, t->elements + index, sizeof(bits));
    if (eshkol_ad_node_probe(arena, bits, -1)) refuse_jet_meets_reverse(name);
    eshkol_tagged_value_t v{};
    v.type = ESHKOL_VALUE_DOUBLE;
    v.flags = ESHKOL_VALUE_INEXACT_FLAG;
    std::memcpy(&v.data.double_val, &bits, sizeof(double));
    return v;
}

extern "C" int32_t eshkol_tensor_real_to_double(const eshkol_tagged_value_t* value,
                                                 double* out);
extern "C" double eshkol_tensor_reduce_precision_value(double value, int64_t dtype);

/* The representation of a tagged-kernel result (ADR-0058), decided from the
 * operand dtypes by R7RS contagion, never by inspecting the values:
 *   - a jet operand makes a jet tensor (the derivative is carried);
 *   - two exact operands make an exact tensor (every slot an exact rational,
 *     since the generic exact ring is closed under + - * and nonzero /);
 *   - an exact operand meeting a numeric (inexact) tensor makes a numeric
 *     tensor of the inexact operand's dtype: each slot is the inexact result
 *     the scalar operator gave, stored as that dtype stores a real.
 * `result` was built with tagged slots; the third case re-encodes it densely. */
static eshkol_tensor_t* finish_tagged_result(arena_t* arena, eshkol_tensor_t* result,
                                             uint64_t a_dtype, uint64_t b_dtype) {
    if (!result) return result;
    if (a_dtype == ESHKOL_TENSOR_DTYPE_DUAL || b_dtype == ESHKOL_TENSOR_DTYPE_DUAL) {
        result->dtype = ESHKOL_TENSOR_DTYPE_DUAL;
        return result;
    }
    if (a_dtype == ESHKOL_TENSOR_DTYPE_EXACT && b_dtype == ESHKOL_TENSOR_DTYPE_EXACT) {
        result->dtype = ESHKOL_TENSOR_DTYPE_EXACT;
        return result;
    }
    const uint64_t numeric = a_dtype == ESHKOL_TENSOR_DTYPE_EXACT ? b_dtype : a_dtype;
    const uint64_t n = result->total_elements;
    const auto* slots = reinterpret_cast<const eshkol_tagged_value_t*>(result->elements);
    auto* dense = static_cast<double*>(arena_allocate(arena, (size_t)(n ? n : 1) * sizeof(double)));
    if (!dense) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "tensor arithmetic: out of memory");
        return nullptr;
    }
    for (uint64_t i = 0; i < n; ++i) {
        double value = 0.0;
        eshkol_tensor_real_to_double(&slots[i], &value);
        dense[i] = eshkol_tensor_reduce_precision_value(value, (int64_t)numeric);
    }
    result->elements = reinterpret_cast<int64_t*>(dense);
    result->dtype = numeric;
    return result;
}

/* Elementwise binary arithmetic over jet tensors (ADR-0020 amendment 2).
 *
 * The forward-mode rule for tensor-add/-sub/-mul/-div: when either operand is
 * a jet tensor, every output slot is the language's own scalar operator
 * applied to the two (broadcast) operand slots. The scalar operator is
 * eshkol_taylor_binary_tagged, the one generic entry that already carries
 * first-order 8-jets (with the mixed e1e2 and seed-derivative coefficients),
 * Taylor towers and nested level carriers; a plain f64 operand is read as a
 * constant. Shapes broadcast exactly as the numeric kernel's do (one
 * authority, eshkol_tensor_broadcast_shape), and a pair that cannot broadcast
 * raises the same located shape error. The result is a jet tensor.
 *
 * `op` is a binary op-code from taylor_recurrences.def. `reverse_operand` is
 * nonzero when the caller already knows an operand is a dense reverse-mode
 * node; that pairing, like a scalarised reverse operand found in a slot, is
 * refused by name. */
extern "C" eshkol_tensor_t* eshkol_jet_tensor_binary(arena_t* arena,
                                                     const eshkol_tensor_t* a,
                                                     const eshkol_tensor_t* b,
                                                     int32_t op,
                                                     int32_t reverse_operand,
                                                     const char* op_name) {
    if (!arena) arena = get_global_arena();
    const char* name = op_name ? op_name : "tensor arithmetic";
    if (reverse_operand) refuse_jet_meets_reverse(name);
    if (!a || !b) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "%s: missing tensor operand", name);
        return nullptr;
    }
    const auto* a_dims = reinterpret_cast<const int64_t*>(a->dimensions);
    const auto* b_dims = reinterpret_cast<const int64_t*>(b->dimensions);
    const int64_t a_ndim = (int64_t)a->num_dimensions;
    const int64_t b_ndim = (int64_t)b->num_dimensions;
    int64_t out_dims[16];
    int64_t out_ndim = 0, out_total = 0;
    if (!eshkol_tensor_broadcast_shape(a_dims, a_ndim, b_dims, b_ndim,
                                       out_dims, &out_ndim, &out_total)) {
        eshkol_shape_error(name, a_dims, a_ndim, b_dims, b_ndim);
        return nullptr;
    }
    eshkol_enforce_tensor_elements(out_total);

    auto* result = arena_allocate_tensor_with_header(arena);
    if (!result) return nullptr;
    result->dimensions = (uint64_t*)arena_allocate(arena, (size_t)out_ndim * sizeof(uint64_t));
    result->elements = (int64_t*)arena_allocate(
        arena, (size_t)(out_total ? out_total : 1) * sizeof(eshkol_tagged_value_t));
    if (!result->dimensions || !result->elements) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: failed to allocate forward dual tensor", name);
        return nullptr;
    }
    std::memcpy(result->dimensions, out_dims, (size_t)out_ndim * sizeof(uint64_t));
    result->num_dimensions = (uint64_t)out_ndim;
    result->total_elements = (uint64_t)out_total;
    result->dtype = ESHKOL_TENSOR_DTYPE_DUAL;

    auto* out = reinterpret_cast<eshkol_tagged_value_t*>(result->elements);
    for (int64_t i = 0; i < out_total; ++i) {
        const int64_t ia = eshkol_broadcast_source_index(i, out_dims, out_ndim, a_dims, a_ndim);
        const int64_t ib = eshkol_broadcast_source_index(i, out_dims, out_ndim, b_dims, b_ndim);
        if (ia < 0 || ib < 0) {
            eshkol_shape_error(name, a_dims, a_ndim, b_dims, b_ndim);
            return nullptr;
        }
        const eshkol_tagged_value_t x = tensor_slot_tagged(a, ia, arena, name);
        const eshkol_tagged_value_t y = tensor_slot_tagged(b, ib, arena, name);
        eshkol_taylor_binary_tagged(arena, &x, &y, op, &out[i]);
    }
    return finish_tagged_result(arena, result, a->dtype, b->dtype);
}

static bool tensor_product_checked(int64_t a, int64_t b, int64_t* out);

/* Matmul over jet tensors: the forward-mode rule codegenMatmul dispatches to
 * when either operand is a jet tensor. C[i,j] = sum_k A[i,k]*B[k,j], every
 * product and sum taken by eshkol_taylor_binary_tagged (the same scalar ring
 * as eshkol_jet_tensor_binary), so the mixed second-order jet coefficient and
 * any Taylor tower pass through whole. The sum folds from the first product,
 * as eshkol_jet_tensor_sum does. Requires 2-D operands with matching inner
 * dimension; a dense reverse-mode operand (`reverse_operand`) or a scalarised
 * one found in a slot is refused by name. */
extern "C" eshkol_tensor_t* eshkol_jet_tensor_matmul(arena_t* arena,
                                                     const eshkol_tensor_t* a,
                                                     const eshkol_tensor_t* b,
                                                     int32_t reverse_operand,
                                                     const char* op_name) {
    if (!arena) arena = get_global_arena();
    const char* name = op_name ? op_name : "matmul";
    if (reverse_operand) refuse_jet_meets_reverse(name);
    /* PEP 465 promotion, as the numeric kernel applies it: a 1-D left operand
     * is a row [1,K] and a 1-D right operand a column [K,1]; the promoted
     * axis is dropped from the result. */
    const bool a_vec = a && a->num_dimensions == 1;
    const bool b_vec = b && b->num_dimensions == 1;
    if (!a || !b || (a->num_dimensions != 2 && !a_vec) ||
        (b->num_dimensions != 2 && !b_vec) ||
        (a_vec ? a->dimensions[0] : a->dimensions[1]) != b->dimensions[0]) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: matmul of tagged tensors requires 1-D or 2-D operands "
                             "with A.cols == B.rows", name);
        return nullptr;
    }
    static const int op_mul = eshkol_taylor_binary_opcode("*");
    static const int op_add = eshkol_taylor_binary_opcode("+");
    const int64_t M = a_vec ? 1 : (int64_t)a->dimensions[0];
    const int64_t K = a_vec ? (int64_t)a->dimensions[0] : (int64_t)a->dimensions[1];
    const int64_t N = b_vec ? 1 : (int64_t)b->dimensions[1];
    const bool exact_ring = a->dtype == ESHKOL_TENSOR_DTYPE_EXACT &&
                            b->dtype == ESHKOL_TENSOR_DTYPE_EXACT;
    int64_t total = 0;
    if (!tensor_product_checked(M, N, &total)) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "%s: result shape overflows", name);
        return nullptr;
    }
    eshkol_enforce_tensor_elements(total);

    auto* result = arena_allocate_tensor_with_header(arena);
    if (!result) return nullptr;
    result->dimensions = (uint64_t*)arena_allocate(arena, 2 * sizeof(uint64_t));
    result->elements = (int64_t*)arena_allocate(
        arena, (size_t)(total ? total : 1) * sizeof(eshkol_tagged_value_t));
    if (!result->dimensions || !result->elements) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "%s: failed to allocate forward dual tensor", name);
        return nullptr;
    }
    if (a_vec && b_vec) {
        result->num_dimensions = 1;
        result->dimensions[0] = 1;
    } else if (a_vec || b_vec) {
        result->num_dimensions = 1;
        result->dimensions[0] = (uint64_t)(a_vec ? N : M);
    } else {
        result->dimensions[0] = (uint64_t)M;
        result->dimensions[1] = (uint64_t)N;
        result->num_dimensions = 2;
    }
    result->total_elements = (uint64_t)total;
    result->dtype = ESHKOL_TENSOR_DTYPE_DUAL;

    auto* out = reinterpret_cast<eshkol_tagged_value_t*>(result->elements);
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            // The empty sum is the ring's zero: exact 0 over the exact ring.
            eshkol_tagged_value_t acc = exact_ring ? eshkol_make_int64(0, true)
                                                   : eshkol_make_double(0.0);
            for (int64_t k = 0; k < K; ++k) {
                const eshkol_tagged_value_t x = tensor_slot_tagged(a, i * K + k, arena, name);
                const eshkol_tagged_value_t y = tensor_slot_tagged(b, k * N + j, arena, name);
                eshkol_tagged_value_t prod{};
                eshkol_taylor_binary_tagged(arena, &x, &y, op_mul, &prod);
                if (k == 0) {
                    acc = prod;
                } else {
                    eshkol_tagged_value_t next{};
                    eshkol_taylor_binary_tagged(arena, &acc, &prod, op_add, &next);
                    acc = next;
                }
            }
            out[i * N + j] = acc;
        }
    }
    return finish_tagged_result(arena, result, a->dtype, b->dtype);
}

/* The tensor a tagged value names, or nullptr (HEAP_PTR + TENSOR subtype). */
static eshkol_tensor_t* tagged_tensor_or_null(const eshkol_tagged_value_t* v) {
    if (!v || (uint8_t)(v->type & 0x0F) != ESHKOL_VALUE_HEAP_PTR || !v->data.ptr_val)
        return nullptr;
    void* ptr = (void*)(uintptr_t)v->data.ptr_val;
    const eshkol_object_header_active_t* header = ESHKOL_GET_HEADER(ptr);
    if (!header || header->subtype != HEAP_SUBTYPE_TENSOR) return nullptr;
    return static_cast<eshkol_tensor_t*>(ptr);
}

/* A gradient has the shape of the point it is taken at: (gradient f W) for a
 * (3 4) tensor W is a (3 4) tensor, so it combines elementwise with W (the
 * update W - lr*grad). The gradient kernels accumulate the partials in
 * row-major order over the point's elements; this gives that buffer the
 * point's shape. The result is a fresh descriptor over the same elements, so
 * no other holder of the gradient buffer sees its shape change. Points of
 * rank 1, scalars, Scheme vectors and lists, and any result that is not a
 * rank-1 tensor of the point's size, are returned unchanged. */
extern "C" void eshkol_gradient_in_point_shape(arena_t* arena,
                                               const eshkol_tagged_value_t* result,
                                               const eshkol_tagged_value_t* point,
                                               eshkol_tagged_value_t* out) {
    if (!out) return;
    if (!result) return;
    *out = *result;
    const eshkol_tensor_t* pt = tagged_tensor_or_null(point);
    const eshkol_tensor_t* gt = tagged_tensor_or_null(result);
    if (!pt || !gt || pt->num_dimensions <= 1 || gt->num_dimensions != 1 ||
        gt->total_elements != pt->total_elements || !pt->dimensions)
        return;
    if (!arena) arena = get_global_arena();
    auto* shaped = arena_allocate_tensor_with_header(arena);
    if (!shaped) {
        eshkol_raise_allocation_failure("gradient shape descriptor", 0);
    }
    const size_t dims_bytes = (size_t)pt->num_dimensions * sizeof(uint64_t);
    shaped->dimensions = (uint64_t*)arena_allocate(arena, dims_bytes);
    if (!shaped->dimensions) {
        eshkol_raise_allocation_failure("gradient shape dimensions", dims_bytes);
    }
    std::memcpy(shaped->dimensions, pt->dimensions, dims_bytes);
    shaped->num_dimensions = pt->num_dimensions;
    shaped->elements = gt->elements;
    shaped->total_elements = gt->total_elements;
    shaped->dtype = gt->dtype;
    out->data.ptr_val = (uint64_t)(uintptr_t)shaped;
}

extern "C" eshkol_tensor_t* eshkol_tensor_layer_norm_dual(
    const eshkol_tensor_t* input,
    const eshkol_tagged_value_t* gamma,
    const eshkol_tagged_value_t* beta,
    double epsilon) {
    if (!input || input->num_dimensions < 1 || input->total_elements == 0 ||
        input->dimensions[input->num_dimensions - 1] == 0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "layer-norm: invalid shape for forward dual input");
    }
    arena_t* arena = get_global_arena();
    const int64_t width = (int64_t)input->dimensions[input->num_dimensions - 1];
    const int64_t groups = (int64_t)(input->total_elements / (uint64_t)width);
    auto* result = dual_tensor_result(arena, input, input->total_elements,
                                       "layer-norm");
    auto* out = (eshkol_tagged_value_t*)result->elements;
    const tensor_dual_jet eps = jet_zero(epsilon);
    const tensor_dual_jet one = jet_zero(1.0);
    for (int64_t group = 0; group < groups; ++group) {
        tensor_dual_jet mean = jet_zero();
        for (int64_t i = 0; i < width; ++i)
            mean = jet_add(mean, tensor_jet_at(input, group * width + i,
                                               "layer-norm"));
        mean = jet_div(mean, jet_zero((double)width), "layer-norm");

        tensor_dual_jet variance = jet_zero();
        for (int64_t i = 0; i < width; ++i) {
            const auto centered = jet_sub(
                tensor_jet_at(input, group * width + i, "layer-norm"), mean);
            variance = jet_add(variance, jet_mul(centered, centered));
        }
        variance = jet_div(variance, jet_zero((double)width), "layer-norm");
        const auto stddev = jet_unary_sqrt(jet_add(variance, eps), "layer-norm");

        for (int64_t i = 0; i < width; ++i) {
            const int64_t index = group * width + i;
            const auto centered = jet_sub(tensor_jet_at(input, index,
                                                        "layer-norm"), mean);
            auto normalized = jet_div(centered, stddev, "layer-norm");
            normalized = jet_mul(normalized, parameter_jet(gamma, i,
                                                            "layer-norm gamma"));
            normalized = jet_add(normalized, parameter_jet(beta, i,
                                                           "layer-norm beta"));
            out[index] = jet_to_tagged(arena, normalized, "layer-norm");
        }
    }
    (void)one;
    return result;
}

extern "C" eshkol_tensor_t* eshkol_tensor_scaled_dot_attention_dual(
    const eshkol_tensor_t* q,
    const eshkol_tensor_t* k,
    const eshkol_tensor_t* v,
    const eshkol_tensor_t* mask) {
    if (!q || !k || !v || (q->num_dimensions != 2 && q->num_dimensions != 3) ||
        k->num_dimensions != q->num_dimensions ||
        v->num_dimensions != q->num_dimensions) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "scaled-dot-attention: forward dual inputs must have matching rank 2 or rank 3 tensors");
    }
    const bool batched = q->num_dimensions == 3;
    const int64_t batch = batched ? (int64_t)q->dimensions[0] : 1;
    const int64_t seq_q = (int64_t)q->dimensions[batched ? 1 : 0];
    const int64_t seq_k = (int64_t)k->dimensions[batched ? 1 : 0];
    const int64_t d_k = (int64_t)q->dimensions[batched ? 2 : 1];
    const int64_t k_d = (int64_t)k->dimensions[batched ? 2 : 1];
    const int64_t d_v = (int64_t)v->dimensions[batched ? 2 : 1];
    const int64_t v_seq = (int64_t)v->dimensions[batched ? 1 : 0];
    if (d_k <= 0 || k_d != d_k || v_seq != seq_k || d_v <= 0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "scaled-dot-attention: incompatible Q/K/V dimensions for forward dual input");
    }
    bool padding_mask = mask && mask->num_dimensions == 3;
    if (mask && !((padding_mask && mask->dimensions[0] == (uint64_t)batch &&
                    mask->dimensions[1] == 1 && mask->dimensions[2] == (uint64_t)seq_k) ||
                   (mask->num_dimensions == 2 && mask->dimensions[0] == (uint64_t)seq_q &&
                    mask->dimensions[1] == (uint64_t)seq_k))) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "scaled-dot-attention: mask shape must match Q and K");
    }
    arena_t* arena = get_global_arena();
    auto* result = dual_tensor_result(arena, v,
        (uint64_t)batch * (uint64_t)seq_q * (uint64_t)d_v,
        "scaled-dot-attention");
    auto* out = (eshkol_tagged_value_t*)result->elements;
    const size_t score_count = (size_t)batch * (size_t)seq_q * (size_t)seq_k;
    auto* scores = (tensor_dual_jet*)arena_allocate(
        arena, score_count * sizeof(tensor_dual_jet));
    if (!scores) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "scaled-dot-attention: failed to allocate forward dual scores");
    }
    const tensor_dual_jet scale = jet_zero(std::sqrt((double)d_k));
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t i = 0; i < seq_q; ++i) {
            for (int64_t j = 0; j < seq_k; ++j) {
                tensor_dual_jet score = jet_zero();
                for (int64_t x = 0; x < d_k; ++x) {
                    const int64_t q_index = batched
                        ? b * seq_q * d_k + i * d_k + x : i * d_k + x;
                    const int64_t k_index = batched
                        ? b * seq_k * d_k + j * d_k + x : j * d_k + x;
                    score = jet_add(score, jet_mul(tensor_jet_at(q, q_index,
                        "scaled-dot-attention"), tensor_jet_at(k, k_index,
                        "scaled-dot-attention")));
                }
                score = jet_div(score, scale, "scaled-dot-attention");
                if (mask) {
                    const int64_t mask_index = (padding_mask ? b : i) * seq_k + j;
                    score = jet_add(score, tensor_jet_at(mask, mask_index,
                                                         "scaled-dot-attention"));
                }
                scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j] = score;
            }
            tensor_dual_jet max_score = scores[(size_t)b * seq_q * seq_k +
                                               (size_t)i * seq_k];
            for (int64_t j = 1; j < seq_k; ++j)
                max_score = jet_max(max_score,
                    scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j]);
            tensor_dual_jet exp_sum = jet_zero();
            for (int64_t j = 0; j < seq_k; ++j) {
                auto shifted = jet_sub(scores[(size_t)b * seq_q * seq_k +
                                               (size_t)i * seq_k + j], max_score);
                scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j] =
                    jet_unary_exp(shifted);
                exp_sum = jet_add(exp_sum,
                    scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j]);
            }
            for (int64_t j = 0; j < seq_k; ++j)
                scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j] =
                    jet_div(scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + j],
                            exp_sum, "scaled-dot-attention");
        }
        for (int64_t i = 0; i < seq_q; ++i) {
            for (int64_t j = 0; j < d_v; ++j) {
                tensor_dual_jet value = jet_zero();
                for (int64_t x = 0; x < seq_k; ++x) {
                    const int64_t v_index = batched
                        ? b * seq_k * d_v + x * d_v + j : x * d_v + j;
                    value = jet_add(value, jet_mul(
                        scores[(size_t)b * seq_q * seq_k + (size_t)i * seq_k + x],
                        tensor_jet_at(v, v_index, "scaled-dot-attention")));
                }
                const int64_t out_index = batched
                    ? b * seq_q * d_v + i * d_v + j : i * d_v + j;
                out[out_index] = jet_to_tagged(arena, value,
                                               "scaled-dot-attention");
            }
        }
    }
    return result;
}

// LU decomposition with partial pivoting (in-place).
// A is n x n row-major, piv[i] stores the row swapped with row i.
// Returns the sign of the permutation (+1 or -1), or 0 if singular.
extern "C" int64_t eshkol_lu_decompose(double* A, int64_t* piv, int64_t n) {
    int64_t sign = 1;
    for (int64_t i = 0; i < n; i++) piv[i] = i;

    for (int64_t k = 0; k < n; k++) {
        double max_val = 0.0;
        int64_t max_row = k;
        for (int64_t i = k; i < n; i++) {
            double v = std::fabs(A[i * n + k]);
            if (v > max_val) {
                max_val = v;
                max_row = i;
            }
        }
        if (max_val < 1e-15) return 0;

        if (max_row != k) {
            sign = -sign;
            int64_t tmp_piv = piv[k];
            piv[k] = piv[max_row];
            piv[max_row] = tmp_piv;
            for (int64_t j = 0; j < n; j++) {
                double tmp = A[k * n + j];
                A[k * n + j] = A[max_row * n + j];
                A[max_row * n + j] = tmp;
            }
        }

        double pivot = A[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            double factor = A[i * n + k] / pivot;
            A[i * n + k] = factor;
            for (int64_t j = k + 1; j < n; j++) {
                A[i * n + j] -= factor * A[k * n + j];
            }
        }
    }
    return sign;
}

/**
 * @brief Computes a matrix determinant from its LU decomposition.
 *
 * Multiplies the diagonal entries of the LU factor (as produced by
 * eshkol_lu_decompose()) together with the permutation `sign` (+1 or -1)
 * that pivoting introduced, since det(A) = sign * det(L) * det(U) and L has
 * unit diagonal.
 *
 * @param LU   n x n row-major combined L/U factors from eshkol_lu_decompose().
 * @param n    Matrix dimension.
 * @param sign Permutation sign from eshkol_lu_decompose() (+1, -1, or 0 for singular).
 * @return     The determinant of the original matrix.
 */
extern "C" double eshkol_det_from_lu(const double* LU, int64_t n, int64_t sign) {
    double det = (double)sign;
    for (int64_t i = 0; i < n; i++) {
        det *= LU[i * n + i];
    }
    return det;
}

// Solve Ax=b using LU decomposition. b is overwritten with x.
extern "C" void eshkol_lu_solve(const double* LU, const int64_t* piv, double* b, int64_t n) {
    double* pb = (double*)std::malloc((size_t)n * sizeof(double));
    if (!pb) return;
    for (int64_t i = 0; i < n; i++) pb[i] = b[piv[i]];

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++) {
            pb[i] -= LU[i * n + j] * pb[j];
        }
    }

    for (int64_t i = n - 1; i >= 0; i--) {
        for (int64_t j = i + 1; j < n; j++) {
            pb[i] -= LU[i * n + j] * pb[j];
        }
        pb[i] /= LU[i * n + i];
    }

    std::memcpy(b, pb, (size_t)n * sizeof(double));
    std::free(pb);
}

/**
 * @brief Computes the inverse of a matrix from its LU decomposition.
 *
 * For each column of the identity matrix, solves `LU x = e_col` via
 * eshkol_lu_solve() and stores the resulting column of the inverse into
 * `inv`. Requires n solves total (one per column) and heap-allocates a
 * scratch right-hand-side vector per column.
 *
 * @param LU  n x n row-major combined L/U factors from eshkol_lu_decompose().
 * @param piv Pivot/permutation array from eshkol_lu_decompose().
 * @param inv Output n x n row-major inverse matrix (caller-allocated).
 * @param n   Matrix dimension.
 */
extern "C" void eshkol_lu_inverse(const double* LU, const int64_t* piv, double* inv, int64_t n) {
    for (int64_t col = 0; col < n; col++) {
        double* b = (double*)std::malloc((size_t)n * sizeof(double));
        if (!b) return;
        std::memset(b, 0, (size_t)n * sizeof(double));
        b[col] = 1.0;

        eshkol_lu_solve(LU, piv, b, n);

        for (int64_t row = 0; row < n; row++) {
            inv[row * n + col] = b[row];
        }
        std::free(b);
    }
}

/**
 * @brief Computes the Cholesky decomposition A = L L^T of a symmetric positive-definite matrix.
 *
 * Fills the lower-triangular factor `L` (row-major) column-by-column using
 * the standard Cholesky-Banachiewicz recurrence. Bails out if a diagonal
 * pivot is non-positive, which indicates `A` is not positive-definite.
 *
 * @param A n x n row-major symmetric input matrix.
 * @param L Output n x n row-major lower-triangular factor (caller-allocated).
 * @param n Matrix dimension.
 * @return  0 on success, -1 if `A` is not positive-definite.
 */
extern "C" int64_t eshkol_cholesky(const double* A, double* L, int64_t n) {
    std::memset(L, 0, (size_t)n * (size_t)n * sizeof(double));

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double sum = 0.0;
            if (j == i) {
                for (int64_t k = 0; k < j; k++) {
                    sum += L[j * n + k] * L[j * n + k];
                }
                double val = A[j * n + j] - sum;
                if (val <= 0.0) return -1;
                L[j * n + j] = std::sqrt(val);
            } else {
                for (int64_t k = 0; k < j; k++) {
                    sum += L[i * n + k] * L[j * n + k];
                }
                L[i * n + j] = (A[i * n + j] - sum) / L[j * n + j];
            }
        }
    }
    return 0;
}

/**
 * @brief Computes the QR decomposition A = Q R of an m x n matrix via Householder reflections.
 *
 * Copies `A` into `R` and starts `Q` as the m x m identity, then for each of
 * the first min(m,n) columns builds a Householder reflector that zeroes the
 * sub-diagonal entries of that column of `R`, applying the same reflection
 * to `R` (from the left) and accumulating it into `Q` (from the right) so
 * that `Q` ends up orthogonal and `R` upper-triangular.
 *
 * @param A m x n row-major input matrix.
 * @param Q Output m x m row-major orthogonal factor (caller-allocated).
 * @param R Output m x n row-major upper-triangular factor (caller-allocated).
 * @param m Number of rows.
 * @param n Number of columns.
 */
extern "C" void eshkol_qr_decompose(const double* A, double* Q, double* R, int64_t m, int64_t n) {
    std::memcpy(R, A, (size_t)m * (size_t)n * sizeof(double));

    std::memset(Q, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) Q[i * m + i] = 1.0;

    int64_t min_mn = (m < n) ? m : n;

    for (int64_t k = 0; k < min_mn; k++) {
        double* v = (double*)std::malloc((size_t)m * sizeof(double));
        if (!v) return;
        std::memset(v, 0, (size_t)m * sizeof(double));

        double norm_sq = 0.0;
        for (int64_t i = k; i < m; i++) {
            v[i] = R[i * n + k];
            norm_sq += v[i] * v[i];
        }
        double norm = std::sqrt(norm_sq);
        if (norm < 1e-15) {
            std::free(v);
            continue;
        }

        double sign = (v[k] >= 0.0) ? 1.0 : -1.0;
        v[k] += sign * norm;

        double v_norm_sq = 0.0;
        for (int64_t i = k; i < m; i++) v_norm_sq += v[i] * v[i];
        if (v_norm_sq < 1e-30) {
            std::free(v);
            continue;
        }

        double scale = 2.0 / v_norm_sq;

        for (int64_t j = k; j < n; j++) {
            double dot = 0.0;
            for (int64_t i = k; i < m; i++) dot += v[i] * R[i * n + j];
            for (int64_t i = k; i < m; i++) R[i * n + j] -= scale * v[i] * dot;
        }

        for (int64_t i = 0; i < m; i++) {
            double dot = 0.0;
            for (int64_t j2 = k; j2 < m; j2++) dot += Q[i * m + j2] * v[j2];
            for (int64_t j2 = k; j2 < m; j2++) Q[i * m + j2] -= scale * dot * v[j2];
        }

        std::free(v);
    }
}

/**
 * @brief Computes the singular value decomposition A = U * diag(S) * V^T via one-sided Jacobi rotations.
 *
 * Iteratively applies Jacobi (Givens) rotations to pairs of columns of a
 * working copy of `A` to drive its columns toward orthogonality while
 * accumulating the same rotations into `V`; after convergence (or
 * `max_sweeps` sweeps) the singular values are the column norms of the
 * rotated matrix and `U` is that matrix with columns normalized. Singular
 * values (and the corresponding columns of `U`/`V`) are then sorted into
 * descending order.
 *
 * @param A m x n row-major input matrix.
 * @param m Number of rows.
 * @param n Number of columns.
 * @param U Output m x k row-major left singular vectors (k = min(m,n)), caller-allocated.
 * @param S Output length-k singular values, descending, caller-allocated.
 * @param V Output n x n row-major right singular vectors, caller-allocated.
 */
extern "C" void eshkol_tensor_svd(
    const double* A, int64_t m, int64_t n,
    double* U, double* S, double* V)
{
    int64_t k = (m < n) ? m : n;

    /* Store B and V transposed (column-major: col p is contiguous at p*m / p*n)
     * so Jacobi dot products, Givens rotations, and column norms stream with
     * unit stride while preserving the exact IEEE-754 evaluation order. */
    double* BT = (double*)std::malloc((size_t)m * (size_t)n * sizeof(double));
    double* VT = (double*)std::malloc((size_t)n * (size_t)n * sizeof(double));
    if (!BT || !VT) {
        std::free(BT);
        std::free(VT);
        return;
    }
    for (int64_t i = 0; i < m; i++) {
        const double* a_row = A + i * n;
        for (int64_t j = 0; j < n; j++) BT[j * m + i] = a_row[j];
    }

    std::memset(VT, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) VT[i * n + i] = 1.0;

    const double eps = 1e-15;
    const int max_sweeps = 100;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off_norm = 0.0;

        for (int64_t p = 0; p < n - 1; p++) {
            double* bp_col = BT + p * m;
            double* vp_col = VT + p * n;
            for (int64_t q = p + 1; q < n; q++) {
                double* bq_col = BT + q * m;
                double* vq_col = VT + q * n;
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (int64_t i = 0; i < m; i++) {
                    double bp = bp_col[i];
                    double bq = bq_col[i];
                    alpha += bp * bp;
                    beta  += bq * bq;
                    gamma += bp * bq;
                }

                off_norm += gamma * gamma;

                double threshold = eps * std::sqrt(alpha * beta);
                if (threshold < 1e-300) threshold = 1e-300;
                if (std::fabs(gamma) < threshold) continue;

                double zeta = (beta - alpha) / (2.0 * gamma);
                double t;
                if (zeta >= 0.0) {
                    t = 1.0 / (zeta + std::sqrt(zeta * zeta + 1.0));
                } else {
                    t = -1.0 / (-zeta + std::sqrt(zeta * zeta + 1.0));
                }
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                for (int64_t i = 0; i < m; i++) {
                    double bp = bp_col[i];
                    double bq = bq_col[i];
                    bp_col[i] = c * bp - s * bq;
                    bq_col[i] = s * bp + c * bq;
                }

                for (int64_t i = 0; i < n; i++) {
                    double vp = vp_col[i];
                    double vq = vq_col[i];
                    vp_col[i] = c * vp - s * vq;
                    vq_col[i] = s * vp + c * vq;
                }
            }
        }

        if (off_norm < eps * eps) break;
    }

    /* Compute norms of ALL n rotated columns and sort all n columns in
     * descending norm order BEFORE truncating to k = min(m, n), so wide
     * matrices (m < n) never drop nonzero singular vectors. */
    double* col_norms = (double*)std::malloc((size_t)n * sizeof(double));
    int64_t* col_order = (int64_t*)std::malloc((size_t)n * sizeof(int64_t));
    if (!col_norms || !col_order) {
        std::free(col_norms);
        std::free(col_order);
        std::free(BT);
        std::free(VT);
        return;
    }
    for (int64_t j = 0; j < n; j++) {
        const double* bj_col = BT + j * m;
        double norm = 0.0;
        for (int64_t i = 0; i < m; i++) {
            double v = bj_col[i];
            norm += v * v;
        }
        col_norms[j] = std::sqrt(norm);
        col_order[j] = j;
    }
    for (int64_t i = 0; i < n - 1; i++) {
        for (int64_t j = 0; j < n - 1 - i; j++) {
            if (col_norms[col_order[j]] < col_norms[col_order[j + 1]]) {
                int64_t tmp = col_order[j];
                col_order[j] = col_order[j + 1];
                col_order[j + 1] = tmp;
            }
        }
    }

    for (int64_t j = 0; j < n; j++) {
        const double* vj_col = VT + col_order[j] * n;
        for (int64_t i = 0; i < n; i++) V[i * n + j] = vj_col[i];
    }

    for (int64_t j = 0; j < k; j++) {
        int64_t src = col_order[j];
        const double* bj_col = BT + src * m;
        double norm = col_norms[src];
        S[j] = norm;

        if (norm > eps) {
            for (int64_t i = 0; i < m; i++) {
                U[i * k + j] = bj_col[i] / norm;
            }
        } else {
            for (int64_t i = 0; i < m; i++) {
                U[i * k + j] = 0.0;
            }
        }
    }

    std::free(col_norms);
    std::free(col_order);
    std::free(BT);
    std::free(VT);
}

/**
 * @brief Copies a source tensor's data into a destination buffer under NumPy-style broadcasting.
 *
 * Right-aligns `src_dims` against `dst_dims` (as in NumPy broadcasting
 * rules): a source dimension must equal the corresponding destination
 * dimension or be 1 (in which case it is stretched). Iterates every flat
 * index of the destination, maps it back to the corresponding (possibly
 * broadcast) source flat index using precomputed row-major strides, and
 * copies the value. Supports at most 16 dimensions per side.
 *
 * @param src_data  Source tensor's flat row-major element buffer.
 * @param src_dims  Source shape (length `src_ndim`).
 * @param src_ndim  Source rank.
 * @param dst_data  Destination flat row-major element buffer (caller-allocated,
 *                  sized to the product of `dst_dims`).
 * @param dst_dims  Destination shape (length `dst_ndim`).
 * @param dst_ndim  Destination rank.
 * @return          0 on success; -1 if a rank exceeds 16, a dimension is
 *                  negative, shapes are incompatible for broadcasting, or a
 *                  stride computation would overflow.
 */
extern "C" int64_t eshkol_broadcast_copy(
    const double* src_data, const int64_t* src_dims, int64_t src_ndim,
    double* dst_data, const int64_t* dst_dims, int64_t dst_ndim)
{
    int64_t dst_total = 1;
    for (int64_t d = 0; d < dst_ndim; d++) dst_total *= dst_dims[d];

    int64_t src_strides[16];
    if (src_ndim > 16) return -1;
    for (int64_t d = 0; d < src_ndim; d++) {
        if (src_dims[d] < 0) return -1;
    }
    if (src_ndim > 0) {
        src_strides[src_ndim - 1] = 1;
        for (int64_t d = src_ndim - 2; d >= 0; d--) {
            int64_t a = src_strides[d + 1];
            int64_t b = src_dims[d + 1];
            if (a > 0 && b > INT64_MAX / a) return -1;
            src_strides[d] = a * b;
        }
    }

    int64_t dst_strides[16];
    if (dst_ndim > 16) return -1;
    for (int64_t d = 0; d < dst_ndim; d++) {
        if (dst_dims[d] < 0) return -1;
    }
    if (dst_ndim > 0) {
        dst_strides[dst_ndim - 1] = 1;
        for (int64_t d = dst_ndim - 2; d >= 0; d--) {
            int64_t a = dst_strides[d + 1];
            int64_t b = dst_dims[d + 1];
            if (a > 0 && b > INT64_MAX / a) return -1;
            dst_strides[d] = a * b;
        }
    }

    int64_t offset = dst_ndim - src_ndim;
    for (int64_t d = 0; d < src_ndim; d++) {
        int64_t dd = d + offset;
        if (src_dims[d] != 1 && src_dims[d] != dst_dims[dd]) {
            return -1;
        }
    }

    for (int64_t flat = 0; flat < dst_total; flat++) {
        int64_t remaining = flat;
        int64_t src_flat = 0;

        for (int64_t d = 0; d < dst_ndim; d++) {
            int64_t idx = remaining / dst_strides[d];
            remaining %= dst_strides[d];

            int64_t src_d = d - offset;
            if (src_d >= 0 && src_d < src_ndim) {
                if (src_dims[src_d] != 1) {
                    src_flat += idx * src_strides[src_d];
                }
            }
        }

        dst_data[flat] = src_data[src_flat];
    }
    return 0;
}

/**
 * @brief Converts a Scheme cons-list of integers into a flat dims array.
 *
 * Walks `cons_ptr` as a chain of arena_tagged_cons_cell_t, appending each
 * car's int64 value to `dims_out` until the list ends (a cdr tagged
 * ESHKOL_VALUE_NULL or a null cdr pointer), `max_dims` entries have been
 * collected, or a non-integer element is encountered — in which case a type
 * error is raised via eshkol_type_error_with_operand() (tagged "reshape")
 * and the count collected so far is returned.
 *
 * @param cons_ptr  Head of the cons-list (as an arena_tagged_cons_cell_t*).
 * @param dims_out  Output array of length at least `max_dims`.
 * @param max_dims  Maximum number of dimensions to extract.
 * @return          Number of dimensions written to `dims_out`.
 */
/**
 * @brief Counts the dimensions in a Scheme cons-list shape without reading them.
 *
 * Codegen calls this first so it can size the dims array from the shape list
 * itself. Before it existed, `make-tensor` and `reshape` both allocated a
 * fixed 16-entry dims array and passed max_dims = 16 to
 * eshkol_cons_list_to_dims(), which silently dropped every dimension past the
 * sixteenth — a rank-19 reshape came back rank-16 with the wrong element
 * count instead of failing. Rank is now governed by the shape.
 *
 * @param cons_ptr Head of the cons-list (as an arena_tagged_cons_cell_t*).
 * @return         Number of cells in the list (0 for a null/empty list).
 */
extern "C" int64_t eshkol_cons_list_dim_count(const void* cons_ptr)
{
    int64_t count = 0;
    const arena_tagged_cons_cell_t* current =
        (const arena_tagged_cons_cell_t*)cons_ptr;
    while (current != NULL) {
        count++;
        uint8_t cdr_type = arena_tagged_cons_get_type(current, true);
        if (ESHKOL_GET_BASE_TYPE(cdr_type) == ESHKOL_VALUE_NULL) break;
        uint64_t cdr_ptr = arena_tagged_cons_get_ptr(current, true);
        if (cdr_ptr == 0) break;
        current = (const arena_tagged_cons_cell_t*)(uintptr_t)cdr_ptr;
    }
    return count;
}

/**
 * @brief Number of dimension entries a tensor-shaped shape argument carries,
 *        i.e. its element count. Companion to eshkol_cons_list_dim_count()
 *        for the `(reshape t other-tensor-shape)` form.
 */
extern "C" int64_t eshkol_tensor_dim_count(const void* tensor_ptr)
{
    const eshkol_tensor_t* t = (const eshkol_tensor_t*)tensor_ptr;
    return t ? (int64_t)t->total_elements : 0;
}

extern "C" int64_t eshkol_cons_list_to_dims(
    const void* cons_ptr, int64_t* dims_out, int64_t max_dims)
{
    int64_t count = 0;
    const arena_tagged_cons_cell_t* current =
        (const arena_tagged_cons_cell_t*)cons_ptr;

    while (current != NULL && count < max_dims) {
        if (current->car.type != ESHKOL_VALUE_INT64) {
            eshkol_type_error_with_operand("reshape", "integer dimension", &current->car);
            return count;
        }

        dims_out[count] = current->car.data.int_val;
        count++;

        uint8_t cdr_type = arena_tagged_cons_get_type(current, true);
        uint8_t cdr_base = ESHKOL_GET_BASE_TYPE(cdr_type);
        if (cdr_base == ESHKOL_VALUE_NULL) break;

        uint64_t cdr_ptr = arena_tagged_cons_get_ptr(current, true);
        if (cdr_ptr == 0) break;
        current = (const arena_tagged_cons_cell_t*)(uintptr_t)cdr_ptr;
    }

    return count;
}

/**
 * @brief Computes the total element count of a tensor shape.
 *
 * @param dims Array of dimension sizes.
 * @param ndim Number of dimensions.
 * @return     Product of all dimension sizes (1 if `ndim` is 0).
 */
extern "C" int64_t eshkol_compute_dims_total(
    const int64_t* dims, int64_t ndim)
{
    return eshkol_tensor_shape_total(dims, ndim);
}

/**
 * @brief Converts a runtime tensor whose elements encode dimension sizes into a flat dims array.
 *
 * Reads up to `max_dims` of the tensor's elements (capped by its
 * `total_elements`), reinterpreting each raw element slot's bit pattern as a
 * double (elements are stored as doubles even though the field type is
 * int64_t) and truncating it to an int64_t dimension size. Used where a
 * shape can be supplied as a tensor of values rather than a cons-list (see
 * eshkol_cons_list_to_dims()).
 *
 * @param tensor_ptr Tensor to read (as an eshkol_tensor_t*); returns 0 if null.
 * @param dims_out   Output array of length at least `max_dims`; returns 0 if null.
 * @param max_dims   Maximum number of dimensions to extract.
 * @return           Number of dimensions written to `dims_out`.
 */
extern "C" int64_t eshkol_tensor_to_dims(
    const void* tensor_ptr, int64_t* dims_out, int64_t max_dims)
{
    const eshkol_tensor_t* t = (const eshkol_tensor_t*)tensor_ptr;
    if (!t || !dims_out) return 0;
    int64_t count = (int64_t)t->total_elements;
    if (count > max_dims) count = max_dims;
    for (int64_t i = 0; i < count; i++) {
        double dval;
        std::memcpy(&dval, &t->elements[i], sizeof(double));
        if (!std::isfinite(dval) || dval < 0.0 ||
            dval >= std::ldexp(1.0, 63) || std::floor(dval) != dval) {
            eshkol_tagged_value_t invalid = {};
            invalid.type = ESHKOL_VALUE_DOUBLE;
            invalid.data.double_val = dval;
            eshkol_type_error_with_operand("reshape", "non-negative integer dimension", &invalid);
            return 0;
        }
        dims_out[i] = (int64_t)dval;
    }
    return count;
}

/**
 * @brief Checks whether two tensor shapes are identical.
 *
 * @param dims1 First shape.
 * @param ndim1 Rank of the first shape.
 * @param dims2 Second shape.
 * @param ndim2 Rank of the second shape.
 * @return      1 if both ranks and all dimension sizes match, 0 otherwise.
 */
extern "C" int64_t eshkol_shapes_equal(
    const int64_t* dims1, int64_t ndim1,
    const int64_t* dims2, int64_t ndim2)
{
    if (ndim1 != ndim2) return 0;
    for (int64_t i = 0; i < ndim1; i++) {
        if (dims1[i] != dims2[i]) return 0;
    }
    return 1;
}

/**
 * @brief Computes the NumPy-style broadcast result shape of two shapes.
 *
 * Right-aligns `a_dims` and `b_dims` and, for each aligned position, takes
 * the larger of the two sizes when one side is 1, or requires them to match
 * exactly otherwise. Result rank is the larger of the two input ranks and
 * must not exceed 16.
 *
 * @param a_dims   First shape.
 * @param a_ndim   Rank of the first shape.
 * @param b_dims   Second shape.
 * @param b_ndim   Rank of the second shape.
 * @param out_dims Output broadcast shape (length at least the result rank, max 16).
 * @return         Result rank, or -1 if the shapes are incompatible or the
 *                 result rank would exceed 16.
 */
static int64_t compute_broadcast_shape(
    const int64_t* a_dims, int64_t a_ndim,
    const int64_t* b_dims, int64_t b_ndim,
    int64_t* out_dims)
{
    int64_t out_ndim = 0;
    int64_t out_total = 0;
    if (!eshkol_tensor_broadcast_shape(a_dims, a_ndim, b_dims, b_ndim,
                                       out_dims, &out_ndim, &out_total) ||
        out_ndim > 16) return -1;
    return out_ndim;
}

static bool broadcast_total_checked(const int64_t* dims, int64_t ndim,
                                    int64_t* total_out) {
    int64_t total = eshkol_tensor_shape_total(dims, ndim);
    if (total < 0 || !total_out) return false;
    *total_out = total;
    return true;
}

static bool tensor_product_checked(int64_t a, int64_t b, int64_t* out) {
    const int64_t dims[] = {a, b};
    return broadcast_total_checked(dims, 2, out);
}

static bool tensor_product3_checked(int64_t a, int64_t b, int64_t c,
                                    int64_t* out) {
    int64_t ab;
    return tensor_product_checked(a, b, &ab) &&
           tensor_product_checked(ab, c, out);
}

extern "C" int64_t eshkol_matmul_shape_valid(int64_t M, int64_t K, int64_t N) {
    int64_t a_count, b_count, c_count;
    return tensor_product_checked(M, K, &a_count) &&
           tensor_product_checked(K, N, &b_count) &&
           tensor_product_checked(M, N, &c_count);
}

extern "C" int64_t eshkol_batch_matmul_shape_valid(
    int64_t batch, int64_t M, int64_t K, int64_t N) {
    int64_t a_count, b_count, c_count;
    return tensor_product3_checked(batch, M, K, &a_count) &&
           tensor_product3_checked(batch, K, N, &b_count) &&
           tensor_product3_checked(batch, M, N, &c_count);
}



/** @brief Map a flat broadcast-output index back to one source tensor index.
 *         Used by the legacy scalarising AD oracle as well as runtime tests. */
extern "C" int64_t eshkol_broadcast_source_index(
    int64_t flat, const int64_t* out_dims, int64_t out_ndim,
    const int64_t* src_dims, int64_t src_ndim)
{
    if (flat < 0 || out_ndim < 0 || src_ndim < 0 || out_ndim > 16 ||
        src_ndim > out_ndim || (out_ndim > 0 && !out_dims) ||
        (src_ndim > 0 && !src_dims)) return -1;
    int64_t src_strides[16] = {0};
    if (src_ndim > 0) {
        src_strides[src_ndim - 1] = 1;
        for (int64_t d = src_ndim - 2; d >= 0; --d) {
            if (src_dims[d + 1] <= 0 ||
                src_strides[d + 1] > INT64_MAX / src_dims[d + 1]) return -1;
            src_strides[d] = src_strides[d + 1] * src_dims[d + 1];
        }
    }
    int64_t source_index = 0;
    int64_t remaining = flat;
    for (int64_t out_i = out_ndim - 1; out_i >= 0; --out_i) {
        int64_t dim = out_dims[out_i];
        if (dim <= 0) return -1;
        int64_t coordinate = remaining % dim;
        remaining /= dim;
        int64_t src_i = out_i - (out_ndim - src_ndim);
        if (src_i >= 0 && src_dims[src_i] != 1)
            source_index += coordinate * src_strides[src_i];
    }
    return source_index;
}

/**
 * @brief Applies a broadcasting elementwise binary operation to two tensors.
 *
 * Computes the NumPy-style broadcast shape of `a` and `b` (via
 * compute_broadcast_shape()), writes it to `out_dims`/`out_ndim_out`/
 * `out_total_out`, then for every flat index of the result maps back to the
 * corresponding (possibly broadcast) input elements via precomputed
 * row-major strides and combines them with `op`.
 *
 * @param op            Operation selector: 0 = add, 1 = subtract, 2 = multiply,
 *                      3 = divide (IEEE 754 infinity or NaN for zero divisors);
 *                      any other value yields 0.0.
 * @param a_data        First operand's flat row-major elements.
 * @param a_dims        First operand's shape.
 * @param a_ndim        First operand's rank.
 * @param b_data        Second operand's flat row-major elements.
 * @param b_dims        Second operand's shape.
 * @param b_ndim        Second operand's rank.
 * @param out_data      Output flat row-major elements (allocated to the exact
 *                      preflighted broadcast total by generated callers).
 * @param out_dims      Output broadcast shape (caller-allocated, length >=
 *                      max(a_ndim, b_ndim)).
 * @param out_ndim_out  Output broadcast rank.
 * @param out_total_out Output total element count of the broadcast result.
 * @return              0 on success, -1 if the shapes cannot be broadcast together.
 */
/**
 * @brief Compute the broadcast result shape of two operands WITHOUT performing
 *        the operation, so a caller can allocate the exact output size.
 *
 * This exists because the output size of a broadcast is not derivable from the
 * operand sizes by any cheap formula: it is the product of the per-axis maxima,
 * which can be far larger than either operand and far smaller than their
 * product. A caller that guesses will either over-allocate wildly or, worse,
 * under-allocate and be overrun by eshkol_broadcast_elementwise_f64, which
 * writes exactly out_total elements.
 *
 * @param out_dims      Caller-allocated, at least 16 entries.
 * @param out_ndim_out  Result rank. Set to 0 on failure.
 * @param out_total_out Result element count. Set to 0 on failure.
 * @return              0 on success, -1 if the shapes cannot be broadcast
 *                      together or the result would exceed rank 16.
 *
 * On failure the two out-params are still written, with zeroes, so a caller
 * that forgets to check the return value reads a defined empty shape rather
 * than uninitialised memory.
 */
extern "C" int64_t eshkol_broadcast_shape_f64(
    const int64_t* a_dims, int64_t a_ndim,
    const int64_t* b_dims, int64_t b_ndim,
    int64_t* out_dims, int64_t* out_ndim_out, int64_t* out_total_out)
{
    *out_ndim_out = 0;
    *out_total_out = 0;

    int64_t bcast_dims[16];
    int64_t out_ndim = compute_broadcast_shape(a_dims, a_ndim, b_dims, b_ndim, bcast_dims);
    if (out_ndim < 0) return -1;

    int64_t out_total = 1;
    for (int64_t d = 0; d < out_ndim; d++) {
        // Refuse rather than wrap. A shape whose element count does not fit in
        // int64 cannot be allocated anyway, and a wrapped total would produce a
        // small allocation followed by a very large write.
        if (bcast_dims[d] != 0 && out_total > (INT64_MAX / bcast_dims[d])) return -1;
        out_total *= bcast_dims[d];
    }

    for (int64_t i = 0; i < out_ndim; i++) out_dims[i] = bcast_dims[i];
    *out_ndim_out = out_ndim;
    *out_total_out = out_total;
    return 0;
}

extern "C" int64_t eshkol_broadcast_elementwise_f64(
    int64_t op,
    const double* a_data, const int64_t* a_dims, int64_t a_ndim,
    const double* b_data, const int64_t* b_dims, int64_t b_ndim,
    double* out_data, int64_t* out_dims, int64_t* out_ndim_out,
    int64_t* out_total_out)
{
    int64_t bcast_dims[16];
    int64_t out_ndim = compute_broadcast_shape(a_dims, a_ndim, b_dims, b_ndim, bcast_dims);
    if (out_ndim < 0) return -1;

    for (int64_t i = 0; i < out_ndim; i++) out_dims[i] = bcast_dims[i];
    *out_ndim_out = out_ndim;

    int64_t out_total = eshkol_tensor_shape_total(bcast_dims, out_ndim);
    if (out_total < 0) return -1;
    *out_total_out = out_total;

    int64_t out_strides[16], a_strides[16], b_strides[16];
    if (out_ndim > 0) {
        out_strides[out_ndim - 1] = 1;
        for (int64_t d = out_ndim - 2; d >= 0; d--)
            out_strides[d] = out_strides[d + 1] * bcast_dims[d + 1];
    }
    if (a_ndim > 0) {
        a_strides[a_ndim - 1] = 1;
        for (int64_t d = a_ndim - 2; d >= 0; d--)
            a_strides[d] = a_strides[d + 1] * a_dims[d + 1];
    }
    if (b_ndim > 0) {
        b_strides[b_ndim - 1] = 1;
        for (int64_t d = b_ndim - 2; d >= 0; d--)
            b_strides[d] = b_strides[d + 1] * b_dims[d + 1];
    }

    int64_t a_offset = out_ndim - a_ndim;
    int64_t b_offset = out_ndim - b_ndim;

    for (int64_t flat = 0; flat < out_total; flat++) {
        int64_t remaining = flat;
        int64_t a_flat = 0, b_flat = 0;

        for (int64_t d = 0; d < out_ndim; d++) {
            int64_t idx = remaining / out_strides[d];
            remaining %= out_strides[d];

            int64_t ad = d - a_offset;
            if (ad >= 0 && ad < a_ndim && a_dims[ad] != 1)
                a_flat += idx * a_strides[ad];

            int64_t bd = d - b_offset;
            if (bd >= 0 && bd < b_ndim && b_dims[bd] != 1)
                b_flat += idx * b_strides[bd];
        }

        double a_val = a_data[a_flat];
        double b_val = b_data[b_flat];
        double result;

        switch (op) {
            case 0: result = a_val + b_val; break;
            case 1: result = a_val - b_val; break;
            case 2: result = a_val * b_val; break;
            case 3: result = a_val / b_val; break;
            default: result = 0.0; break;
        }

        out_data[flat] = result;
    }
    return 0;
}

/**
 * @brief Concatenates multiple tensors along one axis using precomputed strides.
 *
 * For each "outer" index (an iteration over the dimensions preceding the
 * concatenation axis) copies, in tensor order, a contiguous chunk of
 * `src_axis_dims[t] * stride_after` elements from each source tensor into
 * the next position of `result_data`. `stride_after` is the product of the
 * dimensions after the concatenation axis, so each chunk covers exactly one
 * source tensor's slice of the axis for that outer index.
 *
 * @param result_data   Output flat row-major buffer (caller-allocated to the
 *                      concatenated total size).
 * @param num_tensors   Number of source tensors being concatenated.
 * @param src_datas     Array of `num_tensors` pointers to each source's flat elements.
 * @param src_axis_dims Each source's size along the concatenation axis.
 * @param stride_after  Product of dimension sizes after the concatenation axis.
 * @param outer_count   Product of dimension sizes before the concatenation axis.
 */
extern "C" void eshkol_concat_strided(
    double* result_data,
    int64_t num_tensors,
    const double** src_datas,
    const int64_t* src_axis_dims,
    int64_t stride_after,
    int64_t outer_count)
{
    double* dst = result_data;
    for (int64_t outer = 0; outer < outer_count; outer++) {
        for (int64_t t = 0; t < num_tensors; t++) {
            int64_t chunk = src_axis_dims[t] * stride_after;
            int64_t src_offset = outer * chunk;
            std::memcpy(dst, src_datas[t] + src_offset, (size_t)(chunk * (int64_t)sizeof(double)));
            dst += chunk;
        }
    }
}

/**
 * @brief Computes a batch of independent row-major matrix multiplications C = A * B.
 *
 * For each of `batch` matrices, zero-initializes the corresponding M x N
 * slice of `c` and accumulates the naive triple-loop product of the M x K
 * slice of `a` and the K x N slice of `b`.
 *
 * @param a     Batched left operand, `batch` row-major M x K matrices, flattened.
 * @param b     Batched right operand, `batch` row-major K x N matrices, flattened.
 * @param c     Output, `batch` row-major M x N matrices, flattened (caller-allocated).
 * @param batch Number of independent matrix pairs.
 * @param M     Rows of each A slice / C slice.
 * @param K     Columns of each A slice / rows of each B slice.
 * @param N     Columns of each B slice / C slice.
 */
extern "C" void eshkol_batch_matmul_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double*       __restrict__ c,
    int64_t batch, int64_t M, int64_t K, int64_t N)
{
    for (int64_t bs = 0; bs < batch; bs++) {
        const double* A = a + bs * M * K;
        const double* B = b + bs * K * N;
        double*       C = c + bs * M * N;

        for (int64_t idx = 0; idx < M * N; idx++) C[idx] = 0.0;

        for (int64_t i = 0; i < M; i++) {
            for (int64_t kk = 0; kk < K; kk++) {
                double a_ik = A[i * K + kk];
                for (int64_t j = 0; j < N; j++) {
                    C[i * N + j] += a_ik * B[kk * N + j];
                }
            }
        }
    }
}
