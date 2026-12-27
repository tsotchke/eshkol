/*
 * StableHLO Operation Emitter for Eshkol
 *
 * Translates Eshkol tensor operations to StableHLO operations
 * for compilation via XLA.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_STABLEHLO_EMITTER_H
#define ESHKOL_STABLEHLO_EMITTER_H

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <string>

#include "eshkol/backend/xla/xla_types.h"

namespace eshkol {
namespace xla {

// Forward declarations for MLIR types (will be typedef'd when MLIR is available)
struct MLIRValue;
struct MLIRType;
struct MLIRContext;

/**
 * StableHLO operation types supported by the emitter
 */
enum class StableHLOOp {
    // Arithmetic
    ADD,       // Element-wise addition
    SUBTRACT,  // Element-wise subtraction
    MULTIPLY,  // Element-wise multiplication
    /** Element-wise division. */
    DIVIDE,    // Element-wise division
    NEGATE,    // Element-wise negation
    ABS,       // Element-wise absolute value

    // Transcendental
    EXP,       // Element-wise exponential
    LOG,       // Element-wise natural logarithm
    SIN,       // Element-wise sine
    COS,       // Element-wise cosine
    TANH,      // Element-wise hyperbolic tangent

    // Matrix
    DOT_GENERAL, // General matrix/batched contraction
    TRANSPOSE,   // Permute tensor dimensions

    // Shape
    RESHAPE,     // Change tensor shape without changing data
    /** Expand a tensor along new/size-1 dimensions. */
    BROADCAST,   // Expand a tensor along new/size-1 dimensions
    SLICE,       // Extract a sub-tensor
    /** Join tensors along an axis. */
    CONCATENATE, // Join tensors along an axis

    // Reduction
    REDUCE_SUM,  // Sum-reduce along axes
    REDUCE_MAX,  // Max-reduce along axes
    REDUCE_MIN,  // Min-reduce along axes
    REDUCE_PROD, // Product-reduce along axes

    // Activation
    RELU,        // Rectified linear unit
    SIGMOID,     // Logistic sigmoid
    SOFTMAX      // Softmax normalization
};

/**
 * @brief Elementwise unary StableHLO ops, as one enum instead of one method
 *        each.
 *
 * WHY A SWITCH AND NOT THIRTY METHODS. Every one of these has the identical
 * body — take the operand, create the op with the operand's own type, store
 * the result — and differs only in the op class. Written out individually
 * that is thirty near-identical functions whose only content is a name, and
 * thirty more places for the #ifdef and the availability check to be got
 * subtly wrong. The op set an accelerator offers is data, so it is spelled as
 * data here. emitAdd/emitExp/... remain as they were: they are the ops that
 * already have callers, and removing them would be churn with no benefit.
 *
 * The integer-only members (Not, PopulationCount, CountLeadingZeros, and the
 * shifts and bitwise ops in BinaryOp) require an integer element type. They
 * were held back until mlirElementType could produce one; it can now, so they
 * are here. Applying one to a float tensor produces an op the verifier
 * rejects, which is the correct outcome — the alternative would be a silent
 * reinterpretation of the bits.
 */
enum class UnaryOp {
    Abs,               // stablehlo.abs
    Negate,            // stablehlo.negate
    Sqrt,              // stablehlo.sqrt
    Rsqrt,             // stablehlo.rsqrt — 1/sqrt(x)
    Cbrt,              // stablehlo.cbrt
    Exp,               // stablehlo.exponential
    Expm1,             // stablehlo.exponential_minus_one — accurate near 0
    Log,               // stablehlo.log
    Log1p,             // stablehlo.log_plus_one — accurate near 0
    Logistic,          // stablehlo.logistic — 1/(1+e^-x), i.e. sigmoid
    Sin,               // stablehlo.sine
    Cos,               // stablehlo.cosine
    Tan,               // stablehlo.tan
    Tanh,              // stablehlo.tanh
    Floor,             // stablehlo.floor
    Ceil,              // stablehlo.ceil
    RoundNearestAfz,   // stablehlo.round_nearest_afz — halves away from zero
    RoundNearestEven,  // stablehlo.round_nearest_even — banker's rounding
    Sign,              // stablehlo.sign
    IsFinite,          // stablehlo.is_finite — NOTE: yields an i1 tensor

    // Integer element types only.
    Not,               // stablehlo.not — bitwise complement (logical on i1)
    PopulationCount,   // stablehlo.popcnt — set bits per element
    CountLeadingZeros  // stablehlo.count_leading_zeros
};

/**
 * @brief Elementwise binary StableHLO ops. Same rationale as UnaryOp.
 *
 * Both operands must already have the same shape; broadcasting is the
 * caller's job, done with emitBroadcastInDim, because the caller is the only
 * one that knows what the result shape is supposed to be.
 */
enum class BinaryOp {
    Add,                  // stablehlo.add
    Subtract,             // stablehlo.subtract
    Multiply,             // stablehlo.multiply
    Divide,               // stablehlo.divide
    Power,                // stablehlo.power
    Remainder,            // stablehlo.remainder — sign follows the dividend
    Maximum,              // stablehlo.maximum
    Minimum,              // stablehlo.minimum
    Atan2,                // stablehlo.atan2 — two-argument arctangent

    // Integer element types only. And/Or/Xor are bitwise on integers and
    // logical on i1, which is one op in StableHLO and two in most languages.
    And,                  // stablehlo.and
    Or,                   // stablehlo.or
    Xor,                  // stablehlo.xor
    ShiftLeft,            // stablehlo.shift_left
    ShiftRightLogical,    // stablehlo.shift_right_logical  — zero-fill
    ShiftRightArithmetic  // stablehlo.shift_right_arithmetic — sign-fill
};

/**
 * Dot dimension specification for DOT_GENERAL
 */
struct DotDimensionNumbers {
    std::vector<int64_t> lhs_batching_dims;      // Batch dimensions of the LHS operand
    std::vector<int64_t> rhs_batching_dims;      // Batch dimensions of the RHS operand
    std::vector<int64_t> lhs_contracting_dims;   // Contracted (summed-over) dimensions of the LHS operand
    std::vector<int64_t> rhs_contracting_dims;   // Contracted (summed-over) dimensions of the RHS operand
};

/**
 * Gather dimension specification for GATHER (embedding lookup).
 * Note: StableHLO's on-the-wire GatherDimensionNumbers attribute also
 * carries operand_batching_dims/start_indices_batching_dims for the
 * batched-gather extension; Eshkol never emits batched gather, so
 * emitGather() always passes those two as empty.
 */
struct GatherDimensionNumbers {
    std::vector<int64_t> offset_dims;          // Output dims that index into the gathered slice
    std::vector<int64_t> collapsed_slice_dims; // Operand dims sliced away (size 1) and dropped from the result
    std::vector<int64_t> start_index_map;      // Maps each index-vector component to an operand dimension
    int64_t index_vector_dim = 0;              // Which start_indices dimension holds the index vector
};

/**
 * Scatter dimension specification for SCATTER (embedding gradient / scatter-add).
 * Note: as with GatherDimensionNumbers, the batched-scatter fields
 * (input_batching_dims/scatter_indices_batching_dims) are always empty.
 */
struct ScatterDimensionNumbers {
    std::vector<int64_t> update_window_dims;          // Update dims that index into the update window
    std::vector<int64_t> inserted_window_dims;        // Operand dims not present in the update window
    std::vector<int64_t> scatter_dims_to_operand_dims; // Maps each index-vector component to an operand dimension
    int64_t index_vector_dim = 0;                      // Which scatter_indices dimension holds the index vector
};

/**
 * Comparison direction for COMPARE.
 */
enum class ComparisonDirection {
    EQ,  // Equal
    NE,  // Not equal
    GE,  // Greater than or equal
    GT,  // Greater than
    LE,  // Less than or equal
    LT   // Less than
};

/**
 * Comparison element-type hint for COMPARE (mirrors StableHLO's
 * comparison_type attribute; NOTYPE lets StableHLO infer it from the
 * operand type).
 */
enum class ComparisonType {
    NOTYPE,      // Infer from operand type
    FLOAT,       // IEEE-754 float comparison
    TOTALORDER,  // Float comparison respecting a total order (NaN/signed-zero handling)
    SIGNED,      // Signed integer comparison
    UNSIGNED     // Unsigned integer comparison
};

/**
 * Result of one reverse-mode gradient (VJP) request.
 *
 * FAIL-CLOSED CONTRACT: `gradients` is populated ONLY when `complete` is
 * true. If any operation on the backward path has no VJP rule, or a shape
 * could not be reconciled, `gradients` is left EMPTY and `diagnostic` names
 * the failure. A partially-populated gradient vector is never returned: a
 * wrong gradient does not crash, it trains the model to garbage silently,
 * so there is no result a caller could misuse.
 */
struct VJPResult {
    std::vector<void*> gradients;  // One cotangent per `wrt` entry, in order; empty unless complete
    bool complete = false;         // True only if every op on the path had a VJP rule
    std::string diagnostic;        // Failure reason (op name / shape mismatch); empty on success
};

/**
 * StableHLOEmitter - Emits StableHLO operations for XLA compilation
 *
 * This class is responsible for translating Eshkol's tensor operations
 * into StableHLO IR that can be compiled by XLA.
 */
class StableHLOEmitter {
public:
    /**
     * Construct an emitter with an empty StableHLO module.
     */
    StableHLOEmitter();

    /**
     * Destroy the emitter and release any owned MLIR resources.
     */
    ~StableHLOEmitter();

    // Non-copyable
    StableHLOEmitter(const StableHLOEmitter&) = delete;
    StableHLOEmitter& operator=(const StableHLOEmitter&) = delete;

    /**
     * Check if the StableHLO emitter has a real MLIR backend.
     * @return true if MLIR+StableHLO dialects are loaded and ready
     */
    bool isAvailable() const;

    // ===== Arithmetic Operations =====

    /**
     * Emit element-wise addition.
     * @param lhs Left operand
     * @param rhs Right operand
     * @return Result value
     */
    void* emitAdd(void* lhs, void* rhs);

    /**
     * Emit element-wise subtraction.
     */
    void* emitSubtract(void* lhs, void* rhs);

    /**
     * Emit one of the elementwise unary ops in UnaryOp.
     * @param op Which op
     * @param x Operand
     * @return Result value, or nullptr if MLIR support isn't available
     *
     * The result carries the operand's type, except for IsFinite, whose
     * result is the i1 tensor of the same shape.
     */
    void* emitUnary(UnaryOp op, void* x);

    /**
     * Emit one of the elementwise binary ops in BinaryOp.
     * @param op Which op
     * @param lhs Left operand
     * @param rhs Right operand; must already have the same shape as @p lhs
     * @return Result value, or nullptr if MLIR support isn't available
     */
    void* emitBinary(BinaryOp op, void* lhs, void* rhs);

    /**
     * Emit a constant tensor of @p value with the same type as @p like.
     *
     * emitZerosLike and emitOnesLike below cover 0 and 1; every other constant
     * a lowering needs — the 0.5 in a gelu, the alpha in a selu, the epsilon
     * in a layer norm — had no way to be expressed at all, which meant those
     * lowerings could not be written. This is that way.
     *
     * @param like Tensor whose shape and element type are copied
     * @param value The constant, converted to the element type
     * @return Constant tensor, or nullptr on an unsupported element type
     */
    void* emitConstantLike(void* like, double value);

    /**
     * Emit element-wise multiplication.
     */
    void* emitMultiply(void* lhs, void* rhs);

    /**
     * Emit element-wise division.
     */
    void* emitDivide(void* lhs, void* rhs);

    // ===== Matrix Operations =====

    /**
     * Emit matrix multiplication (DOT_GENERAL).
     * @param lhs Left matrix
     * @param rhs Right matrix
     * @param dims Dimension specification
     * @return Result matrix
     */
    void* emitMatmul(void* lhs, void* rhs, const DotDimensionNumbers& dims);

    /**
     * Emit matrix transpose.
     * @param input Input matrix
     * @param permutation Dimension permutation
     * @return Transposed matrix
     */
    void* emitTranspose(void* input, const std::vector<int64_t>& permutation);

    // ===== Transcendental Operations =====

    /**
     * Emit element-wise exponential.
     * @param input Input value
     * @return Result value
     */
    void* emitExp(void* input);

    /**
     * Emit element-wise natural logarithm.
     * @param input Input value
     * @return Result value
     */
    void* emitLog(void* input);

    /**
     * Emit element-wise sine.
     * @param input Input value
     * @return Result value
     */
    void* emitSin(void* input);

    /**
     * Emit element-wise cosine.
     * @param input Input value
     * @return Result value
     */
    void* emitCos(void* input);

    /**
     * Emit element-wise hyperbolic tangent.
     * @param input Input value
     * @return Result value
     */
    void* emitTanh(void* input);

    /**
     * Emit element-wise square root (`stablehlo.sqrt`).
     * @param input Input value
     * @return Result value
     */
    void* emitSqrt(void* input);

    /**
     * Emit element-wise reciprocal square root (`stablehlo.rsqrt`).
     *
     * Not spelled as `divide(1, sqrt(x))`: the device has a reciprocal-sqrt
     * unit and the two are not the same rounding, so a caller that asks for
     * one and receives the other has a different number.
     *
     * @param input Input value
     * @return Result value
     */
    void* emitRsqrt(void* input);

    /**
     * Emit element-wise absolute value (`stablehlo.abs`).
     * @param input Input value
     * @return Result value
     */
    void* emitAbs(void* input);

    /**
     * Emit element-wise negation (`stablehlo.negate`).
     * @param input Input value
     * @return Result value
     */
    void* emitNegate(void* input);

    /**
     * Emit the logistic sigmoid (`stablehlo.logistic`), 1/(1+exp(-x)).
     * @param input Input value
     * @return Result value
     */
    void* emitSigmoid(void* input);

    /**
     * Emit the inverse hyperbolic tangent.
     *
     * StableHLO HAS NO artanh OP (`chlo.atanh` exists, but this emitter builds
     * StableHLO only and a CHLO op would have to be legalised before any PJRT
     * plugin saw it). So this is emitted as the composition
     *
     *     0.5 * (log(1 + x) - log(1 - x)),
     *
     * which is `0.5 * log((1+x)/(1-x))` with the quotient never formed — one
     * fewer rounding on the argument of the log, and no division that can
     * overflow before the log contracts it. The derivative 1/(1-x^2) then
     * falls out of the existing log/add/subtract VJP rules rather than being a
     * new hand-written rule that could disagree with the forward pass.
     *
     * @param input Input value, |x| < 1
     * @return Result value
     */
    void* emitAtanh(void* input);

    /**
     * Emit element-wise power (`stablehlo.power`), lhs ^ rhs.
     * @param lhs Base
     * @param rhs Exponent (same shape as @p lhs)
     * @return Result value
     */
    void* emitPow(void* lhs, void* rhs);

    /**
     * Emit element-wise maximum (`stablehlo.maximum`).
     * @param lhs Left operand
     * @param rhs Right operand (same shape as @p lhs)
     * @return Result value
     */
    void* emitMaximum(void* lhs, void* rhs);

    /**
     * Emit element-wise minimum (`stablehlo.minimum`).
     * @param lhs Left operand
     * @param rhs Right operand (same shape as @p lhs)
     * @return Result value
     */
    void* emitMinimum(void* lhs, void* rhs);

    /**
     * Emit an element-wise clamp of @p x into [@p lo, @p hi].
     *
     * DELIBERATELY NOT `stablehlo.clamp`. Clamping is where a gradient's TIE
     * convention becomes visible — at x == lo and at x == hi the function is
     * not differentiable, only conventional — and Eshkol's host convention is
     * already fixed by the elementwise max/min VJP rule ("strictly greater
     * wins, a tie goes to the right-hand operand", from AD_NODE_MAX/MIN in
     * lib/backend/autodiff_codegen.cpp). Emitting `stablehlo.clamp` would need
     * a SECOND rule stating that convention again, in a different place, for
     * the same mathematics; the first time the two were revised apart, a
     * clamped gradient would depend on which spelling the program used.
     *
     * So a clamp is emitted as `maximum(minimum(x, hi), lo)`: the convention is
     * inherited from the max/min rule by construction rather than restated.
     * All three operands must already have the same shape — broadcast a scalar
     * bound with emitBroadcastInDim() first, since the max/min VJP rule
     * refuses implicitly broadcast operands.
     *
     * @param lo Lower bound, shaped like @p x
     * @param x  Value to clamp
     * @param hi Upper bound, shaped like @p x
     * @return Result value
     */
    void* emitClamp(void* lo, void* x, void* hi);

    /**
     * Emit element-wise two-argument arctangent (`stablehlo.atan2`), atan2(y, x).
     * @param y Numerator operand
     * @param x Denominator operand (same shape as @p y)
     * @return Result value
     */
    void* emitAtan2(void* y, void* x);

    // ===== Reduction Operations =====

    /**
     * Emit reduction along axes.
     * @param input Input tensor
     * @param axes Axes to reduce
     * @param op Reduction operation
     * @return Reduced tensor
     */
    void* emitReduce(void* input, const std::vector<int64_t>& axes, StableHLOOp op);

    /**
     * Emit `stablehlo.all_reduce` with an add body over ALL replicas of the
     * program: replica_groups = [[0, 1, ..., num_replicas - 1]], no channel
     * handle, use_global_device_ids = false. The result on every replica is
     * the elementwise sum of `input` across the group.
     *
     * This is the cross-replica seam of a data-parallel program. It is a
     * FORWARD op only: the training step applies it to the per-replica
     * gradients AFTER emitVJP has produced them, so no VJP rule exists or is
     * needed for it, and a graph that placed an all_reduce before the loss
     * and then asked for its gradient would be refused by emitVJP as an op
     * without a rule rather than differentiated wrongly.
     *
     * @param input         Tensor (any rank, including rank 0) to sum.
     * @param num_replicas  Size of the single replica group; must match the
     *                      num_replicas the module is compiled with, or the
     *                      compiler rejects the module.
     * @return The reduced tensor, or nullptr if MLIR support is unavailable
     *         or num_replicas < 1.
     */
    void* emitAllReduceSum(void* input, int64_t num_replicas);

    // ===== Shape Operations =====

    /**
     * Emit a reshape to a new shape (same element count).
     * @param input Input tensor
     * @param new_shape Target shape
     * @return Reshaped tensor
     */
    void* emitReshape(void* input, const std::vector<int64_t>& new_shape);

    /**
     * Emit a broadcast along the given dimensions.
     * @param input Input tensor
     * @param broadcast_dims Mapping of input dimensions to output dimensions
     * @return Broadcasted tensor
     */
    void* emitBroadcast(void* input, const std::vector<int64_t>& broadcast_dims);

    /**
     * Emit a strided slice of a tensor.
     * @param input Input tensor
     * @param start Start indices per dimension
     * @param limit End indices per dimension
     * @param strides Step sizes per dimension
     * @return Sliced tensor
     */
    void* emitSlice(void* input, const std::vector<int64_t>& start,
                    const std::vector<int64_t>& limit,
                    const std::vector<int64_t>& strides);

    // ===== Indexing Operations =====

    /**
     * Emit an embedding-table gather (GATHER).
     * @param operand Table tensor to gather rows/slices from
     * @param start_indices Index tensor selecting which slices to extract
     * @param dims Gather dimension numbers
     * @param slice_sizes Size of the slice extracted at each set of indices, one per operand dimension
     * @return Gathered tensor
     */
    void* emitGather(void* operand, void* start_indices, const GatherDimensionNumbers& dims,
                     const std::vector<int64_t>& slice_sizes);

    /**
     * Emit an embedding-gradient scatter-add (SCATTER). The update_computation
     * region is always a single add (accumulate), matching the
     * gradient-accumulation use case.
     * @param operand Tensor being scattered into
     * @param scatter_indices Index tensor selecting update positions
     * @param updates Values to accumulate into operand
     * @param dims Scatter dimension numbers
     * @return Updated tensor (same shape as operand)
     */
    void* emitScatter(void* operand, void* scatter_indices, void* updates,
                      const ScatterDimensionNumbers& dims);

    /**
     * Emit a dynamic (runtime-indexed) slice (DYNAMIC_SLICE).
     * @param operand Tensor to slice from
     * @param start_indices One scalar index tensor per operand dimension
     * @param slice_sizes Size of the extracted slice per dimension
     * @return Sliced tensor of shape slice_sizes
     */
    void* emitDynamicSlice(void* operand, const std::vector<void*>& start_indices,
                           const std::vector<int64_t>& slice_sizes);

    /**
     * Emit a dynamic (runtime-indexed) update-in-place (DYNAMIC_UPDATE_SLICE).
     * @param operand Tensor to write into
     * @param update Values to write
     * @param start_indices One scalar index tensor per operand dimension
     * @return Updated tensor (same shape as operand)
     */
    void* emitDynamicUpdateSlice(void* operand, void* update,
                                 const std::vector<void*>& start_indices);

    // ===== Elementwise Selection Operations =====

    /**
     * Emit an elementwise select (SELECT), e.g. for causal masking.
     * @param pred Boolean predicate tensor
     * @param on_true Values where pred is true
     * @param on_false Values where pred is false
     * @return Selected tensor (same type as on_true)
     */
    void* emitSelect(void* pred, void* on_true, void* on_false);

    /**
     * Emit an elementwise comparison (COMPARE), producing a boolean tensor.
     * @param lhs Left operand
     * @param rhs Right operand
     * @param direction Comparison direction
     * @param compare_type Comparison element-type hint (NOTYPE to infer)
     * @return Boolean (i1) result tensor
     */
    void* emitCompare(void* lhs, void* rhs, ComparisonDirection direction,
                      ComparisonType compare_type = ComparisonType::NOTYPE);

    // ===== Structured Control Flow =====
    //
    // These are what a conditional and a loop INSIDE a region need. Eshkol-S
    // condition 3 admits `if` with both arms in the fragment and a
    // tail-recursive loop over fixed-shape state, and names stablehlo.case
    // (here stablehlo.if, the two-branch form it is sugar for) and
    // stablehlo.while as their lowerings. Both are region-carrying ops: the
    // caller supplies the arm and body as callbacks that emit into a block
    // this emitter opens for them, so the SSA values inside stay in the same
    // module and function as everything around them.
    //
    // NEITHER HAS A VJP RULE. emitVJP walks a flat use-def graph and does not
    // enter regions, so a differentiated computation must not contain these:
    // a caller that needs a differentiable conditional emits both arms and a
    // stablehlo.select, whose VJP rule exists. That is stated here rather than
    // discovered inside emitVJP because a region that forms and then cannot
    // be differentiated is the failure region formation exists to report.

    /**
     * Emit a two-branch conditional (stablehlo.if) whose arms are emitted by
     * the callbacks.
     * @param pred A rank-0 i1 tensor
     * @param on_true Emits the true arm and returns its value
     * @param on_false Emits the false arm and returns its value; must have
     *        the same type as the true arm's
     * @return The conditional's result, or nullptr if either arm returned
     *         null, the arm types differ, or MLIR support isn't available.
     *         On failure the builder's insertion point is restored, and the
     *         arms' ops are discarded.
     */
    void* emitIf(void* pred, const std::function<void*()>& on_true,
                 const std::function<void*()>& on_false);

    /**
     * Emit a loop (stablehlo.while) over a carried tuple.
     * @param init One value per carried element; the loop's results have
     *        exactly these types
     * @param cond Given handles to the carried values, emits the trip
     *        predicate and returns it as a rank-0 i1 tensor
     * @param body Given handles to the carried values, emits the next
     *        iteration's carried values, in order, with the same types
     * @return One handle per carried element, in order; empty on failure
     *         (a callback returned null or the wrong count, or MLIR support
     *         isn't available). On failure the insertion point is restored.
     */
    std::vector<void*> emitWhile(
        const std::vector<void*>& init,
        const std::function<void*(const std::vector<void*>&)>& cond,
        const std::function<std::vector<void*>(const std::vector<void*>&)>& body);

    /**
     * Emit a splat constant of an explicit shape and element type.
     *
     * emitConstantLike needs a value to copy its type from. A loop's carried
     * counter starts from a literal and has nothing beside it to copy, which
     * is the case this exists for.
     * @param shape Result shape (empty for rank 0)
     * @param elem Element type
     * @param value The constant, converted to @p elem
     * @return Constant tensor, or nullptr on an unsupported element type
     */
    void* emitSplatConstant(const std::vector<int64_t>& shape, ElementType elem, double value);

    /** @brief Is @p value a boolean (i1) tensor, i.e. a predicate? */
    bool isPredicate(void* value) const;

    // ===== Shape Construction Operations =====

    /**
     * Emit a concatenation along an axis (CONCATENATE).
     * @param inputs Tensors to join, in order
     * @param dimension Axis to concatenate along
     * @return Concatenated tensor
     */
    void* emitConcatenate(const std::vector<void*>& inputs, int64_t dimension);

    /**
     * Emit a pad (PAD): grows a tensor by constant amounts on each side of
     * each dimension, with optional interior (between-element) padding.
     * @param operand Tensor to pad
     * @param padding_value Scalar fill value
     * @param edge_padding_low Padding added before dimension 0..N per axis
     * @param edge_padding_high Padding added after dimension 0..N per axis
     * @param interior_padding Padding inserted between elements per axis
     * @return Padded tensor
     */
    void* emitPad(void* operand, void* padding_value,
                 const std::vector<int64_t>& edge_padding_low,
                 const std::vector<int64_t>& edge_padding_high,
                 const std::vector<int64_t>& interior_padding);

    /**
     * Emit an iota (IOTA): fills a tensor with increasing values along one
     * dimension, starting from zero.
     * @param shape Output tensor shape
     * @param iota_dimension Dimension along which values increase
     * @param elem Output element type (F16/F32/F64/BF16 only)
     * @return Iota tensor
     */
    void* emitIota(const std::vector<int64_t>& shape, int64_t iota_dimension, ElementType elem);

    // ===== Type Conversion Operations =====

    /**
     * Emit a dtype conversion (CONVERT).
     * @param input Tensor to convert
     * @param target Target element type (F16/F32/F64/BF16 only)
     * @return Converted tensor (same shape as input)
     */
    void* emitConvert(void* input, ElementType target);

    // ===== Constant / Shape Helpers =====

    /**
     * Emit a `stablehlo.broadcast_in_dim` with an explicit result shape.
     * Unlike emitBroadcast(), which can only produce an identity broadcast
     * (it reuses the input type as the result type), this one actually
     * changes shape, which is what a gradient needs when it un-reduces a
     * sum back over the axes it was reduced along.
     * @param input Tensor to broadcast
     * @param result_shape Shape of the broadcast result
     * @param broadcast_dims Result dimension each input dimension maps to
     *                       (one entry per input dimension; empty for a
     *                       rank-0 input, i.e. a splat)
     * @return Broadcast tensor, or nullptr if MLIR support isn't available
     */
    void* emitBroadcastInDim(void* input, const std::vector<int64_t>& result_shape,
                             const std::vector<int64_t>& broadcast_dims);

    /**
     * Emit a constant tensor of zeros with the same type as `value`.
     * @param value Tensor whose type is copied
     * @return Zero tensor, or nullptr on an unsupported element type
     */
    void* emitZerosLike(void* value);

    /**
     * Emit a constant tensor of ones with the same type as `value`.
     * Used as the default seed cotangent for a scalar loss.
     * @param value Tensor whose type is copied
     * @return Ones tensor, or nullptr on an unsupported element type
     */
    void* emitOnesLike(void* value);

    // ===== Reverse-Mode Gradients (VJP) =====

    /**
     * Emit the reverse-mode vector-Jacobian product of `output` with respect
     * to `wrt`, as StableHLO operations in the same module as the forward
     * pass.
     *
     * This is the training path. The forward emitters above already build an
     * SSA DAG, so no separate tape is recorded: the backward pass walks the
     * use-def chains of the emitted ops in reverse topological order and
     * emits a StableHLO op for each VJP rule. Contributions from multiple
     * consumers of the same value are summed with `stablehlo.add`.
     *
     * Broadcasting is handled where it actually occurs: the VJP of
     * `stablehlo.broadcast_in_dim` reduces the cotangent over exactly the
     * dimensions the operand did not span (and over the dimensions where the
     * operand had extent 1), so a [3] bias broadcast against a [2,3]
     * activation receives a [3] gradient, not a [2,3] one.
     *
     * @param output Value to differentiate (typically a scalar loss)
     * @param wrt Values to take the gradient with respect to (parameters);
     *            each must be a float-element tensor
     * @param seed Cotangent for `output`; nullptr means ones_like(output),
     *             which is the correct seed for a scalar loss
     * @return VJPResult; check `complete` before reading `gradients`
     */
    VJPResult emitVJP(void* output, const std::vector<void*>& wrt, void* seed = nullptr);

    // ===== Function Construction =====

    /**
     * @brief Shape and element type of one graph input.
     */
    struct ParamSpec {
        std::vector<int64_t> shape;
        ElementType elem;
    };

    /**
     * @brief Open a func.func and return handles to its block arguments.
     *
     * WHY THIS EXISTS. Until this, the emitter could not express a graph
     * INPUT. Its only value-creating entry points (emitIota, emitZerosLike,
     * emitOnesLike, the constants) all produce constants, and the builder was
     * anchored at the end of the module body, so every op landed bare under
     * builtin.module outside any function.
     *
     * That made reverse-mode differentiation impossible in principle rather
     * than merely unwired: emitVJP differentiates with respect to the leaves
     * of a forward graph, and a graph whose only leaves are constants has
     * nothing to differentiate with respect to. Their gradients are zero by
     * definition.
     *
     * Block arguments of a func.func are what a parameter IS in StableHLO, so
     * that is what this returns.
     *
     * The result types are not required here. They are inferred from the
     * values passed to endFunction and patched into the signature there,
     * because a caller building a graph does not generally know its output
     * shapes until it has built it.
     *
     * @param name    Function symbol name. Use "main" for a program intended
     *                to be compiled and executed as a whole.
     * @param params  One entry per graph input, in order.
     * @return One handle per parameter, in order. Empty on failure, including
     *         when a function is already open: these do not nest.
     */
    std::vector<void*> beginFunction(const std::string& name,
                                     const std::vector<ParamSpec>& params);

    /**
     * @brief Close the open function, returning @p results from it.
     *
     * Emits func.return, patches the function signature with the actual result
     * types, and restores the insertion point to the module body.
     *
     * @return false if no function is open, or if any handle is null.
     */
    bool endFunction(const std::vector<void*>& results);

    /** @brief True while a function opened by beginFunction is still open. */
    bool inFunction() const;

    // ===== Module Management =====

    /**
     * Get the MLIR module containing all emitted operations.
     * @return MLIR module pointer
     */
    void* getModule() const;

    /**
     * Serialize module to string for debugging.
     * @return StableHLO IR as string
     */
    std::string serializeToString() const;

    /**
     * Reset emitter for a new computation.
     */
    void reset();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xla
} // namespace eshkol

#endif // ESHKOL_STABLEHLO_EMITTER_H
