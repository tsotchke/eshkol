/**
 * @file qllm_bridge.h
 * @brief Eshkol ↔ qLLM bridge for tensor operations with automatic differentiation.
 *
 * Provides type conversion between Eshkol tagged values and qLLM tensors,
 * plus AD-aware tensor operations that record onto Eshkol's gradient tape.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef ESHKOL_QLLM_BRIDGE_H
#define ESHKOL_QLLM_BRIDGE_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#if defined(ESHKOL_HAS_QLLM)
#include <semiclassical_qllm/eshkol_bridge.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Forward declarations — avoid including full headers */

/** @brief Opaque qLLM tensor handle (defined by the qLLM library). */
#if !defined(ESHKOL_HAS_QLLM)
typedef struct qllm_tensor qllm_tensor_t;
#endif

/** @brief Opaque handle to an Eshkol automatic-differentiation tape. */
typedef struct ad_tape ad_tape_t;

/** @brief Opaque handle to a node on an Eshkol AD tape (a recorded value). */
typedef struct ad_node ad_node_t;

/*******************************************************************************
 * Type Conversion: Eshkol ↔ qLLM
 ******************************************************************************/

/**
 * @brief Convert an Eshkol tensor (double) to a qLLM tensor (float32).
 *
 * Eshkol uses double precision internally; qLLM uses float32 for inference.
 * Requires eshkol_qllm_bridge_available(). Release with
 * eshkol_qllm_tensor_destroy(), never free().
 *
 * @param eshkol_data  Pointer to double array
 * @param shape        Tensor shape
 * @param ndim         Number of dimensions
 * @return qLLM tensor (float32), or NULL on failure
 */
qllm_tensor_t* eshkol_to_qllm_tensor(
    const double* eshkol_data,
    const size_t* shape,
    size_t ndim
);

/**
 * @brief Convert a qLLM tensor (float32) to Eshkol doubles.
 *
 * @param tensor       qLLM tensor
 * @param out_data     Output: double array (must be pre-allocated)
 * @param out_size     Required in/out: capacity on entry, element count on return.
 *                     An undersized buffer is not written.
 * @return true on success
 */
bool qllm_to_eshkol_tensor(
    const qllm_tensor_t* tensor,
    double* out_data,
    size_t* out_size
);

/** True only when built and linked against the actual qLLM public ABI. */
bool eshkol_qllm_bridge_available(void);
/** Release a real qLLM tensor; NULL is accepted. */
void eshkol_qllm_tensor_destroy(qllm_tensor_t* tensor);

#if defined(ESHKOL_HAS_QLLM)
/** Typed ESKB encoding uses the actual qLLM constant and tensor types.
 * Fails with qLLM INVALID_STATE and an exact version diagnostic when the
 * linked encoder emits a version unsupported by this Eshkol. On failure the
 * output is NULL/0. Caller releases *out_buf with free(). Instructions are packed bit patterns,
 * not numeric doubles; construct them with qllm_eshkol_bytecode_to_tensor(). */
qllm_error_code_t eshkol_qllm_tensor_to_eskb(
    const qllm_tensor_t* program,
    const qllm_eshkol_const_entry_t* constants, size_t n_constants,
    const char* name, uint8_t** out_buf, size_t* out_len);
#endif

/*******************************************************************************
 * AD-Aware Tensor Operations
 *
 * Each function performs the forward pass and records onto the AD tape
 * when tape is non-NULL. When tape is NULL, just the forward pass runs.
 ******************************************************************************/

/**
 * @brief Matrix multiply with AD recording.
 *
 * Forward: C = A @ B
 * Backward: dL/dA = dL/dC @ B^T, dL/dB = A^T @ dL/dC
 */
ad_node_t* ad_tensor_matmul(
    ad_tape_t* tape,
    ad_node_t* a,
    ad_node_t* b
);

/**
 * @brief Softmax with AD recording.
 *
 * Forward: y = softmax(x, dim)
 * Backward: dL/dx[i] = y[i] * (dL/dy[i] - sum_j(dL/dy[j] * y[j]))
 */
ad_node_t* ad_tensor_softmax(
    ad_tape_t* tape,
    ad_node_t* x,
    int dim
);

/**
 * @brief Layer normalization with AD recording.
 *
 * Forward: y = gamma * (x - mean) / sqrt(var + eps) + beta
 * Backward: chain rule through mean/variance computation
 */
ad_node_t* ad_tensor_layernorm(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* gamma,
    ad_node_t* beta,
    double eps
);

/**
 * @brief RMS normalization with AD recording.
 *
 * Forward: y = x * rsqrt(mean(x^2) + eps) * gamma
 * Backward: chain rule through RMS computation
 */
ad_node_t* ad_tensor_rmsnorm(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* gamma,
    double eps
);

/**
 * @brief 2-D convolution (valid / no padding) with full input1 + input2 AD recording.
 *
 * Forward:  Y[b, co, oh, ow] = sum_{ci, kh, kw} X[b, ci, oh*sh + kh, ow*sw + kw] * K[co, ci, kh, kw]
 * Shapes:   input [B, C_in, H_in, W_in], kernel [C_out, C_in, K_h, K_w]
 * Backward: AD_NODE_CONV2D accumulates dL/dX into input1 and dL/dK into input2.
 */
ad_node_t* ad_tensor_conv2d(
    ad_tape_t* tape,
    ad_node_t* input,
    ad_node_t* kernel,
    int64_t stride_h,
    int64_t stride_w
);

/**
 * @brief Batch normalization over axis 0 with full input1 (x), input2 (gamma),
 *        and input3 (beta) AD recording.
 *
 * Forward:  y[b, f] = gamma[f] * (x[b, f] - mean[f]) / sqrt(var[f] + eps) + beta[f]
 * Shapes:   input [B, F], gamma [F] (optional), beta [F] (optional)
 * Backward: AD_NODE_BATCHNORM accumulates dL/dx into input1, dL/dgamma into input2,
 *           and dL/dbeta into input3.
 */
ad_node_t* ad_tensor_batchnorm(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* gamma,
    ad_node_t* beta,
    double eps
);

/**
 * @brief Multi-head scaled dot-product attention with AD recording.
 *
 * Forward: attn = softmax(Q @ K^T / sqrt(d_k)) @ V
 * Backward: 5-step chain rule through output proj → attn@V → softmax → scale → Q@K^T
 *
 * @param tape     AD tape (NULL for forward-only)
 * @param q        Query tensor [batch, seq, dim]
 * @param k        Key tensor [batch, seq, dim]
 * @param v        Value tensor [batch, seq, dim]
 * @param num_heads Number of attention heads
 * @param causal   Whether to apply causal masking
 * @return Output tensor node
 */
ad_node_t* ad_tensor_attention(
    ad_tape_t* tape,
    ad_node_t* q,
    ad_node_t* k,
    ad_node_t* v,
    int num_heads,
    bool causal
);

/**
 * @brief GELU activation with AD recording.
 *
 * Forward: gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * Backward: chain rule through tanh approximation
 */
ad_node_t* ad_tensor_gelu(
    ad_tape_t* tape,
    ad_node_t* x
);

/**
 * @brief SiLU/Swish activation with AD recording.
 *
 * Forward: silu(x) = x * sigmoid(x)
 * Backward: silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
 */
ad_node_t* ad_tensor_silu(
    ad_tape_t* tape,
    ad_node_t* x
);

/**
 * @brief Cross-entropy loss with AD recording.
 *
 * Forward: mean over rows of -sum(target * log(softmax(logits))). Targets are
 * either exact-shape normalized probability rows or integral class-index rows
 * with the final class dimension removed. Invalid target shape, probability,
 * fractional, or out-of-range values are rejected.
 * Backward: (softmax(logits) - target) / rows, with indexed targets expanded
 * to one-hot rows (numerically stable).
 */
ad_node_t* ad_tensor_cross_entropy(
    ad_tape_t* tape,
    ad_node_t* logits,
    ad_node_t* targets
);

/**
 * @brief Embedding-table lookup with AD recording.
 *
 * Forward:  y[i, :] = weights[indices[i], :]
 * Backward: dL/dweights[indices[i], :] += dL/dy[i, :]   (indexed scatter-add)
 *
 * The lookup is a gather, so its adjoint is a scatter-add, and two properties
 * of that adjoint are why it needs its own node type rather than a generic
 * elementwise rule: rows never looked up receive EXACTLY zero (the gradient is
 * genuinely sparse, not merely small), and a row looked up k times receives the
 * SUM of all k upstream rows. See the node contract in
 * lib/bridge/tensor_backward.cpp (ESH-0230).
 *
 * `indices` is an integer-valued operand and carries no gradient: y is
 * piecewise constant in it, so d y / d indices does not exist. Its node is
 * recorded as `input2` purely so the backward can read the lookup, and its
 * `tensor_gradient` is deliberately never written.
 *
 * @param tape     AD tape (NULL for forward-only)
 * @param weights  Weight matrix node [vocab_size, d_model]
 * @param indices  Index node [num_indices]; every entry must be a whole number
 *                 in [0, vocab_size). A fractional or out-of-range index is
 *                 refused rather than rounded or clamped, because either would
 *                 scatter the gradient into the wrong row.
 * @return Output tensor node [num_indices, d_model], or NULL on error.
 */
ad_node_t* ad_tensor_embedding(
    ad_tape_t* tape,
    ad_node_t* weights,
    ad_node_t* indices
);

/*******************************************************************************
 * Geometric AD Operations (Riemannian manifold)
 ******************************************************************************/

/**
 * @brief Hyperbolic distance on the ADR-0018 chart (K < 0).
 *
 * With B = -K/4 (the ball of radius 2/sqrt(-K)):
 * d(x, y) = acosh(1 + 2B ||x-y||^2 / ((1-B||x||^2)(1-B||y||^2))) / sqrt(-K) * 2,
 * evaluated in the stable asinh form of backend/riemannian_core.h.
 *
 * NOT DIFFERENTIABLE AT x == y. Like the Euclidean |x - y|, the Riemannian
 * distance has a cone point at coincidence: the one-sided slopes disagree in
 * every direction, so only a subgradient set exists there. The backward refuses
 * at coincident points rather than returning a plausible member of that set.
 * `curvature` is sectional curvature and must be negative; this entry point
 * implements only the Poincare branch. Both points must be strictly inside the
 * ball. The forward is the shared f64 implementation in
 * backend/riemannian_core.h, also used by the VM geometry opcodes.
 * Away from coincidence the gradient is exact, and its Euclidean magnitude is
 * the conformal factor at each argument (|grad_x d| = 1/(1-B||x||^2)).
 */
ad_node_t* ad_hyperbolic_distance(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* y,
    double curvature
);

/**
 * @brief Poincare exponential map.
 *
 * Maps a tangent vector at x to a point on the negative-curvature manifold
 * through backend/riemannian_core.h. `curvature` is sectional curvature and
 * must be negative; the base point must be strictly inside the ball.
 */
ad_node_t* ad_poincare_exp_map(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* v,
    double curvature
);

/**
 * @brief Poincare logarithmic map.
 *
 * Maps a point y back to the tangent space at x through
 * backend/riemannian_core.h. `curvature` is sectional curvature and must be
 * negative; both points must be strictly inside the ball.
 */
ad_node_t* ad_poincare_log_map(
    ad_tape_t* tape,
    ad_node_t* x,
    ad_node_t* y,
    double curvature
);

/**
 * @brief Squared-distance geodesic attention (ADR-0018).
 *
 * Replaces the dot product with the shared f64 squared geodesic distance of
 * backend/riemannian_core.h:
 *
 *     s_ij = -d^2(Q_i, K_j) / (2 t),  then softmax over j and a value-weighted
 *     sum,
 *
 * with t = sqrt(head_dim). The temperature is in squared-distance units and
 * there is no curvature-dependent scale: the logits and weights are continuous
 * in K through K = 0 at fixed chart inputs. The VM, the native module and this
 * bridge run the same row kernel (eshkol_rm_attention_row); the node retains
 * the softmax weights so the backward reads the numbers the forward produced.
 *
 * DIFFERENTIABLE AT q == k. The squared distance is smooth on the diagonal:
 * its coordinate gradient is -2 lambda_x^2 log_x(y), exactly zero at
 * coincidence. Self-attention (Q and K the same tensor) is therefore an
 * ordinary differentiable input.
 *
 * DOMAIN. Every Q and K HEAD-SLICE is a point of the ADR-0018 chart of
 * curvature K: strictly inside the ball of radius 2/sqrt(-K) for K < 0, any
 * finite point for K >= 0 (a positive-chart point at the pole and an antipodal
 * query/key pair are refused). A refused row returns NULL after a diagnostic;
 * the op never projects and never drops a key from the softmax.
 */
ad_node_t* ad_geodesic_attention(
    ad_tape_t* tape,
    ad_node_t* q,
    ad_node_t* k,
    ad_node_t* v,
    int num_heads,
    double curvature,
    bool causal
);

/**
 * @brief ad_geodesic_attention with an explicit finite temperature @p
 *        temperature > 0 in squared-distance units: s_ij = -d^2/(2 t).
 */
ad_node_t* ad_geodesic_attention_tempered(
    ad_tape_t* tape,
    ad_node_t* q,
    ad_node_t* k,
    ad_node_t* v,
    int num_heads,
    double curvature,
    double temperature,
    bool causal
);

/**
 * @brief Weighted Fréchet (Karcher) mean on the Poincaré ball, with AD
 *        recording.
 *
 * Forward: mu* = argmin_mu sum_i w_i d(mu, x_i)^2, computed by the shared f64
 * Karcher iteration in inc/eshkol/backend/frechet_mean_core.h — the same
 * implementation the VM's `frechet-mean` opcode runs, so the two cannot drift.
 *
 * Backward: by IMPLICIT DIFFERENTIATION of the stationarity condition
 * sum_i w_i log_mu(x_i) = 0 at the converged mean, not by unrolling the
 * iteration. Those are different answers: unrolling differentiates the
 * particular solver, implicit differentiation differentiates the mathematical
 * map and is independent of the iteration count. The latter is what this node
 * records, and the backward refuses outright at a non-stationary mu rather than
 * returning the plausible wrong number the implicit formulas would give there.
 *
 * Because of that gate the forward must converge in f64: this entry point
 * returns NULL (with a diagnostic) rather than recording a node whose
 * derivative the backward would refuse.
 *
 * @param tape       AD tape (NULL for forward-only)
 * @param points     Points node [n_points, dim]; every point must lie strictly
 *                   inside the ball of radius 2/sqrt(-curvature)
 * @param weights    Weight node [n_points], non-negative with positive sum.
 *                   NULL means uniform weights, and then no dL/dw is produced.
 * @param curvature  Sectional curvature K <= 0. K = 0 is the Euclidean case,
 *                   where the weighted average IS the mean and is used exactly.
 * @param tolerance  Relative stationarity tolerance for the backward's gate;
 *                   <= 0 or non-finite selects the default (1e-9).
 * @return Mean tensor node [dim], or NULL on error.
 */
ad_node_t* ad_frechet_mean(
    ad_tape_t* tape,
    ad_node_t* points,
    ad_node_t* weights,
    double curvature,
    double tolerance
);

/*******************************************************************************
 * Bridge Lifecycle
 ******************************************************************************/

/**
 * @brief Initialize the qLLM bridge.
 *
 * Register qLLM natives through qllm_eshkol_register_qllm_natives() and
 * verify a native allocation/destruction call through the linked JIT runtime.
 * Returns false when qLLM or the JIT host is unavailable.
 *
 * @param library_path  Reserved for source compatibility; must be NULL or empty.
 *                     Select qLLM at configure time using ESHKOL_QLLM_ROOT.
 * @return true on success
 */
bool eshkol_qllm_bridge_init(const char* library_path);

/**
 * @brief Clear session readiness. Linked code and registered native functions
 * remain resident; outstanding tensors retain valid destruction functions.
 */
void eshkol_qllm_bridge_shutdown(void);

/**
 * @brief Check if the qLLM bridge is initialized.
 */
bool eshkol_qllm_bridge_ready(void);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_QLLM_BRIDGE_H */
