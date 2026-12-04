/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * AutodiffCodegen - Automatic differentiation code generation
 *
 * This module handles:
 * - Forward-mode AD (dual numbers)
 * - Reverse-mode AD (tape recording, backpropagation)
 * - Gradient computation
 * - Jacobian matrix computation
 */
#ifndef ESHKOL_BACKEND_AUTODIFF_CODEGEN_H
#define ESHKOL_BACKEND_AUTODIFF_CODEGEN_H

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/backend/codegen_context.h>
#include <eshkol/backend/tagged_value_codegen.h>
#include <eshkol/backend/memory_codegen.h>
#include <eshkol/eshkol.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/GlobalVariable.h>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include <unordered_map>
#include <utility>
#include <mutex>
#include <eshkol/backend/complex_codegen.h>

namespace eshkol {

/**
 * @brief Is the dense tensor AD-node path enabled for this compilation?
 *
 * ADR-0002 Position A ("dense resident tape") records ONE tape node per tensor
 * operation instead of the 2*M*N*K scalar nodes the scalarizing path emits.
 * It is the shipped path; the environment variable
 * `ESHKOL_DENSE_TENSOR_AD_NODES=0` (also `off`, `false`, `no`) selects the
 * older scalarizing lowering instead.
 *
 * Read once and cached.  It is consulted at CODEGEN time, so the choice is
 * structural -- the emitted IR contains one lowering or the other, never a
 * runtime switch between them -- which is what makes the two paths
 * differentially testable against each other.
 */
bool denseTensorADNodesEnabled();

/**
 * AutodiffCodegen handles automatic differentiation operations.
 *
 * Eshkol supports two modes of automatic differentiation:
 * 1. Forward-mode AD using dual numbers (efficient for few inputs, many outputs)
 * 2. Reverse-mode AD using tape recording (efficient for many inputs, few outputs)
 */
class AutodiffCodegen {
public:
    /**
     * Construct AutodiffCodegen with context and helpers.
     */
    AutodiffCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged, MemoryCodegen& mem);

    // === Dual Number Operations (Forward-mode AD) ===

    /**
     * Create a dual number: (primal, tangent)
     * @param primal The primal value
     * @param tangent The tangent (derivative) value
     * @return Tagged dual number
     */
    llvm::Value* createDualNumber(llvm::Value* primal, llvm::Value* tangent);

    /**
     * Extract primal from dual number.
     * @param dual The dual number
     * @return Primal value as double
     */
    llvm::Value* getDualPrimal(llvm::Value* dual);

    /**
     * Extract tangent from dual number.
     * @param dual The dual number
     * @return Tangent value as double
     */
    llvm::Value* getDualTangent(llvm::Value* dual);

    /**
     * Pack dual number to tagged value (heap-allocated).
     * @param dual The dual number struct
     * @return Tagged dual number value
     */
    llvm::Value* packDualToTagged(llvm::Value* dual);

    /**
     * Unpack dual number from tagged value.
     * @param tagged The tagged dual number
     * @return Dual number struct
     */
    llvm::Value* unpackDualFromTagged(llvm::Value* tagged);

    // Like unpackDualFromTagged, but tolerates a non-dual tagged input
    // (e.g., a scalar returned by a constant lambda body inside
    // (derivative f x)). Returns {primal, 0.0} for non-duals.
    // Introduces basic blocks — callers must not assume the builder
    // stays in the current block.
    llvm::Value* safeUnpackDualFromTagged(llvm::Value* tagged);

    /**
     * ESH-0393. Coerce an AD evaluation point / seed component to the double
     * the jet and tape substrates carry, classifying by the value's RUNTIME
     * TAG rather than by the shape the call site expected.
     *
     * `TaggedValueCodegen::unpackDouble` bitcasts the tagged data field, and
     * the jet seeder used to `SIToFP` it; both are correct only for an
     * immediate. An exact rational or bignum is HEAP-tagged, so its data
     * field is a pointer, and either reinterpretation silently differentiates
     * at the object's ADDRESS (heap-magnitude garbage from SIToFP, a ~5e-314
     * denormal from the bitcast). Every AD point/seed boundary therefore goes
     * through here, which defers the dispatch to the one runtime authority
     * (`eshkol_ad_point_to_double`): int64/double inline-equivalent, rational
     * and bignum converted exactly once, a jet's primal and a Taylor tower's
     * c[0] unwrapped, and a genuinely non-numeric point raised as a catchable
     * type error instead of coerced.
     *
     * Emits exactly one call and no basic blocks, so it is a drop-in
     * replacement at sites that must stay in their current block. The tagged
     * spill slot is hoisted into the function entry block, so using this
     * inside a loop body does not grow the frame per iteration.
     *
     * @param tagged The point (a tagged value, or an already-raw double/int).
     * @param what   Operator name used in the diagnostic ("derivative", ...).
     */
    llvm::Value* adPointToDouble(llvm::Value* tagged, const char* what);

    /**
     * LE-12. Normalize a vector field's RESULT so a `(list …)` return is seen
     * by the caller as a Scheme vector.
     *
     * The jacobian/divergence/curl output dispatch is a two-way split — "is the
     * heap subtype VECTOR? if not, read it as an eshkol_tensor_t" — so a cons
     * cell fell into the tensor arm and its car/cdr words were loaded as the
     * tensor's `dims`/`elements` POINTERS, which is the LE-12 SIGSEGV. This
     * emits a runtime test for HEAP_SUBTYPE_CONS and, only in that case,
     * rewrites the value into a Scheme vector via `eshkol_list_to_svec_raw`,
     * which copies each element VERBATIM so an AD node survives the conversion
     * (the point-side `eshkol_list_to_svec` coerces to double and must not be
     * used here — see the note on the runtime helper).
     *
     * Everything else — Scheme vector, tensor, AD tensor, CALLABLE — passes
     * through untouched, so the existing arms keep their current behaviour.
     *
     * @param out_tagged The field's result as a tagged value.
     * @param tag        Short label used to name the emitted basic blocks.
     * @return A tagged value that is never a cons cell.
     */
    llvm::Value* normalizeFieldOutputList(llvm::Value* out_tagged, const char* tag);

    /**
     * ESH-0393. Is this evaluation point a SCALAR (f: R→R) rather than a
     * collection (f: R^n→R)? Returns an i1.
     *
     * Every multivariate entry point has to answer this before it can seed,
     * and each used to enumerate the tags it expected a scalar to carry
     * (DOUBLE, INT64, sometimes DUAL_NUMBER). An exact rational or bignum is
     * an ordinary scalar that happens to be HEAP-tagged, so it failed every
     * enumeration and was routed down the collection path — where its object
     * was dereferenced as [dims][rank][elems]. Defers to the one runtime
     * authority (`eshkol_ad_point_is_scalar`) so all operators agree.
     */
    llvm::Value* adPointIsScalar(llvm::Value* tagged);
    llvm::Value* adPointIsTaylor(llvm::Value* tagged);

    /**
     * ESH-0393. Is this point an EXACT HEAP scalar (rational or bignum)? i1.
     *
     * Narrower than adPointIsScalar on purpose: it excludes DUAL_NUMBER and
     * Taylor towers. Operators that classify a dual point separately (a dual
     * point means an enclosing differentiation is live) must have their
     * `INT64 | DOUBLE` scalar test widened by exactly the exact-heap-numeric
     * case, or widening the classification would re-route nested AD too.
     *
     * A point's ENTRY classification and its EXIT unwrap must be widened
     * together: widening only the entry made `(gradient f 1/3)` return
     * `#(0.666…)` where `(gradient f 0.333…)` returns the bare `0.666…`.
     */
    llvm::Value* adPointIsExactScalar(llvm::Value* tagged);

    /** ESH-0394: is this point an EXACT NUMBER (exact int64 / bignum /
     *  rational)? The gate on the exact tier, and the same question
     *  `eshkol_taylor_seed_tagged` asks before seeding an exact tower, so the
     *  codegen route and the runtime seeder cannot disagree. Broader than
     *  adPointIsExactScalar (which excludes immediate int64), narrower than
     *  adPointIsScalar (a double is inexact; a dual/tower means an enclosing
     *  differentiation is live and the exact tier must decline). */
    llvm::Value* adPointIsExactNumber(llvm::Value* tagged);

    /** ESH-0394: i1 runtime gate for the exact tier — point is exact AND no
     *  forward pass is live AND no tower pass is live. */
    llvm::Value* adExactTowerGate(llvm::Value* point_tagged);

    /** ESH-0394: may this (function, point) pair enter the exact tier?
     *
     * Exactness is a RUNTIME property of the carrier, decided by
     * adExactTowerGate() from the point's tag at run time -- NOT a static
     * property of the differentiand's syntax. This is therefore a purely
     * STRUCTURAL check: it asks only whether `function_ast` resolves to the
     * single-parameter (lambda-or-top-level-define) shape taylorApiCore's
     * synthetic derivative_op requires, the same resolution jet_arm() itself
     * performs for the ordinary (inexact) path. It does not walk the body or
     * the point expression for an arithmetic whitelist: whatever shape of
     * body/point already compiles for the jet arm compiles identically for
     * the exact arm, because the two arms are literally the same
     * codegenDerivativeMonolith() function-resolution code underneath. */
    bool adExactTowerEligible(const eshkol_ast* function_ast,
                              const eshkol_ast* point_ast);

    /** ESH-0394: emit the exact-tier route (tower pass at an exact point, the
     *  operator's own jet path otherwise), or return nullptr — emitting
     *  nothing — when the pass is not eligible. With `route_nested`, a scalar
     *  point met while a forward pass is live (or a carrier point) also takes
     *  the tower pass, which runs as a level of the enclosing passes
     *  (ADR-0027); the operator's own path keeps only the un-nested case. */
    llvm::Value* tryExactTowerRoute(const eshkol_ast* function_ast,
                                    const eshkol_ast* point_ast, int order,
                                    const std::function<llvm::Value*()>& jet_arm,
                                    const char* what, bool route_nested = false);

    /** Shared emitter for the adPointIs* predicates: spill `tagged` to a
     *  hoisted entry-block slot and call `runtime_fn`, or fold to a constant
     *  when the value is already a raw (untagged) scalar. */
    llvm::Value* adPointPredicate(llvm::Value* tagged, const char* runtime_fn,
                                  bool raw_is_true);

    // ESH-0188 (P3): the compile-time-`int depth` seed/extract pair that used
    // to live here (seedDerivativeInput/extractDerivativeResult) was the
    // pre-ESH-0070 perturbation-tagging mechanism. It was fully superseded by
    // the RUNTIME-level mechanism below (seedForwardAndPush/popAndExtractForward)
    // and had no remaining call sites — removed rather than kept as unreachable
    // "special case" code (see docs/design/AD_TAYLOR_TOWER.md §12).
    //
    // ESH-0070: RUNTIME-level forward-mode perturbation tagging. Unlike the
    // compile-time `int depth` variant this replaced, the perturbation level is read
    // from a runtime global (ctx_.adPertLevel()) so nesting works whether the
    // inner derivative/gradient is lexically nested OR reached through a
    // function call / named-let TCO loop (the loop carry is differentiated
    // exactly, with no compounding blow-up). slot = (level==0) ? e1 : e2.
    llvm::Value* adPertLevelLoad();                    // current live level (i64)
    void         adPertLevelStore(llvm::Value* level); // set level
    // Seed THIS level's perturbation slot to 1.0 (preserving any the point
    // already carries) and PUSH the level (store level+1) for the callee body.
    // Returns the seeded dual (tagged) and writes the pre-push level to *out_level.
    llvm::Value* seedForwardAndPush(llvm::Value* point_tagged, llvm::Value** out_level);
    // ESH-0402: the seeding this pass would do if its point were an ordinary
    // value. seedForwardAndPush() wraps it with the nested-carrier probe.
    llvm::Value* seedForwardAndPushCore(llvm::Value* point_tagged, llvm::Value* level);
    llvm::Value* seedForwardAndPushPlain(llvm::Value* point_tagged, llvm::Value** out_level);
    llvm::Value* seedForwardAndPushCorePlain(llvm::Value* point_tagged, llvm::Value* level);
    // POP (restore `level`) and extract the derivative w.r.t. this level's slot:
    // a scalar double at level 0, the e2-slice dual when nested.
    // ESH-0093: at level 0, when a reverse tape is live and the gradient pass
    // published an active seed variable, the result is recorded on the tape
    // (with backward edge a12 = the mixed e1e2 coefficient) and returned as an
    // AD node so an outer reverse-mode gradient sees the dependency on
    // captured tape variables.
    llvm::Value* popAndExtractForward(llvm::Value* result_tagged, llvm::Value* level);
    // ESH-0402: the extraction this pass would do if its point had been an
    // ordinary value. popAndExtractForward() wraps it with the nested-carrier
    // arm selected by the route seedForwardAndPush() recorded.
    llvm::Value* popAndExtractForwardPlain(llvm::Value* result_tagged, llvm::Value* level, bool pop_context = true);
    llvm::Value* popAndExtractForwardCore(llvm::Value* result_tagged, llvm::Value* level, bool pop_context = true);
    llvm::Value* popAndExtractForwardCorePlain(llvm::Value* result_tagged, llvm::Value* level, bool pop_context = true);
    // ESH-0402: slot holding the packed nested-composition route returned by
    // eshkol_ad_nested_seed at the seed site, read at the matching extraction
    // site. Set by seedForwardAndPush, consumed (and cleared) by
    // popAndExtractForward; null means "this pass did not probe" (no nesting).
    llvm::AllocaInst* nestedRouteSlot_ = nullptr;
    // ADR-0027: the route slot of each seed site, keyed by the level value that
    // seedForwardAndPush hands its caller and the caller hands back to
    // popAndExtractForward. The differentiated body is emitted BETWEEN the two
    // calls and may contain passes of its own, so the single member slot above
    // cannot carry the outer pass's route across it.
    std::unordered_map<llvm::Value*, llvm::AllocaInst*> nestedRouteByLevel_;

    // ESH-0093: if `operand_tagged` is a reverse-tape AD node AND a forward-
    // mode perturbation is live (__ad_pert_level > 0), freeze it to a dual
    // {node->value, 0, seed_flag, 0} (seed_flag = 1.0 iff the node is the
    // gradient pass's active seed variable, masked to pert level 1).
    // Otherwise returns the operand unchanged. Called at every scalar
    // arithmetic entry point so tape values entering a forward-mode jet
    // computation become jets instead of being mis-recorded on the tape
    // (which dropped the forward tangent — the mixed-mode composition bug).
    llvm::Value* maybeJetLiftTapeOperand(llvm::Value* operand_tagged);

    // ESH-0190 (P5): Taylor-tower differentiation context (reverse-over-Taylor).
    // Codegen-maintained counter/order globals (mirroring __ad_pert_level) that
    // tell maybeJetLiftTapeOperand a `derivative-n`/`taylor` tower pass is live
    // so a reverse-tape AD node is frozen into a dual-tower carrying its seed
    // tangent (instead of the reverse tape swallowing the tower). Pushed in
    // seedForwardAndPush and popped in popAndExtractForward when in tower mode.
    void towerCtxPush(llvm::Value* order_i32);
    /**
     * Leave a Taylor-tower differentiation context (decrement the runtime
     * tower depth counter pushed by towerCtxPush, clamped at 0).
     */
    void towerCtxPop();
    // If a tower differentiation is active and `operand_tagged` is a reverse-tape
    // AD node, freeze it to a dual-tower constant (value + seed tangent) so the
    // tower arithmetic — not the reverse tape — consumes it. Otherwise a no-op.
    // Applied as a preprocessing step inside maybeJetLiftTapeOperand.
    llvm::Value* towerLiftOperand(llvm::Value* operand_tagged);

    /**
     * Add two dual numbers: (a + b, a' + b')
     * @param left Left dual number
     * @param right Right dual number
     * @return Result dual number
     */
    llvm::Value* dualAdd(llvm::Value* left, llvm::Value* right);

    /**
     * Subtract dual numbers: (a - b, a' - b')
     */
    llvm::Value* dualSub(llvm::Value* left, llvm::Value* right);

    /**
     * Multiply dual numbers: (a * b, a * b' + a' * b)
     */
    llvm::Value* dualMul(llvm::Value* left, llvm::Value* right);

    /**
     * Divide dual numbers: (a / b, (a' * b - a * b') / b^2)
     */
    llvm::Value* dualDiv(llvm::Value* left, llvm::Value* right);

    // === AD Node Operations (Reverse-mode AD) ===

    /**
     * Record a binary operation on the AD tape.
     * @param op_type Operation type (add=2, sub=3, mul=4, div=5)
     * @param left Left operand AD node
     * @param right Right operand AD node
     * @return Result AD node
     */
    llvm::Value* recordADNodeBinary(uint32_t op_type, llvm::Value* left, llvm::Value* right);

    /**
     * Record a unary operation on the AD tape.
     * @param op_type Operation type (sin=6, cos=7, exp=8, log=9, etc.)
     * @param input Input AD node
     * @return Result AD node
     */
    llvm::Value* recordADNodeUnary(uint32_t op_type, llvm::Value* input);

    /**
     * Record a tensor operation on the AD tape.
     * Sets extended fields: tensor_value, saved_tensors, params, shape, ndim.
     * @param op_type Operation type (AD_NODE_CONV2D=19, etc.)
     * @param input1 First input AD node (or null)
     * @param input2 Second input AD node (or null)
     * @param input3 Third input AD node (or null, e.g. V in attention)
     * @param input4 Fourth input AD node (or null, e.g. mask)
     * @param tensor_result Pointer to output tensor elements (double*)
     * @param saved_tensors Array of void* pointers to saved data for backward
     * @param num_saved Number of saved tensors
     * @param shape Pointer to output shape array (int64_t*)
     * @param ndim Number of dimensions
     * @return Result AD node
     */
    llvm::Value* recordADNodeTensor(
        uint32_t op_type,
        llvm::Value* input1, llvm::Value* input2,
        llvm::Value* input3, llvm::Value* input4,
        llvm::Value* tensor_result,
        llvm::Value* saved_tensors, llvm::Value* num_saved,
        llvm::Value* shape, llvm::Value* ndim);

    /**
     * Produce the dense f64 buffer and the parent AD node for one operand of a
     * dense tensor operation (ADR-0002 Position A).
     *
     * Two cases, decided at runtime:
     *
     *  - the operand is ALREADY an AD-node handle carrying a dense buffer (it
     *    came from another dense tensor op): the node and its `tensor_value`
     *    are reused, so a chain of dense ops stays one node per op;
     *  - otherwise the operand is a tensor whose element slots may hold SCALAR
     *    AD-node pointers -- that is how `(gradient f x)` seeds a tensor
     *    differentiation point, and how every scalarizing tensor op publishes
     *    its result.  Each slot is decoded (small integer / live AD node / f64
     *    bit pattern, the same three cases the scalarizing path decodes, with
     *    the residency-first probe rather than a raw address heuristic),
     *    written into a fresh arena buffer, and remembered in an
     *    AD_NODE_TENSOR_PACK node whose backward is the identity scatter.
     *
     * Packing changes the representation of a gradient and never its value.
     *
     * @param existing_node the operand's AD node, or null if it has none
     * @param elems      i64-typed pointer to the source tensor's element slots
     * @param total      element count
     * @param shape      int64_t* shape array (borrowed from the source tensor)
     * @param ndim       number of dimensions
     * @param out_dense  receives the f64 buffer the dense kernel must read
     * @param name       IR name prefix for the emitted blocks
     * @return the parent AD node for this operand, or nullptr on failure
     */
    llvm::Value* emitDenseTensorOperand(llvm::Value* existing_node,
                                        llvm::Value* elems, llvm::Value* total,
                                        llvm::Value* shape, llvm::Value* ndim,
                                        llvm::Value** out_dense,
                                        const std::string& name);

    /**
     * Record an opaque scalar primitive with an externally supplied VJP.
     * `inputs` is an arena-owned ad_node_t* array of `input_count` entries and
     * `custom_vjp` is an arena-owned eshkol_custom_vjp_t whose inputs field
     * refers to that array. The descriptor is saved in saved_tensors[0].
     */
    llvm::Value* recordADNodeCustom(llvm::Value* value,
                                    llvm::Value* inputs,
                                    llvm::Value* input_count,
                                    llvm::Value* custom_vjp);

    /**
     * Accumulate a tensor gradient onto an AD node's tensor_gradient field.
     * If tensor_gradient is NULL, allocates and zero-fills it first.
     * @param node_ptr Pointer to AD node
     * @param grad_tensor Pointer to gradient tensor (double*)
     * @param num_elements Number of elements in the gradient tensor
     */
    void accumulateTensorGradient(llvm::Value* node_ptr,
                                  llvm::Value* grad_tensor,
                                  llvm::Value* num_elements);

    /**
     * Create a constant AD node (leaf node with no dependencies).
     * @param value The constant value
     * @return AD node
     */
    llvm::Value* createADConstant(llvm::Value* value);

    /**
     * Create a variable AD node (input to gradient computation).
     * @param value The variable value
     * @param var_index Index of this variable
     * @return AD node
     */
    llvm::Value* createADVariable(llvm::Value* value, size_t var_index);

    /**
     * Load input node 1 from an AD node.
     * @param node_ptr Pointer to AD node
     * @return Input node 1 pointer
     */
    llvm::Value* loadNodeInput1(llvm::Value* node_ptr);

    /**
     * Load input node 2 from an AD node.
     * @param node_ptr Pointer to AD node
     * @return Input node 2 pointer
     */
    llvm::Value* loadNodeInput2(llvm::Value* node_ptr);

    // === High-level AD Operations ===

    /**
     * Compute gradient: (grad func args...)
     * @param op The gradient operation AST node
     * @return Gradient value or vector
     */
    llvm::Value* gradient(const eshkol_operations_t* op);

    /** ESH-0394: the reverse-mode `gradient` implementation, run whenever the
     *  exact tier declines. Unchanged from the pre-exact-tier `gradient()`. */
    llvm::Value* gradientJetPath(const eshkol_operations_t* op);

    /**
     * Compute Jacobian matrix: (jacobian func args...)
     * @param op The Jacobian operation AST node
     * @return Jacobian matrix as tensor
     */
    llvm::Value* jacobian(const eshkol_operations_t* op);

    /**
     * Compute derivative (forward-mode AD): (derivative func point)
     * @param op The derivative operation AST node
     * @return Derivative value as double
     */
    llvm::Value* derivative(const eshkol_operations_t* op);

    /**
     * Compute Hessian matrix (second derivatives): (hessian func args...)
     * @param op The Hessian operation AST node
     * @return Hessian matrix as tensor
     */
    llvm::Value* hessian(const eshkol_operations_t* op);

    /** ESH-0394: the forward-over-forward / matrix `hessian` implementation, run
     *  whenever the exact tier declines. Unchanged from the pre-exact-tier
     *  `hessian()`. */
    llvm::Value* hessianJetPath(const eshkol_operations_t* op);

    /**
     * Compute divergence (trace of Jacobian): (divergence func args...)
     * @param op The divergence operation AST node
     * @return Scalar divergence value
     */
    llvm::Value* divergence(const eshkol_operations_t* op);

    /**
     * Compute curl (3D vector field rotation): (curl func args...)
     * @param op The curl operation AST node
     * @return 3D vector as tensor
     */
    llvm::Value* curl(const eshkol_operations_t* op);

    /**
     * Compute Laplacian (trace of Hessian): (laplacian func args...)
     * @param op The Laplacian operation AST node
     * @return Scalar Laplacian value
     */
    llvm::Value* laplacian(const eshkol_operations_t* op);

    /**
     * Compute directional derivative: (directional-derivative func point direction)
     * @param op The directional derivative operation AST node
     * @return Scalar directional derivative
     */
    llvm::Value* directionalDerivative(const eshkol_operations_t* op);

    // === Capture Resolution (for calculus operators) ===

    /**
     * Load captured variable arguments for an autodiff function call whose
     * only user parameter is the first one.
     * @param func_ptr The function to load captures for
     * @param context_name Debug label for error messages
     * @param func_ast The differentiand expression func_ptr was resolved from
     * @return Vector of capture Value* arguments
     */
    std::vector<llvm::Value*> loadCapturesForAutodiff(
        llvm::Function* func_ptr,
        const std::string& context_name,
        const eshkol_ast_t* func_ast);

    /**
     * Append captured variable arguments to a gradient function call. The
     * parameters beyond call_args.size() are the capture parameters.
     * @param func_ptr The function to resolve captures for
     * @param call_args Vector to append capture arguments to
     * @param context_label Debug label for error messages
     * @param func_ast The differentiand expression func_ptr was resolved from
     */
    void resolveGradientCaptures(
        llvm::Function* func_ptr,
        std::vector<llvm::Value*>& call_args,
        const std::string& context_label,
        const eshkol_ast_t* func_ast);

    /**
     * Append one capture pointer per capture parameter of a statically
     * resolved differentiand. The single authority for every AD operator's
     * direct call: a named differentiand's captures come from its closure
     * object; an inline lambda's from its free variables' bindings at this
     * site. Every value used belongs to the function being emitted; a
     * capture that cannot be supplied from it is reported with its variable
     * name and source location and fails code generation.
     * @param func_ast The differentiand expression func_ptr was resolved from
     * @param func_ptr The callee
     * @param first_capture_param Index of the callee's first capture parameter
     * @param out Argument vector to append to
     * @param what Operator name for diagnostics
     * @return false if a capture could not be supplied
     */
    bool appendDifferentiandCaptures(
        const eshkol_ast_t* func_ast,
        llvm::Function* func_ptr,
        size_t first_capture_param,
        std::vector<llvm::Value*>& out,
        const std::string& what);

    /**
     * Capture-slot pointers of the closure object a named differentiand
     * evaluates to, in capture-parameter order; empty when the expression
     * does not evaluate to a closure value.
     */
    std::vector<llvm::Value*> differentiandEnvironmentCaptures(
        const eshkol_ast_t* func_ast,
        llvm::Function* func_ptr,
        size_t first_capture_param);

    /** Higher-order gradient: (gradient f) → closure */
    llvm::Value* gradientHigherOrder(const eshkol_operations_t* op);

    /**
     * Give a gradient result the shape of the point it was taken at
     * (runtime helper eshkol_gradient_in_point_shape): a rank-k tensor point
     * yields a rank-k gradient tensor over the same row-major partials. Every
     * gradient exit routes its result through this one rule.
     */
    llvm::Value* gradientInPointShape(llvm::Value* result, llvm::Value* point);

    /**
     * Emit the exact-AD gradient of a RUNTIME closure value at an
     * already-evaluated, tagged runtime point. Shared by the direct
     * runtime-parameter path in gradient() and the higher-order closure body
     * in gradientHigherOrder(), so every surface that accepts a first-class /
     * wrapped / curried loss computes the identical exact gradient (forward-mode
     * dual per coordinate for scalar/vector points, reverse-mode tape for tensor
     * points) rather than a finite-difference approximation. The point is
     * normalized (cons-list → Scheme vector) internally and dispatched on the
     * callable's recovered input arity. Returns the tagged gradient value, or
     * nullptr on failure. Emits into the current insert point and leaves it at
     * the merge block.
     */
    llvm::Value* emitRuntimeClosureGradient(llvm::Value* closure_val,
                                            llvm::Value* point_val);

    /**
     * Emit a runtime diagnostic for a vector-valued gradient target and abort.
     *
     * `gradient` is defined for scalar-valued functions ℝⁿ→ℝ. A loss body that
     * applies scalar arithmetic to the WHOLE point (elementwise tensor
     * semantics) can return a length-`len` tensor (ℝⁿ→ℝᵐ, m>1), for which the
     * gradient is undefined — the Jacobian is the right object. Rather than
     * silently returning zeros or dereferencing an unwritten gradient slot,
     * print a clear message naming `jacobian` and abort. Emits `fprintf` +
     * `abort` + `unreachable`; the caller must NOT add a terminator after it.
     */
    void emitVectorValuedGradientError(llvm::Value* len);

    /**
     * Resolve an AD operator's differentiand to a runtime CALLABLE tagged value
     * by EVALUATING the function expression, not by pattern-matching the shape
     * of the LLVM value a name happens to be bound to.
     *
     * The higher-order AD forms need a first-class callable whenever the
     * differentiand is not a compile-time-known llvm::Function* — i.e. whenever
     * it is a *value*: a variable bound to a closure returned by `(derivative
     * f)` / `(gradient f)`, a function parameter, an element pulled out of a
     * list, or a nested `(derivative (derivative f))` whose operand is itself
     * an operation. Historically each call site re-implemented this as (a) a
     * hard gate on `func_ast->type == ESHKOL_VAR`, then (b) a whitelist of
     * accepted llvm::Value subclasses (Argument / AllocaInst / LoadInst /
     * GlobalVariable). Both halves classify by the wrong thing: the binding's
     * storage class is an artifact of where the compiler happened to put it,
     * and the whitelist cannot — even in principle — cover an operand that has
     * no name at all.
     *
     * The language already has exactly one authority on "what does this
     * expression evaluate to": the ordinary expression codegen. This routes
     * through it and then coerces the result to a tagged value, so every
     * expression shape resolves through the same path. Emits at the CURRENT
     * insert point (the operand must be evaluated where the AD form appears,
     * exactly once) and leaves the insert point where the callback left it.
     *
     * @param func_ast the differentiand expression (any AST shape).
     * @param what operator name used in the diagnostic (e.g. "derivative").
     * @return a tagged value expected to carry ESHKOL_VALUE_CALLABLE, or
     *         nullptr if the expression could not be evaluated to one.
     */
    bool differentiandIsVariadic(const eshkol_ast_t* func_ast) const;
    llvm::Value* resolveDifferentiandClosure(const eshkol_ast_t* func_ast,
                                             const char* what);

    /** Higher-order derivative: (derivative f) → closure */
    llvm::Value* derivativeHigherOrder(const eshkol_operations_t* op);

    /** Monolith derivative fallback (runtime function parameter dispatch) */
    llvm::Value* codegenDerivativeMonolith(const eshkol_operations_t* op);

    // === Arbitrary-order Taylor-tower AD (ESH-0186, P1) ===
    // (taylor f x k) -> list of K+1 coefficients; (derivative-n f x k) -> k!*c[k].
    // Both reuse codegenDerivativeMonolith's call/capture machinery; the tower
    // mode below re-points seedForwardAndPush / popAndExtractForward at the
    // heap-tower runtime kernel (lib/core/runtime_taylor.c) instead of the jet.
    llvm::Value* taylorSeries(const eshkol_operations_t* op);  // ESHKOL_TAYLOR_OP
    /**
     * Compute (derivative-n f x k): the k-th derivative of f at x via the
     * arbitrary-order Taylor tower. Attempts P2 compile-time-K
     * monomorphization (tryMonomorphizedTaylor) when k is a literal integer,
     * else falls back to the P1 runtime heap-tower path (taylorApiCore).
     * @param op The ESHKOL_DERIVATIVE_N_OP AST node (function, point, order)
     * @return Scalar derivative value (k! * c[k])
     */
    llvm::Value* derivativeN(const eshkol_operations_t* op);   // ESHKOL_DERIVATIVE_N_OP
    /** ADR-0027: call a field on a point slot for a nested vector-point operator. */
    llvm::Value* emitNestedFieldCall(llvm::Function* func_ptr, llvm::Value* closure_val,
                                     const eshkol_ast* fn_ast, uint64_t arity,
                                     llvm::Value* point_slot, const char* what);
    /** ADR-0027: finish a composed vector operator in the runtime's generic
     *  arithmetic when its sub-result holds carriers (see the definition). */
    void emitCarrierCombinatorFork(llvm::Value* sub_tagged, llvm::Value* extra_tagged,
                                   const char* runtime_fn, llvm::Value*& gen_value,
                                   llvm::BasicBlock*& gen_exit);
    /** ADR-0027: the Hessian at a vector point as nested forward passes (levels). */
    llvm::Value* emitNestedHessian(llvm::Function* func_ptr, llvm::Value* closure_val,
                                   const eshkol_ast* fn_ast, uint64_t arity,
                                   llvm::Value* point_tagged);
    /** ADR-0057: the gradient at a collection point as forward columns (levels when nested). */
    llvm::Value* emitForwardColumnGradient(llvm::Function* func_ptr, llvm::Value* closure_val,
                                           const eshkol_ast* fn_ast, uint64_t arity,
                                           llvm::Value* point_tagged);
    /** ADR-0057: i1, a differentiation pass is live or the point carries a carrier. */
    llvm::Value* emitPassLiveAt(llvm::Value* point_tagged);
    /** Selects which tower-API extraction mode a taylorApiCore call performs. */
    enum class TowerMode { NONE, DERIV_N, COEFFS };
    /** Current tower-API mode; only meaningful while a tower-API call (taylor/derivative-n) is in progress. */
    TowerMode adTowerMode_ = TowerMode::NONE;   // set only during a tower-API call
    /** Requested Taylor-tower order k (as an i32 runtime value) for the in-progress tower-API call. */
    llvm::Value* adTowerOrder_ = nullptr;       // i32 requested order k (runtime value)
    /**
     * ADR-0027: every AD operator opens its own pass. The tower mode of an
     * enclosing pass is set while that pass's differentiand is emitted, so an
     * operator written inside it must not inherit the mode; each operator entry
     * point clears it for its own emission and restores it on exit.
     */
    struct PassModeScope {
        AutodiffCodegen& owner;
        TowerMode saved_mode;
        llvm::Value* saved_order;
        explicit PassModeScope(AutodiffCodegen& o)
            : owner(o), saved_mode(o.adTowerMode_), saved_order(o.adTowerOrder_) {
            o.adTowerMode_ = TowerMode::NONE;
            o.adTowerOrder_ = nullptr;
        }
        ~PassModeScope() {
            owner.adTowerMode_ = saved_mode;
            owner.adTowerOrder_ = saved_order;
        }
        PassModeScope(const PassModeScope&) = delete;
        PassModeScope& operator=(const PassModeScope&) = delete;
    };
    /** ESH-0394 (runtime-property redesign): a one-shot override consumed by the
     *  very next point-evaluation inside codegenDerivativeMonolith(). Exactness
     *  is decided by the CARRIER at run time, not by a static proof that the
     *  point expression is side-effect-free -- so tryExactTowerRoute() no longer
     *  requires the point to be re-evaluable; it evaluates the point ONCE (to
     *  decide the runtime gate) and, when the exact arm is taken, hands that
     *  already-computed tagged value in here instead of asking
     *  codegen_ast_callback_ to evaluate the point AST a second time. Cleared by
     *  the first read. Null means "no override -- evaluate the point AST as
     *  usual", which is every call site except the exact tier's own arm. */
    llvm::Value* exactTierPrecomputedPoint_ = nullptr;
    // Shared seed+call+extract core for the tower API and the nested-derivative
    // rewrite. `order_i32` is the requested order; `mode` selects extraction.
    llvm::Value* taylorApiCore(const struct eshkol_ast* function_ast,
                               const struct eshkol_ast* point_ast,
                               llvm::Value* order_i32, TowerMode mode);
    // Detect a pure repeated-univariate `derivative` chain
    // (derivative (lambda (z1) (derivative (lambda (z2) ... base ...) z1)) x)
    // of total depth D. Returns D and the innermost base function + outermost
    // point when the whole chain threads a single variable; 0 otherwise. Used to
    // route depth>=3 nests (which the 2-level jet returns 0 for, ESH-0118)
    // through the arbitrary-order tower while leaving depth<=2 on the jet.
    int detectPureDerivChain(const eshkol_operations_t* op,
                             const struct eshkol_ast** innermost_func,
                             const struct eshkol_ast** outer_point);

    // === P2 compile-time-K monomorphization (ESH-0187) ===
    // When the requested order K is a compile-time literal and `function_ast`
    // is a single-parameter lambda (or a VAR naming a single-arg top-level
    // define) whose body is a pure arithmetic expression tree over the
    // primitives in taylor_recurrences.def, emit the whole Taylor tower as
    // fully-unrolled, branch-free, heap-free straight-line SSA IR (explicit
    // llvm.fma.f64 in the same reduction order as the runtime kernel, so the
    // result is bit-for-bit reconcilable with the runtime tier -- design
    // sections 6/6a). Returns the packed result (a double for DERIV_N, a
    // coefficient list for COEFFS) on success, or nullptr to fall back to the
    // unchanged P1 runtime heap-tower path (taylorApiCore).
    llvm::Value* tryMonomorphizedTaylor(const struct eshkol_ast* function_ast,
                                        const struct eshkol_ast* point_ast,
                                        int K, TowerMode mode);

    // === Tape Management ===

    /**
     * Create a new AD tape.
     * @return Tape pointer
     */
    llvm::Value* createTape();

    /**
     * Run backpropagation on tape.
     * @param tape The tape to backpropagate
     * @param output_node The output node to differentiate from
     */
    void backpropagate(llvm::Value* tape, llvm::Value* output_node);

    // === Dual Number Math Operations ===
    // These implement chain rule for various math functions

    /**
     * Sine of dual number: (sin(a), a' * cos(a))
     */
    llvm::Value* dualSin(llvm::Value* dual);

    /**
     * Cosine of dual number: (cos(a), -a' * sin(a))
     */
    llvm::Value* dualCos(llvm::Value* dual);

    /**
     * Exponential of dual number: (exp(a), a' * exp(a))
     */
    llvm::Value* dualExp(llvm::Value* dual);

    /**
     * Natural log of dual number: (log(a), a' / a)
     */
    llvm::Value* dualLog(llvm::Value* dual);

    /**
     * Square root of dual number: (sqrt(a), a' / (2 * sqrt(a)))
     */
    llvm::Value* dualSqrt(llvm::Value* dual);

    /**
     * Power of dual number: (a^b, a^b * (b' * ln(a) + b * a' / a))
     * For constant exponent: (a^n, n * a^(n-1) * a')
     */
    llvm::Value* dualPow(llvm::Value* dual_base, llvm::Value* dual_exp);

    /**
     * Tangent of dual number: (tan(a), a' / cos²(a))
     */
    llvm::Value* dualTan(llvm::Value* dual);

    /**
     * Arc sine of dual number: (asin(a), a' / sqrt(1 - a²))
     */
    llvm::Value* dualAsin(llvm::Value* dual);

    /**
     * Arc cosine of dual number: (acos(a), -a' / sqrt(1 - a²))
     */
    llvm::Value* dualAcos(llvm::Value* dual);

    /**
     * Arc tangent of dual number: (atan(a), a' / (1 + a²))
     */
    llvm::Value* dualAtan(llvm::Value* dual);

    /**
     * Absolute value of dual number: (|a|, a' * sign(a))
     */
    llvm::Value* dualAbs(llvm::Value* dual);

    /**
     * Negation of dual number: (-a, -a')
     */
    llvm::Value* dualNeg(llvm::Value* dual);

    /**
     * Hyperbolic sine: (sinh(a), a' * cosh(a))
     */
    llvm::Value* dualSinh(llvm::Value* dual);

    /**
     * Hyperbolic cosine: (cosh(a), a' * sinh(a))
     */
    llvm::Value* dualCosh(llvm::Value* dual);

    /**
     * Hyperbolic tangent: (tanh(a), a' * sech²(a))
     */
    llvm::Value* dualTanh(llvm::Value* dual);

    /**
     * Inverse hyperbolic sine: (asinh(a), a' / sqrt(1 + a²))
     */
    llvm::Value* dualAsinh(llvm::Value* dual);

    /**
     * Inverse hyperbolic cosine: (acosh(a), a' / sqrt(a² - 1))
     */
    llvm::Value* dualAcosh(llvm::Value* dual);

    /**
     * Inverse hyperbolic tangent: (atanh(a), a' / (1 - a²))
     */
    llvm::Value* dualAtanh(llvm::Value* dual);

    /**
     * Base-10 logarithm: (log10(a), a' / (a * ln(10)))
     */
    llvm::Value* dualLog10(llvm::Value* dual);

    /**
     * Base-2 logarithm: (log2(a), a' / (a * ln(2)))
     */
    llvm::Value* dualLog2(llvm::Value* dual);

    /**
     * Base-2 exponential: (exp2(a), a' * exp2(a) * ln(2))
     */
    llvm::Value* dualExp2(llvm::Value* dual);

    /**
     * Cube root: (cbrt(a), a' / (3 * cbrt(a)²))
     */
    llvm::Value* dualCbrt(llvm::Value* dual);

    // === ML Activation Function Dual Number Operations ===

    /**
     * ReLU of dual number: (max(0, a), a > 0 ? a' : 0)
     */
    llvm::Value* dualRelu(llvm::Value* dual);

    /**
     * Sigmoid of dual number: (σ(a), a' * σ(a) * (1 - σ(a)))
     */
    llvm::Value* dualSigmoid(llvm::Value* dual);

    /**
     * GELU of dual number (Gaussian Error Linear Unit)
     * Uses approximate formula: x * σ(1.702 * x)
     */
    llvm::Value* dualGelu(llvm::Value* dual);

    /**
     * Leaky ReLU of dual number: (a > 0 ? a : α*a, a > 0 ? a' : α*a')
     * @param dual The input dual number
     * @param alpha The negative slope (typically 0.01)
     */
    llvm::Value* dualLeakyRelu(llvm::Value* dual, double alpha = 0.01);

    /**
     * SiLU (Swish) of dual number: (a * σ(a), a' * (σ(a) + a * σ(a) * (1 - σ(a))))
     */
    llvm::Value* dualSilu(llvm::Value* dual);

    /**
     * Square of dual number: (a², 2 * a * a')
     */
    llvm::Value* dualSquare(llvm::Value* dual);

    /**
     * Maximum of two dual numbers: (max(a,b), a > b ? a' : b')
     */
    llvm::Value* dualMax(llvm::Value* dual_a, llvm::Value* dual_b);

    /**
     * Minimum of two dual numbers: (min(a,b), a < b ? a' : b')
     */
    llvm::Value* dualMin(llvm::Value* dual_a, llvm::Value* dual_b);

    // === Tape Management ===
    // These enable nested gradient computations via a tape stack

    /**
     * Push current tape context and activate a new tape.
     * @param new_tape The new tape to activate
     */
    void pushTapeContext(llvm::Value* new_tape);

    /**
     * Pop tape context, restoring the previous tape.
     */
    void popTapeContext();

    /**
     * Get the outer tape (for nested gradient access).
     * @return Outer tape pointer, or null if not nested
     */
    llvm::Value* getOuterTape();

    /**
     * Check if currently in a nested gradient context.
     * @return i1 value (true if nested)
     */
    llvm::Value* isNested();

    /**
     * Create AD constant node on a specific tape.
     * @param tape_ptr The tape to add to
     * @param value The constant value
     * @return AD node pointer
     */
    llvm::Value* createADConstantOnTape(llvm::Value* tape_ptr, llvm::Value* value);

    /**
     * Record binary operation on a specific tape.
     * Used for double backward computations.
     */
    llvm::Value* recordADNodeBinaryOnTape(llvm::Value* tape_ptr, uint32_t op_type,
                                           llvm::Value* left_node, llvm::Value* right_node);

    // === AD Node Helpers ===

    /**
     * Load the value field from an AD node.
     */
    llvm::Value* loadNodeValue(llvm::Value* node_ptr);

    /**
     * Load the gradient field from an AD node.
     */
    llvm::Value* loadNodeGradient(llvm::Value* node_ptr);
    // Read the exact sidecar when a mixed Taylor/reverse node has one; falls
    // back to the node's ordinary double gradient otherwise.
    llvm::Value* loadNodeGradientTagged(llvm::Value* node_ptr);

    /**
     * Store a gradient value to an AD node.
     */
    void storeNodeGradient(llvm::Value* node_ptr, llvm::Value* gradient);

    /**
     * Accumulate gradient (add to existing gradient).
     */
    void accumulateGradient(llvm::Value* node_ptr, llvm::Value* gradient_to_add);

    /**
     * Helper: emit a residency-checked "is this element bit pattern a live AD
     * tape node?" probe (i1 result).
     *
     * A tensor element slot holds either an f64 bit pattern or a pointer to the
     * tape node standing in for that element, and the two overlap: every
     * subnormal double has a zero IEEE-754 exponent field and a bit pattern
     * below the user-space pointer ceiling. Deciding by loading `node->type`
     * through the candidate faults exactly when the candidate is not a pointer,
     * so the decision is delegated to `eshkol_ad_node_probe`, which confirms the
     * arena owns the address before reading anything through it.
     *
     * @param elem_bits   i64 element bit pattern.
     * @param expect_type required ad_node_type value, or -1 for any plausible tag.
     */
    llvm::Value* emitAdNodeProbe(llvm::Value* elem_bits, int32_t expect_type);

private:
    CodegenContext& ctx_;
    TaggedValueCodegen& tagged_;
    MemoryCodegen& mem_;

    // Node ID counter for AD graph nodes
    uint64_t next_node_id_ = 0;

    // Helper: Get arena pointer from global
    llvm::Value* getArenaPtr();
    llvm::Value* createADVariableInArena(llvm::Value* value, llvm::Value* owner_arena);

    // Helper: Get or declare math function
    llvm::Function* getMathFunc(const std::string& name);

    // Helper: Propagate gradient from a node to its inputs based on operation type
    void propagateGradient(llvm::Value* node_ptr);

    // References to function table (for sin, cos, exp, etc.)
    std::unordered_map<std::string, llvm::Function*>* function_table_ = nullptr;

    // Symbol tables for variable/capture lookup
    std::unordered_map<std::string, llvm::Value*>* symbol_table_ = nullptr;
    std::unordered_map<std::string, llvm::Value*>* global_symbol_table_ = nullptr;

    // REPL mode flag pointer
    bool* repl_mode_enabled_ = nullptr;

    // Callbacks for AST codegen and function resolution
    void* callback_context_ = nullptr;

    // Callback types
    using CodegenASTCallback = llvm::Value* (*)(const eshkol_ast_t*, void*);
    CodegenASTCallback codegen_ast_callback_ = nullptr;

    using ResolveLambdaCallback = llvm::Value* (*)(const eshkol_ast_t*, size_t, void*);
    ResolveLambdaCallback resolve_lambda_callback_ = nullptr;
    using VariadicLookupCallback = bool (*)(const char*, void*);
    VariadicLookupCallback variadic_lookup_callback_ = nullptr;

    // Pack/unpack helpers that delegate to main codegen
    using PackDualCallback = llvm::Value* (*)(llvm::Value*, llvm::Value*, void*);
    PackDualCallback pack_dual_callback_ = nullptr;

    using UnpackDualCallback = std::pair<llvm::Value*, llvm::Value*> (*)(llvm::Value*, void*);
    UnpackDualCallback unpack_dual_callback_ = nullptr;

    using PackDualToTaggedCallback = llvm::Value* (*)(llvm::Value*, void*);
    PackDualToTaggedCallback pack_dual_to_tagged_callback_ = nullptr;

    using UnpackDualFromTaggedCallback = llvm::Value* (*)(llvm::Value*, void*);
    UnpackDualFromTaggedCallback unpack_dual_from_tagged_callback_ = nullptr;

    using PackInt64Callback = llvm::Value* (*)(llvm::Value*, bool, void*);
    PackInt64Callback pack_int64_callback_ = nullptr;

    // TypedValue conversion callback - converts raw LLVM values to tagged
    using TypedValueToTaggedCallback = llvm::Value* (*)(llvm::Value*, void*);
    TypedValueToTaggedCallback typed_value_to_tagged_callback_ = nullptr;

    // Closure captures loading callback for autodiff functions
    using LoadCapturesCallback = void (*)(llvm::Function*, const std::string&,
                                          std::vector<llvm::Value*>&, void*);
    LoadCapturesCallback load_captures_callback_ = nullptr;

    // Backward pass codegen callback (for recursive gradient)
    using BackwardCallback = void (*)(llvm::Value*, llvm::Value*, void*);
    BackwardCallback backward_callback_ = nullptr;

    // REPL state references (for cross-evaluation function resolution)
    std::mutex* repl_mutex_ = nullptr;
    std::unordered_map<std::string, std::vector<std::string>>* repl_lambda_captures_ = nullptr;
    std::unordered_map<std::string, uint64_t>* repl_symbol_addresses_ = nullptr;

    // Current tape pointer for AD operations (runtime state)
    llvm::Value* current_tape_ptr_ = nullptr;

public:
    /**
     * Set function table reference (for math functions).
     */
    void setFunctionTable(std::unordered_map<std::string, llvm::Function*>* table) {
        function_table_ = table;
    }

    /**
     * Set symbol table references for variable/capture lookup.
     */
    void setSymbolTables(
        std::unordered_map<std::string, llvm::Value*>* symbol_table,
        std::unordered_map<std::string, llvm::Value*>* global_symbol_table
    ) {
        symbol_table_ = symbol_table;
        global_symbol_table_ = global_symbol_table;
    }

    /**
     * Set REPL mode flag pointer.
     */
    void setReplMode(bool* repl_mode) {
        repl_mode_enabled_ = repl_mode;
    }

    /**
     * Set callback for general AST code generation.
     */
    void setCodegenASTCallback(CodegenASTCallback callback, void* context) {
        codegen_ast_callback_ = callback;
        callback_context_ = context;
    }

    /**
     * Set callback for resolving lambda functions.
     */
    void setResolveLambdaCallback(ResolveLambdaCallback callback) {
        resolve_lambda_callback_ = callback;
    }

    /** Set the callback answering whether a name is bound to a rest-parameter procedure. */
    void setVariadicLookupCallback(VariadicLookupCallback callback) {
        variadic_lookup_callback_ = callback;
    }

    /**
     * Set dual number pack/unpack callbacks.
     */
    void setDualCallbacks(
        PackDualCallback pack_dual,
        UnpackDualCallback unpack_dual,
        PackDualToTaggedCallback pack_dual_to_tagged,
        UnpackDualFromTaggedCallback unpack_dual_from_tagged,
        PackInt64Callback pack_int64
    ) {
        pack_dual_callback_ = pack_dual;
        unpack_dual_callback_ = unpack_dual;
        pack_dual_to_tagged_callback_ = pack_dual_to_tagged;
        unpack_dual_from_tagged_callback_ = unpack_dual_from_tagged;
        pack_int64_callback_ = pack_int64;
    }

    /**
     * Set typed value conversion callback.
     */
    void setTypedValueCallback(TypedValueToTaggedCallback callback) {
        typed_value_to_tagged_callback_ = callback;
    }

    /**
     * Set closure captures loading callback.
     */
    void setLoadCapturesCallback(LoadCapturesCallback callback) {
        load_captures_callback_ = callback;
    }

    /**
     * Set backward pass callback for recursive gradient.
     */
    void setBackwardCallback(BackwardCallback callback) {
        backward_callback_ = callback;
    }

    /**
     * Set REPL state references for cross-evaluation function resolution.
     */
    void setReplState(
        std::mutex* mutex,
        std::unordered_map<std::string, std::vector<std::string>>* lambda_captures,
        std::unordered_map<std::string, uint64_t>* symbol_addresses
    ) {
        repl_mutex_ = mutex;
        repl_lambda_captures_ = lambda_captures;
        repl_symbol_addresses_ = symbol_addresses;
    }

    /**
     * Set/get current tape pointer for AD operations.
     */
    void setCurrentTapePtr(llvm::Value* tape) { current_tape_ptr_ = tape; }
    llvm::Value* getCurrentTapePtr() const { return current_tape_ptr_; }

    // ═══════════════════════════════════════════════════════════════════════
    // CALCULUS EXTRACTION INFRASTRUCTURE
    // Added for moving calculus codegen from llvm_codegen.cpp into this module.
    // Follows the same pattern as setFunctionTable, setSymbolTables, etc.
    // ═══════════════════════════════════════════════════════════════════════

    /** Closure call callback — dispatches runtime closure calls */
    using ClosureCallCallback = llvm::Value* (*)(llvm::Value*, const std::vector<llvm::Value*>&, const char*, void*);
    /** Set the closure call callback used to dispatch runtime closure calls. */
    void setClosureCallCallback(ClosureCallCallback callback) {
        closure_call_callback_ = callback;
    }

    /** Runtime-closure arity spread for gradients.
     *
     * Calls a runtime closure with its own declared number of scalar arguments,
     * taken from a gradient's dual-element array; arity 0/1 and the variadic
     * sentinel get the whole point as one vector argument, and an arity above
     * the supported ceiling raises. The dispatch is emitted once per module,
     * out of line (getOrCreateGradSpreadHelper in llvm_codegen.cpp) — inlining
     * one fully expanded closure call per arity at every gradient site cost
     * ~1.03M lines of stdlib IR and pushed Windows compiles over the CI budget.
     *
     * Arguments: (closure, whole-point vector, dual-element array, declared
     * arity, context).
     */
    using GradientSpreadCallCallback = llvm::Value* (*)(llvm::Value*, llvm::Value*,
                                                        llvm::Value*, llvm::Value*, void*);
    /** Set the out-of-line gradient arity-spread callback. */
    void setGradientSpreadCallCallback(GradientSpreadCallCallback callback) {
        gradient_spread_call_callback_ = callback;
    }

    /** Function arity table — maps function name to parameter count */
    void setFunctionArityTable(std::unordered_map<std::string, uint64_t>* table) {
        function_arity_table_ = table;
    }

    /** Nested function captures map — maps function name to capture variable names */
    void setNestedFunctionCaptures(std::unordered_map<std::string, std::vector<std::string>>* captures) {
        nested_function_captures_ = captures;
    }

    /** Function body-AST table — maps a defined function name to its source body
     *  AST. Used so that a NAMED function passed by var to an AD operator (e.g.
     *  (gradient L x)) can run the same SOURCE-AST tensor-flow analysis that an
     *  inline lambda gets, instead of the coarse IR substring scan that scalar
     *  arithmetic's runtime tensor-dispatch helpers falsely trip (ESH-0078). */
    void setFunctionBodyAstTable(std::unordered_map<std::string, const eshkol_ast_t*>* table) {
        function_body_ast_ = table;
    }

    /** Function definition-AST table -- maps a defined function name to its
     *  full DEFINE node (parameters + body), so a NAMED single-argument
     *  function passed by var to (derivative-n f x K)/(taylor f x K) can be
     *  resolved to its (param, body) for P2 compile-time-K monomorphization
     *  (ESH-0187). */
    void setFunctionDefAstTable(std::unordered_map<std::string, const eshkol_ast_t*>* table) {
        function_def_ast_ = table;
    }

    /** Get arena-allocate-closure-with-header function declaration */
    using GetClosureAllocFunc = llvm::Function* (*)(void*);
    /** Set the callback used to obtain the arena-allocate-closure-with-header function declaration. */
    void setGetClosureAllocFunc(GetClosureAllocFunc func) {
        get_closure_alloc_func_ = func;
    }

    /** Binding codegen pointer (for TCO context save/restore in higher-order gradient) */
    void setBindingCodegen(void* binding) {
        binding_opaque_ = binding;
    }

    // Private helpers for vector calculus
    llvm::Value* createNullVectorTensor(llvm::Value* dimension);
    /**
     * Extract element `indices` from an N-dimensional tensor's element
     * array, computing the linear offset via row-major strides over the
     * tensor's dims field. Elements are stored as int64 bit patterns and
     * bitcast back to double on load.
     * @param tensor_ptr Pointer to the tensor struct
     * @param indices Per-dimension indices (e.g. [row, col] for a Jacobian)
     * @return The element value as a double
     */
    llvm::Value* extractTensorElement(llvm::Value* tensor_ptr, std::vector<llvm::Value*> indices);
    /**
     * Convenience wrapper over extractTensorElement for 2D tensors
     * (Jacobian/Hessian matrices): extracts J[row_idx, col_idx].
     * @param jacobian_ptr Pointer to the 2D tensor
     * @param row_idx Row index
     * @param col_idx Column index
     * @param n Matrix dimension (unused by the current implementation, kept for callers)
     * @return The element value as a double
     */
    llvm::Value* extractJacobianElement(llvm::Value* jacobian_ptr, llvm::Value* row_idx, llvm::Value* col_idx, llvm::Value* n);

private:
    // Calculus extraction state
    int gradient_ho_counter_ = 0;
    int derivative_ho_counter_ = 0;
    void* binding_opaque_ = nullptr;
    ClosureCallCallback closure_call_callback_ = nullptr;
    GradientSpreadCallCallback gradient_spread_call_callback_ = nullptr;
    std::unordered_map<std::string, uint64_t>* function_arity_table_ = nullptr;
    std::unordered_map<std::string, const eshkol_ast_t*>* function_body_ast_ = nullptr;
    std::unordered_map<std::string, const eshkol_ast_t*>* function_def_ast_ = nullptr;
    std::unordered_map<std::string, std::vector<std::string>>* nested_function_captures_ = nullptr;
    GetClosureAllocFunc get_closure_alloc_func_ = nullptr;
};

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
#endif // ESHKOL_BACKEND_AUTODIFF_CODEGEN_H
