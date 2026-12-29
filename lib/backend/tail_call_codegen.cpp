/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * TailCallCodegen implementation
 *
 * Provides tail call optimization infrastructure for the Eshkol compiler.
 * This module offers:
 * - Utilities for marking LLVM calls as tail calls
 * - Trampoline runtime for bounded-stack closure calls
 * - Future: tail position detection for automatic TCO
 *
 * The implementation is designed to integrate with existing codegen modules
 * without breaking changes, allowing gradual adoption of TCO.
 */

#include "clause_body.h"
#include <eshkol/core/ast_routing.h>
#include <eshkol/backend/tail_call_codegen.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <llvm/IR/Constants.h>
#include <cstdio>

namespace eshkol {

/**
 * @brief Construct the tail-call codegen helper bound to the shared codegen
 *        context, tagged-value helper, and memory codegen helper.
 */
TailCallCodegen::TailCallCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged, MemoryCodegen& mem)
    : ctx_(ctx)
    , tagged_(tagged)
    , mem_(mem) {
    eshkol_debug("TailCallCodegen initialized");
}

// === Tail Position Detection ===
// These functions determine if an expression is in tail position,
// which is required for safe tail call optimization.

/**
 * @brief Determine whether an AST node is in tail position relative to its
 *        parent expression.
 *
 * A node with no parent is treated as the top-level body expression and is
 * always in tail position; otherwise the parent must be an operation node
 * whose tail-context rules are delegated to isOperationInTailPosition().
 */
bool TailCallCodegen::isTailPosition(const eshkol_ast_t* ast, const eshkol_ast_t* parent) const {
    if (!ast) return false;

    // Top-level expression in function body is in tail position
    if (!parent) return true;

    // Only operations can be in tail position
    if (parent->type != ESHKOL_OP) {
        return false;
    }

    // Check if ast is in tail position within parent operation
    if (ast->type == ESHKOL_OP) {
        return isOperationInTailPosition(&ast->operation, &parent->operation);
    }

    return false;
}

/**
 * @brief Check whether operation @p op is a direct sub-expression of
 *        @p parent that sits in tail position, per each parent op kind
 *        (if-branches, let/letrec body, lambda body, last sequence
 *        expression). Other parent op kinds never create a tail context.
 */
bool TailCallCodegen::isOperationInTailPosition(const eshkol_operations_t* op,
                                                 const eshkol_operations_t* parent) const {
    if (!parent) return true;

    {
        enum class AstRoute { If, Let, Lambda, Sequence, OtherOperations };
        switch (eshkol::routeAstOperation(parent->op,
            eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_CALL_OP, ESHKOL_DEFINE_OP,
                ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP,
                ESHKOL_COND_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP,
                ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP,
                ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP,
                ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP,
                ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP,
                ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP,
                ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP,
                ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
            >{}
        )) {
        case AstRoute::If:
            for (uint64_t i = 1; i < parent->call_op.num_vars && i < 3; ++i)
                if (parent->call_op.variables[i].type == ESHKOL_OP &&
                    &parent->call_op.variables[i].operation == op) return true;
            return false;

        case AstRoute::Let:
            // Body of let/let*/letrec/letrec* is in tail position
            if (parent->let_op.body && parent->let_op.body->type == ESHKOL_OP) {
                return &parent->let_op.body->operation == op;
            }
            return false;

        case AstRoute::Lambda:
            // Lambda body is in tail position
            if (parent->lambda_op.body && parent->lambda_op.body->type == ESHKOL_OP) {
                return &parent->lambda_op.body->operation == op;
            }
            return false;

        case AstRoute::Sequence:
            // Last expression in sequence is in tail position
            if (parent->sequence_op.num_expressions > 0) {
                size_t last_idx = parent->sequence_op.num_expressions - 1;
                if (parent->sequence_op.expressions &&
                    parent->sequence_op.expressions[last_idx].type == ESHKOL_OP) {
                    return &parent->sequence_op.expressions[last_idx].operation == op;
                }
            }
            return false;

        case AstRoute::OtherOperations:
            // Other operations don't create tail contexts
            return false;
    }
    }
}

// === Tail Call Marking ===
// These functions mark LLVM call instructions for tail call optimization.

/**
 * @brief Set LLVM's tail-call flag on an existing call instruction when it
 *        is known to sit in tail position, so LLVM may reuse the caller's
 *        stack frame. No-op (returns @p call unchanged) otherwise.
 */
llvm::CallInst* TailCallCodegen::markTailCall(llvm::CallInst* call, bool in_tail_position) {
    if (!call) return nullptr;

    if (in_tail_position) {
        // Set the tail call flag
        // LLVM will optimize this to reuse the stack frame when possible
        call->setTailCall(true);
        eshkol_debug("Marked call as tail call");
    }

    return call;
}

/**
 * @brief Emit a call to @p func with the given arguments and immediately
 *        mark it as a tail call.
 */
llvm::Value* TailCallCodegen::createTailCall(llvm::Function* func,
                                              const std::vector<llvm::Value*>& args) {
    llvm::CallInst* call = ctx_.builder().CreateCall(func, args);
    call->setTailCall(true);
    return call;
}

// === Trampoline Support ===
// The trampoline enables bounded-stack deep recursion by using a loop
// instead of stack frames for continuation calls.

/**
 * @brief Test whether a tagged trampoline value is a "bounce" (i.e. carries
 *        BOUNCE_TAG in its top byte), meaning the trampoline loop should
 *        invoke another thunk rather than treating the value as final.
 */
llvm::Value* TailCallCodegen::isBounce(llvm::Value* value) {
    // Check if value has the bounce tag
    // First, extract the int64 data from the tagged value
    llvm::Value* data = tagged_.unpackInt64(value);
    llvm::Value* tag_mask = llvm::ConstantInt::get(ctx_.int64Type(), 0xFF00000000000000ULL);
    llvm::Value* tag = ctx_.builder().CreateAnd(data, tag_mask);
    return ctx_.builder().CreateICmpEQ(
        tag,
        llvm::ConstantInt::get(ctx_.int64Type(), BOUNCE_TAG)
    );
}

/**
 * @brief Recover the thunk pointer packed inside a bounce value by masking
 *        off the tag byte and converting the remaining bits to a pointer.
 */
llvm::Value* TailCallCodegen::extractBounceThunk(llvm::Value* bounce) {
    // Extract the thunk pointer by clearing the tag bits
    // First, extract the int64 data from the tagged value
    llvm::Value* data = tagged_.unpackInt64(bounce);
    llvm::Value* ptr_mask = llvm::ConstantInt::get(ctx_.int64Type(), 0x00FFFFFFFFFFFFFFULL);
    llvm::Value* thunk_int = ctx_.builder().CreateAnd(data, ptr_mask);
    return ctx_.builder().CreateIntToPtr(thunk_int, ctx_.ptrType());
}

/**
 * @brief Lazily generate the shared `eshkol_trampoline` LLVM function that
 *        drives bounded-stack recursion: it repeatedly invokes a thunk in a
 *        loop, unwrapping bounce values via isBounce()/extractBounceThunk(),
 *        until a non-bounce result is produced. Idempotent — subsequent
 *        calls are a no-op once the function has been created. Saves and
 *        restores the IR builder's insert point so it can be called from
 *        any codegen context.
 */
void TailCallCodegen::generateTrampolineRuntime() {
    if (trampoline_func_) return;  // Already generated

    // Create reusable trampoline function: tagged_value_t eshkol_trampoline(thunk_t)
    llvm::FunctionType* thunk_type = llvm::FunctionType::get(ctx_.taggedValueType(), {}, false);
    llvm::Type* thunk_ptr_type = ctx_.ptrType();  // Use opaque pointer

    llvm::FunctionType* trampoline_type = llvm::FunctionType::get(
        ctx_.taggedValueType(),
        {thunk_ptr_type},
        false
    );

    trampoline_func_ = llvm::Function::Create(
        trampoline_type,
        llvm::Function::InternalLinkage,
        "eshkol_trampoline",
        &ctx_.module()
    );

    // Save current insert point
    llvm::BasicBlock* saved_bb = ctx_.builder().GetInsertBlock();

    // Generate trampoline body
    llvm::BasicBlock* entry = llvm::BasicBlock::Create(ctx_.context(), "entry", trampoline_func_);
    llvm::BasicBlock* loop = llvm::BasicBlock::Create(ctx_.context(), "loop", trampoline_func_);
    llvm::BasicBlock* bounce = llvm::BasicBlock::Create(ctx_.context(), "bounce", trampoline_func_);
    llvm::BasicBlock* done = llvm::BasicBlock::Create(ctx_.context(), "done", trampoline_func_);

    ctx_.builder().SetInsertPoint(entry);
    llvm::Value* initial_thunk = trampoline_func_->arg_begin();
    llvm::Value* initial_result = ctx_.builder().CreateCall(thunk_type, initial_thunk, {});
    ctx_.builder().CreateBr(loop);

    ctx_.builder().SetInsertPoint(loop);
    llvm::PHINode* result = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "result");
    result->addIncoming(initial_result, entry);
    llvm::Value* is_bounce_val = isBounce(result);
    ctx_.builder().CreateCondBr(is_bounce_val, bounce, done);

    ctx_.builder().SetInsertPoint(bounce);
    llvm::Value* thunk = extractBounceThunk(result);
    llvm::Value* new_result = ctx_.builder().CreateCall(thunk_type, thunk, {});
    result->addIncoming(new_result, bounce);
    ctx_.builder().CreateBr(loop);

    ctx_.builder().SetInsertPoint(done);
    ctx_.builder().CreateRet(result);

    // Restore insert point
    if (saved_bb) {
        ctx_.builder().SetInsertPoint(saved_bb);
    }

    eshkol_debug("Generated trampoline runtime function");
}

// === Tail-Recursive Analysis ===

// Helper: check if an AST expression contains a call to func_name that is NOT in tail position.
// Returns true if ALL self-calls are in tail position (or no self-calls exist).
static bool allSelfCallsInTailPosition(const eshkol_ast_t* expr,
                                        const std::string& func_name,
                                        bool in_tail_pos) {
    if (!expr) return true;

    if (expr->type == ESHKOL_VAR) {
        // Variable reference — not a call, fine
        return true;
    }

    if (expr->type != ESHKOL_OP) {
        // Literal or other non-operation — no calls possible
        return true;
    }

    const eshkol_operations_t* op = &expr->operation;

    {
        enum class AstRoute {
            Call, If, Sequence, Let, Cond, And,
            When, Case, Lambda, Guard, Set, Quote, WithRegion, OtherOperations
        };
        switch (eshkol::routeAstOperation(op->op,
            eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
            eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
            eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
            eshkol::AstRouteGroup<AstRoute::And,
                ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::When,
                ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
            eshkol::AstRouteGroup<AstRoute::Quote, ESHKOL_QUOTE_OP>{},
            eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                ESHKOL_EXTERN_VAR_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP,
                ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP,
                ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP,
                ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP,
                ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP,
                ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP,
                ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP,
                ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP,
                ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP,
                ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP,
                ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP,
                ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
            >{}
        )) {
        case AstRoute::Call: {
            // PARSER QUIRK (see llvm_codegen.cpp countAllRecursiveCalls /
            // findTailCalls / collectMutualTailCallSites for the same
            // convention): `if` is not represented as ESHKOL_IF_OP — the
            // parser lowers every parsed `(if test then else)` straight to
            // ESHKOL_CALL_OP with a synthetic func name "if" and 3 operands
            // (test, then, else). Falling through to the generic self-call
            // handling below treated `then`/`else` as ordinary call
            // *arguments* — which are never in tail position — so any
            // self-call sitting in an `if` branch (the single most common
            // named-let loop shape) was misclassified as non-tail and
            // disabled TCO for the entire named let (ESH-0211). Special-case
            // "if" the same way every other tail-position analysis in this
            // codebase already does: the test is NOT in tail position, but
            // both branches inherit the surrounding tail-position status.
            std::string call_name = (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                                      op->call_op.func->variable.id)
                                         ? op->call_op.func->variable.id
                                         : "";

            if (call_name == "if") {
                if (op->call_op.num_vars >= 1 &&
                    !allSelfCallsInTailPosition(&op->call_op.variables[0], func_name, false)) {
                    return false;
                }
                if (op->call_op.num_vars >= 2 &&
                    !allSelfCallsInTailPosition(&op->call_op.variables[1], func_name, in_tail_pos)) {
                    return false;
                }
                if (op->call_op.num_vars >= 3 &&
                    !allSelfCallsInTailPosition(&op->call_op.variables[2], func_name, in_tail_pos)) {
                    return false;
                }
                return true;
            }

            // Defensive: some AST construction paths represent `begin` as a
            // CALL_OP("begin", ...) rather than ESHKOL_SEQUENCE_OP (mirrors
            // the same guard in collectMutualTailCallSites). Only the last
            // expression is in tail position.
            if (call_name == "begin") {
                if (op->call_op.num_vars > 0) {
                    uint64_t last = op->call_op.num_vars - 1;
                    for (uint64_t i = 0; i < last; i++) {
                        if (!allSelfCallsInTailPosition(&op->call_op.variables[i], func_name, false)) {
                            return false;
                        }
                    }
                    return allSelfCallsInTailPosition(&op->call_op.variables[last], func_name, in_tail_pos);
                }
                return true;
            }

            // Check if this is a self-call
            if (!call_name.empty() && call_name == func_name) {
                // Self-call found — must be in tail position
                if (!in_tail_pos) return false;
            }

            // ESH-0227: `(apply f ...)` where `f` names this very function is a
            // self-recursive call routed through `apply`. Exactly like a direct
            // self-call it is only sound to TCO-transform when it sits in tail
            // position. A non-tail apply-self-call (e.g.
            // `(+ 1 (apply loop (list ...)))`) must disable TCO for the whole
            // function so codegenApply lowers it to a normal (correctly
            // non-tail) call rather than an unconditional loop back-edge — the
            // same reason a non-tail direct self-call disables TCO above.
            // Only the statically provable case (first apply operand is a bare
            // variable naming this function) is treated as a self-call; a
            // dynamically-computed target is left alone (it stays a normal
            // call and never triggers the codegenApply back-edge either).
            if (call_name == "apply" && op->call_op.num_vars >= 1) {
                const eshkol_ast_t* applied = &op->call_op.variables[0];
                if (applied->type == ESHKOL_VAR && applied->variable.id &&
                    func_name == applied->variable.id && !in_tail_pos) {
                    return false;
                }
            }
            // Check arguments (they are NOT in tail position)
            for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                if (!allSelfCallsInTailPosition(&op->call_op.variables[i], func_name, false)) {
                    return false;
                }
            }
            // Also check the function expression itself
            if (!allSelfCallsInTailPosition(op->call_op.func, func_name, false)) {
                return false;
            }
            return true;
        }

        case AstRoute::If: {
            for (uint64_t i = 0; i < op->call_op.num_vars; ++i)
                if (!allSelfCallsInTailPosition(&op->call_op.variables[i], func_name,
                                               i > 0 && in_tail_pos)) return false;
            return true;
        }

        case AstRoute::Sequence: {
            // Only the last expression is in tail position
            for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                bool is_last = (i == op->sequence_op.num_expressions - 1);
                if (!allSelfCallsInTailPosition(
                        &op->sequence_op.expressions[i], func_name,
                        is_last ? in_tail_pos : false)) {
                    return false;
                }
            }
            return true;
        }

        case AstRoute::Let: {
            // Binding values are NOT in tail position. Each binding node is an
            // ESHKOL_CONS (car = var pattern, cdr = init expression); unwrap
            // cons_cell.cdr so self-calls inside binding initializers like
            //   (let* ((otherwise (build ...))) (lambda ...))
            // are inspected instead of silently skipped by the non-OP fast path.
            bool shadows_func = (op->op == ESHKOL_LET_OP && op->let_op.name &&
                                 func_name == op->let_op.name);
            bool is_sequential = (op->op == ESHKOL_LET_STAR_OP ||
                                  op->op == ESHKOL_LETREC_OP ||
                                  op->op == ESHKOL_LETREC_STAR_OP);
            for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                const eshkol_ast_t* binding = &op->let_op.bindings[i];
                const eshkol_ast_t* init_expr =
                    (binding->type == ESHKOL_CONS) ? binding->cons_cell.cdr : binding;
                if (init_expr && !shadows_func &&
                    !allSelfCallsInTailPosition(init_expr, func_name, false)) {
                    return false;
                }
                if (binding->type == ESHKOL_CONS && binding->cons_cell.car &&
                    binding->cons_cell.car->type == ESHKOL_VAR &&
                    binding->cons_cell.car->variable.id &&
                    func_name == binding->cons_cell.car->variable.id) {
                    if (is_sequential) {
                        shadows_func = true;
                    }
                }
            }
            if (!shadows_func) {
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    if (binding->type == ESHKOL_CONS && binding->cons_cell.car &&
                        binding->cons_cell.car->type == ESHKOL_VAR &&
                        binding->cons_cell.car->variable.id &&
                        func_name == binding->cons_cell.car->variable.id) {
                        shadows_func = true;
                        break;
                    }
                }
            }
            // Body IS in tail position (unless shadowed by the let binding itself)
            if (!shadows_func &&
                !allSelfCallsInTailPosition(op->let_op.body, func_name, in_tail_pos)) {
                return false;
            }
            return true;
        }

        case AstRoute::Cond: {
            // COND_OP uses call_op structure: each variable is a clause
            // Each clause is itself a CALL_OP with test as func and body exprs as vars
            for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                const eshkol_ast_t* clause = &op->call_op.variables[i];
                if (clause->type == ESHKOL_OP && clause->operation.op == ESHKOL_CALL_OP) {
                    // Test is NOT in tail position
                    if (!allSelfCallsInTailPosition(clause->operation.call_op.func, func_name, false))
                        return false;
                    // Last body expression IS in tail position
                    for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                        bool is_last_body = (j == clause->operation.call_op.num_vars - 1) &&
                                            !eshkol::arrowClauseReceiver(clause);
                        if (!allSelfCallsInTailPosition(
                                &clause->operation.call_op.variables[j], func_name,
                                is_last_body ? in_tail_pos : false))
                            return false;
                    }
                }
            }
            return true;
        }

        case AstRoute::And: {
            // AND_OP and OR_OP use sequence_op structure
            // Only the last operand is in tail position
            for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                bool is_last = (i == op->sequence_op.num_expressions - 1);
                if (!allSelfCallsInTailPosition(
                        &op->sequence_op.expressions[i], func_name,
                        is_last ? in_tail_pos : false)) {
                    return false;
                }
            }
            return true;
        }

        case AstRoute::When: {
            // when/unless use call_op structure: variables[0] = test,
            // variables[1..] = body expressions (implicit begin — only the
            // LAST body expression is in tail position; the test and any
            // earlier body expressions are not).
            if (op->call_op.num_vars == 0) return true;
            if (!allSelfCallsInTailPosition(&op->call_op.variables[0], func_name, false)) {
                return false;
            }
            uint64_t last = op->call_op.num_vars - 1;
            for (uint64_t i = 1; i < last; i++) {
                if (!allSelfCallsInTailPosition(&op->call_op.variables[i], func_name, false)) {
                    return false;
                }
            }
            if (last >= 1 &&
                !allSelfCallsInTailPosition(&op->call_op.variables[last], func_name, in_tail_pos)) {
                return false;
            }
            return true;
        }

        case AstRoute::Case: {
            // CASE_OP uses call_op structure: call_op.func = key expression
            // (NOT in tail position), call_op.variables[i] = clauses. Each
            // clause is an ESHKOL_CONS: car = datums (literal data — quoted,
            // never executed, safe to skip), cdr = body, itself a
            // CALL_OP(func=nullptr, variables=body exprs) — an implicit
            // begin per clause, so only the LAST body expression of each
            // clause is in tail position.
            if (!allSelfCallsInTailPosition(op->call_op.func, func_name, false)) {
                return false;
            }
            for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                const eshkol_ast_t* clause = &op->call_op.variables[i];
                if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) continue;
                const eshkol_ast_t* body = clause->cons_cell.cdr;
                if (body->type != ESHKOL_OP || body->operation.op != ESHKOL_CALL_OP) continue;
                const eshkol_operations_t* body_op = &body->operation;
                if (body_op->call_op.num_vars == 0) continue;
                uint64_t last = body_op->call_op.num_vars - 1;
                for (uint64_t j = 0; j < last; j++) {
                    if (!allSelfCallsInTailPosition(&body_op->call_op.variables[j], func_name, false)) {
                        return false;
                    }
                }
                if (!allSelfCallsInTailPosition(&body_op->call_op.variables[last], func_name,
                                               in_tail_pos && !eshkol::arrowClauseReceiver(body))) {
                    return false;
                }
            }
            return true;
        }

        case AstRoute::Lambda: {
            // A nested lambda creates its own tail context — self-calls inside
            // a nested lambda are not our self-calls (different function boundary)
            return true;
        }

        case AstRoute::Guard: {
            // (guard (var clause ...) body ...) — ESH-0222.
            //
            // This used to fall through to `default: return true`, silently
            // claiming ANY self-call buried inside a guard's protected body or
            // handler clauses was tail-safe without ever looking inside. That
            // let the named-let TCO transform rewrite a genuinely non-tail
            // self-call (e.g. `(guard (e #t) (+ 1 (loop ...)))`) into an
            // unconditional branch back to the loop header — a silent
            // miscompile, not just a missed optimization.
            //
            // The parser always normalizes guard's body to a single AST node
            // (body[0], already a begin/letrec if the source had multiple
            // forms — see parser.cpp), and codegenGuard evaluates exactly
            // that node as guard's own continuation. So body[0] honestly
            // inherits the guard form's own tail position.
            if (op->guard_op.body && op->guard_op.num_body_exprs > 0) {
                if (!allSelfCallsInTailPosition(&op->guard_op.body[0], func_name, in_tail_pos)) {
                    return false;
                }
            }
            // Each handler clause is (test expr ...), mirroring ESHKOL_COND_OP
            // above: the test is NOT in tail position; only the clause's last
            // body expression is — it's what the whole `guard` evaluates to
            // when that clause fires.
            for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) {
                    continue;
                }
                if (!allSelfCallsInTailPosition(clause->operation.call_op.func, func_name, false)) {
                    return false;
                }
                for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                    bool is_last_body = (j == clause->operation.call_op.num_vars - 1);
                    if (!allSelfCallsInTailPosition(
                            &clause->operation.call_op.variables[j], func_name,
                            is_last_body ? in_tail_pos : false)) {
                        return false;
                    }
                }
            }
            return true;
        }

        case AstRoute::Set:
            // The RHS executes before assignment, never in tail position. An
            // unrelated mutation does not invalidate a later proven tail call;
            // mutation of the loop binding itself must disable its backedge.
            if (op->set_op.name && func_name == op->set_op.name) return false;
            return allSelfCallsInTailPosition(op->set_op.value, func_name, false);

        case AstRoute::Quote:
            // Quoted data is not executed, including a list spelling a call.
            return true;

        case AstRoute::WithRegion:
            // (with-region body...) must pop and leave the region after its body
            // finishes, so body expressions are never in tail position. Inspect
            // them with in_tail_pos=false so a self-call outside with-region can
            // still use TCO while a self-call inside with-region declines TCO.
            for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                if (!allSelfCallsInTailPosition(&op->with_region_op.body[i], func_name, false)) {
                    return false;
                }
            }
            return true;

        case AstRoute::OtherOperations:
            // An operation whose children this walker does not inspect cannot
            // establish that every self-call is tail-safe. Keep ordinary calls
            // until that operation has an explicit tail-position traversal.
            return false;
    }
    }
}

/**
 * @brief Check whether every self-recursive call to @p func_name inside a
 *        lambda's body occurs in tail position, using
 *        allSelfCallsInTailPosition() with the body itself treated as being
 *        in tail position. Returns false for non-lambda operations or a
 *        missing body.
 */
bool TailCallCodegen::isTailRecursive(const eshkol_operations_t* lambda_op,
                                       const std::string& func_name) const {
    if (!lambda_op || lambda_op->op != ESHKOL_LAMBDA_OP) return false;
    if (!lambda_op->lambda_op.body) return false;

    // Walk the lambda body and verify ALL self-calls are in tail position
    // The body of the lambda is in tail position
    return allSelfCallsInTailPosition(lambda_op->lambda_op.body, func_name, true);
}

/**
 * @brief Public wrapper around allSelfCallsInTailPosition() that treats
 *        @p body as the top-level (tail-position) expression for
 *        self-calls to @p func_name.
 */
bool TailCallCodegen::areAllSelfCallsInTailPosition(const eshkol_ast_t* body,
                                                     const std::string& func_name) const {
    if (!body) return true;
    return allSelfCallsInTailPosition(body, func_name, /*in_tail_pos=*/true);
}

llvm::Function* TailCallCodegen::transformToIterative(
    const std::string& func_name,
    const std::vector<std::string>& params,
    const eshkol_ast_t* body) {
    // Create an iterative version of a tail-recursive function.
    //
    // The transformation replaces:
    //   (define (f x y) ... (f new_x new_y) ...)
    // With:
    //   function f(x, y):
    //     loop:
    //       x_mut = phi(x_init, x_next)
    //       y_mut = phi(y_init, y_next)
    //       <body code>
    //       // self-calls become: x_next = new_x; y_next = new_y; goto loop
    //       // non-self returns become: return result
    //
    // This function creates the function shell with allocas for mutable params
    // and the loop header. The caller (main codegen) fills in the body, using
    // iterative_info_ to redirect self-calls to store+branch.

    if (params.empty() || !body) {
        eshkol_error("transformToIterative: invalid params or body for '%s'", func_name.c_str());
        return nullptr;
    }

    // Build function type: all params are tagged values, returns tagged value
    std::vector<llvm::Type*> param_types(params.size(), ctx_.taggedValueType());
    llvm::FunctionType* func_type = llvm::FunctionType::get(
        ctx_.taggedValueType(), param_types, false);

    llvm::Function* func = llvm::Function::Create(
        func_type,
        llvm::Function::InternalLinkage,
        func_name + "_iterative",
        &ctx_.module());

    // Name the parameters
    size_t idx = 0;
    for (auto& arg : func->args()) {
        arg.setName(params[idx++]);
    }

    // Save current insert point
    llvm::BasicBlock* saved_bb = ctx_.builder().GetInsertBlock();

    // Create basic blocks
    llvm::BasicBlock* entry_bb = llvm::BasicBlock::Create(ctx_.context(), "entry", func);
    llvm::BasicBlock* loop_bb = llvm::BasicBlock::Create(ctx_.context(), "loop", func);

    // Entry block: create mutable allocas for each parameter
    ctx_.builder().SetInsertPoint(entry_bb);

    std::vector<llvm::AllocaInst*> param_allocas;
    param_allocas.reserve(params.size());
    idx = 0;
    for (auto& arg : func->args()) {
        llvm::AllocaInst* alloca = ctx_.builder().CreateAlloca(
            ctx_.taggedValueType(), nullptr, params[idx] + "_mut");
        ctx_.builder().CreateStore(&arg, alloca);
        param_allocas.push_back(alloca);
        idx++;
    }

    // Branch to loop header
    ctx_.builder().CreateBr(loop_bb);

    // Loop header: load current param values
    ctx_.builder().SetInsertPoint(loop_bb);

    // Store the iterative transformation info so the main codegen can use it
    // to redirect self-calls to store+branch-to-loop
    iterative_info_.func = func;
    iterative_info_.func_name = func_name;
    iterative_info_.param_allocas = param_allocas;
    iterative_info_.loop_header = loop_bb;
    iterative_info_.body = body;
    iterative_info_.active = true;

    eshkol_debug("Created iterative function shell for '%s' with %zu params",
                 func_name.c_str(), params.size());

    // Restore insert point — the caller will fill in loop_bb's body
    if (saved_bb) {
        ctx_.builder().SetInsertPoint(saved_bb);
    }

    return func;
}

/**
 * @brief Check whether @p expr is the final expression of an
 *        ESHKOL_SEQUENCE_OP @p parent (and therefore inherits the
 *        sequence's own tail-position status).
 */
bool TailCallCodegen::isLastInSequence(const eshkol_ast_t* expr,
                                        const eshkol_operations_t* parent) const {
    if (!parent || parent->op != ESHKOL_SEQUENCE_OP) {
        return false;
    }

    if (parent->sequence_op.num_expressions == 0) {
        return false;
    }

    // Check if expr is the last expression in the sequence
    size_t last_idx = parent->sequence_op.num_expressions - 1;
    return &parent->sequence_op.expressions[last_idx] == expr;
}

/**
 * @brief Check whether a direct (non-trampolined) tail call from @p caller
 *        to @p callee is safe, i.e. both functions share the same calling
 *        convention and return type.
 */
bool TailCallCodegen::canUseDirectTCO(llvm::Function* caller, llvm::Function* callee) const {
    if (!caller || !callee) return false;

    // Direct TCO requires matching calling conventions and return types
    return caller->getCallingConv() == callee->getCallingConv() &&
           caller->getReturnType() == callee->getReturnType();
}

/**
 * @brief Emit the loop-back sequence for a self-call inside a function
 *        previously converted by transformToIterative(): store the new
 *        argument values into the mutable parameter allocas and branch back
 *        to the loop header, instead of performing a real recursive call.
 *        Requires an active iterative transform (see transformToIterative());
 *        logs an error and does nothing otherwise.
 */
void TailCallCodegen::emitIterativeSelfCall(const std::vector<llvm::Value*>& new_args) {
    if (!iterative_info_.active) {
        eshkol_error("emitIterativeSelfCall called without active iterative transform");
        return;
    }

    if (new_args.size() != iterative_info_.param_allocas.size()) {
        eshkol_error("emitIterativeSelfCall: arg count mismatch (%zu args, %zu params)",
                     new_args.size(), iterative_info_.param_allocas.size());
        return;
    }

    // Store new argument values to the mutable parameter allocas
    for (size_t i = 0; i < new_args.size(); i++) {
        ctx_.builder().CreateStore(new_args[i], iterative_info_.param_allocas[i]);
    }

    // Branch back to loop header
    ctx_.builder().CreateBr(iterative_info_.loop_header);
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
