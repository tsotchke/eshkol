/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure AST stamping, closure capture analysis, and internal-define->letrec*
 * desugaring helpers extracted from lib/frontend/parser.cpp.
 */

#include "parser_ast_transforms.h"
#include "parser_internal.h"
#include "ast_storage.h"
#include <eshkol/core/ast_routing.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/logger.h>

#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace eshkol {
namespace parser_detail {

/**
 * @brief Ensure every synthetic/desugared AST node in @p root carries a
 *        resolvable NodeId without altering any already-stamped node.
 *
 * Desugaring lowerings (case-lambda, parameterize, internal-define letrec*,
 * delay/delay-force, define-values, do/cond, macro-replayed token tapes, ...)
 * construct synthetic AST subtrees whose birth line/column are populated by
 * EshkolAstBirthLocationScope while node_id starts at ESHKOL_NODE_ID_NONE.
 * Walking the completed form iteratively at the parser exit choke points gives
 * every synthetic node a substrate identity pointing at its originating source
 * location while preserving every existing NodeId, span, and extent untouched.
 */
void stamp_missing_nodes(eshkol_ast_t* root,
                         uint32_t filename_id,
                         uint32_t fallback_line,
                         uint32_t fallback_column) {
    if (!root || root->type == ESHKOL_INVALID) return;
    struct StampItem {
        eshkol_ast_t* node;
        uint32_t line;
        uint32_t col;
    };
    std::vector<StampItem> stack;
    std::unordered_set<const eshkol_ast_t*> visited;
    stack.push_back({root, fallback_line, fallback_column});

    auto push_node = [&](eshkol_ast_t* child, uint32_t l, uint32_t c) {
        if (child) stack.push_back({child, l, c});
    };
    auto push_array = [&](eshkol_ast_t* items, uint64_t count, uint32_t l, uint32_t c) {
        if (!items) return;
        for (uint64_t i = 0; i < count; ++i) {
            stack.push_back({&items[i], l, c});
        }
    };
    auto push_pattern = [&](eshkol_pattern_t* pat, uint32_t l, uint32_t c) {
        if (!pat) return;
        std::vector<eshkol_pattern_t*> pstack;
        pstack.push_back(pat);
        while (!pstack.empty()) {
            eshkol_pattern_t* cur = pstack.back();
            pstack.pop_back();
            if (!cur) continue;
            switch (cur->type) {
                case PATTERN_LITERAL:
                    push_node(cur->literal.value, l, c);
                    break;
                case PATTERN_PREDICATE:
                    push_node(cur->predicate.predicate, l, c);
                    break;
                case PATTERN_CONS:
                    if (cur->cons.car_pattern) pstack.push_back(cur->cons.car_pattern);
                    if (cur->cons.cdr_pattern) pstack.push_back(cur->cons.cdr_pattern);
                    break;
                case PATTERN_LIST:
                case PATTERN_VECTOR:
                    if (cur->list.patterns) {
                        for (uint64_t i = 0; i < cur->list.num_patterns; ++i) {
                            if (cur->list.patterns[i]) pstack.push_back(cur->list.patterns[i]);
                        }
                    }
                    break;
                case PATTERN_OR:
                    if (cur->or_pat.patterns) {
                        for (uint64_t i = 0; i < cur->or_pat.num_patterns; ++i) {
                            if (cur->or_pat.patterns[i]) pstack.push_back(cur->or_pat.patterns[i]);
                        }
                    }
                    break;
                default:
                    break;
            }
        }
    };

    while (!stack.empty()) {
        StampItem item = stack.back();
        stack.pop_back();
        eshkol_ast_t* node = item.node;
        if (!node || !visited.insert(node).second) continue;

        const uint32_t cur_line = (node->line > 0) ? node->line : item.line;
        const uint32_t cur_col  = (node->line > 0) ? node->column : item.col;
        if (node->node_id == ESHKOL_NODE_ID_NONE) {
            node->line = cur_line;
            node->column = cur_col;
            node->node_id = eshkol_node_id_new(filename_id, cur_line, cur_col);
        }

        switch (node->type) {
            case ESHKOL_CONS:
                push_node(node->cons_cell.car, cur_line, cur_col);
                push_node(node->cons_cell.cdr, cur_line, cur_col);
                break;
            case ESHKOL_TENSOR:
                push_array(node->tensor_val.elements, node->tensor_val.total_elements, cur_line, cur_col);
                break;
            case ESHKOL_FUNC:
                push_array(node->eshkol_func.variables, node->eshkol_func.num_variables, cur_line, cur_col);
                break;
            case ESHKOL_OP: {
                eshkol_operations_t* op = &node->operation;
                enum class StampRoute {
                    Call, CallPayload, Sequence, Define, Lambda, Let, Match,
                    Set, Guard, Raise, Values, CallCc, DynamicWind, The,
                    Compose, Tensor, Diff, Derivative, Gradient, Jacobian,
                    Hessian, Divergence, Curl, Laplacian, DirectionalDeriv,
                    Taylor, WithRegion, Owned, Move, Shared, WeakRef, Borrow,
                    CallWithValues, LetValues, CaseLambda, Parameterize,
                    LetSyntax, Leaf
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<StampRoute::Call,
                        ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                        ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP,
                        ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::CallPayload,
                        ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP,
                        ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                        ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                        ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                        ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                        ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                        ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                        ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                        ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                        ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                        ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                        ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                        ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Sequence,
                        ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Define, ESHKOL_DEFINE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Match, ESHKOL_MATCH_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Set, ESHKOL_SET_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Guard, ESHKOL_GUARD_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Raise, ESHKOL_RAISE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Values, ESHKOL_VALUES_OP>{},
                    eshkol::AstRouteGroup<StampRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                    eshkol::AstRouteGroup<StampRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                    eshkol::AstRouteGroup<StampRoute::The, ESHKOL_THE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Compose, ESHKOL_COMPOSE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Tensor, ESHKOL_TENSOR_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Diff, ESHKOL_DIFF_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Curl, ESHKOL_CURL_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Taylor, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP>{},
                    eshkol::AstRouteGroup<StampRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Owned, ESHKOL_OWNED_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Move, ESHKOL_MOVE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Shared, ESHKOL_SHARED_OP>{},
                    eshkol::AstRouteGroup<StampRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Borrow, ESHKOL_BORROW_OP>{},
                    eshkol::AstRouteGroup<StampRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                    eshkol::AstRouteGroup<StampRoute::LetValues,
                        ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::LetSyntax,
                        ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Leaf,
                        ESHKOL_INVALID_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP,
                        ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                        ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_TYPE_ANNOTATION_OP,
                        ESHKOL_FORALL_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP,
                        ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                        ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP
                    >{}
                )) {
                    case StampRoute::Call:
                        push_node(op->call_op.func, cur_line, cur_col);
                        push_array(op->call_op.variables, op->call_op.num_vars, cur_line, cur_col);
                        break;
                    case StampRoute::CallPayload:
                        push_array(op->call_op.variables, op->call_op.num_vars, cur_line, cur_col);
                        break;
                    case StampRoute::Sequence:
                        push_array(op->sequence_op.expressions, op->sequence_op.num_expressions, cur_line, cur_col);
                        break;
                    case StampRoute::Define:
                        push_node(op->define_op.value, cur_line, cur_col);
                        push_array(op->define_op.parameters, op->define_op.num_params, cur_line, cur_col);
                        break;
                    case StampRoute::Lambda:
                        push_node(op->lambda_op.body, cur_line, cur_col);
                        push_array(op->lambda_op.parameters, op->lambda_op.num_params, cur_line, cur_col);
                        push_array(op->lambda_op.captured_vars, op->lambda_op.num_captured, cur_line, cur_col);
                        break;
                    case StampRoute::Let:
                        push_node(op->let_op.body, cur_line, cur_col);
                        push_array(op->let_op.bindings, op->let_op.num_bindings, cur_line, cur_col);
                        break;
                    case StampRoute::Match:
                        push_node(op->match_op.expr, cur_line, cur_col);
                        if (op->match_op.clauses) {
                            for (uint64_t i = 0; i < op->match_op.num_clauses; ++i) {
                                push_pattern(op->match_op.clauses[i].pattern, cur_line, cur_col);
                                push_node(op->match_op.clauses[i].guard, cur_line, cur_col);
                                push_node(op->match_op.clauses[i].body, cur_line, cur_col);
                            }
                        }
                        break;
                    case StampRoute::Set:
                        push_node(op->set_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Guard:
                        push_array(op->guard_op.clauses, op->guard_op.num_clauses, cur_line, cur_col);
                        push_array(op->guard_op.body, op->guard_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::Raise:
                        push_node(op->raise_op.exception, cur_line, cur_col);
                        break;
                    case StampRoute::Values:
                        push_array(op->values_op.expressions, op->values_op.num_values, cur_line, cur_col);
                        break;
                    case StampRoute::CallCc:
                        push_node(op->call_cc_op.proc, cur_line, cur_col);
                        break;
                    case StampRoute::DynamicWind:
                        push_node(op->dynamic_wind_op.before, cur_line, cur_col);
                        push_node(op->dynamic_wind_op.thunk, cur_line, cur_col);
                        push_node(op->dynamic_wind_op.after, cur_line, cur_col);
                        break;
                    case StampRoute::The:
                        push_node(op->the_op.expr, cur_line, cur_col);
                        break;
                    case StampRoute::Compose:
                        push_node(op->compose_op.func_a, cur_line, cur_col);
                        push_node(op->compose_op.func_b, cur_line, cur_col);
                        break;
                    case StampRoute::Tensor:
                        push_array(op->tensor_op.elements, op->tensor_op.total_elements, cur_line, cur_col);
                        break;
                    case StampRoute::Diff:
                        push_node(op->diff_op.expression, cur_line, cur_col);
                        break;
                    case StampRoute::Derivative:
                        push_node(op->derivative_op.function, cur_line, cur_col);
                        push_node(op->derivative_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Gradient:
                        push_node(op->gradient_op.function, cur_line, cur_col);
                        push_node(op->gradient_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Jacobian:
                        push_node(op->jacobian_op.function, cur_line, cur_col);
                        push_node(op->jacobian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Hessian:
                        push_node(op->hessian_op.function, cur_line, cur_col);
                        push_node(op->hessian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Divergence:
                        push_node(op->divergence_op.function, cur_line, cur_col);
                        push_node(op->divergence_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Curl:
                        push_node(op->curl_op.function, cur_line, cur_col);
                        push_node(op->curl_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Laplacian:
                        push_node(op->laplacian_op.function, cur_line, cur_col);
                        push_node(op->laplacian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::DirectionalDeriv:
                        push_node(op->directional_deriv_op.function, cur_line, cur_col);
                        push_node(op->directional_deriv_op.point, cur_line, cur_col);
                        push_node(op->directional_deriv_op.direction, cur_line, cur_col);
                        break;
                    case StampRoute::Taylor:
                        push_node(op->taylor_op.function, cur_line, cur_col);
                        push_node(op->taylor_op.point, cur_line, cur_col);
                        push_node(op->taylor_op.order, cur_line, cur_col);
                        break;
                    case StampRoute::WithRegion:
                        push_array(op->with_region_op.body, op->with_region_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::Owned:
                        push_node(op->owned_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Move:
                        push_node(op->move_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Shared:
                        push_node(op->shared_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::WeakRef:
                        push_node(op->weak_ref_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Borrow:
                        push_node(op->borrow_op.value, cur_line, cur_col);
                        push_array(op->borrow_op.body, op->borrow_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::CallWithValues:
                        push_node(op->call_with_values_op.producer, cur_line, cur_col);
                        push_node(op->call_with_values_op.consumer, cur_line, cur_col);
                        break;
                    case StampRoute::LetValues:
                        push_array(op->let_values_op.producers, op->let_values_op.num_bindings, cur_line, cur_col);
                        push_node(op->let_values_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::CaseLambda:
                        push_array(op->case_lambda_op.clauses, op->case_lambda_op.num_clauses, cur_line, cur_col);
                        break;
                    case StampRoute::Parameterize:
                        push_array(op->parameterize_op.params, op->parameterize_op.num_bindings, cur_line, cur_col);
                        push_array(op->parameterize_op.values, op->parameterize_op.num_bindings, cur_line, cur_col);
                        push_node(op->parameterize_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::LetSyntax:
                        push_node(op->let_syntax_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::Leaf:
                        break;
                }
                break;
            }
            default:
                break;
        }
    }
}

// ===== CLOSURE CAPTURE ANALYSIS =====
// Static AST analysis for closure capture detection

// Helper: Collect all defined variables at a given AST level (not recursing into nested functions)
/**
 * @brief Records the name bound by @p ast if it is a top-level `(define ...)` node.
 *
 * Does not recurse into nested subexpressions; used to gather the set of
 * names a single body-level form introduces, for closure-capture analysis.
 *
 * @param defined_vars Set of variable names to insert into.
 */
void collectDefinedVariables(const eshkol_ast_t* ast, std::set<std::string>& defined_vars) {
    if (!ast) return;
    
    // Only look at top-level defines, not nested ones
    if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_DEFINE_OP) {
        if (ast->operation.define_op.name) {
            defined_vars.insert(ast->operation.define_op.name);
        }
    }
}

// Helper: Collect defined variables from function body (for function's local scope)
/**
 * @brief Collects all top-level defined variable names from a function/lambda body.
 *
 * If @p body is an ESHKOL_SEQUENCE_OP, applies collectDefinedVariables() to
 * each expression in the sequence; otherwise treats @p body itself as the
 * single expression to inspect.
 *
 * @param defined_vars Set of variable names to insert into.
 */
void collectBodyDefinedVariables(const eshkol_ast_t* body, std::set<std::string>& defined_vars) {
    if (!body) return;
    
    // Handle sequence of expressions (common in function bodies)
    if (body->type == ESHKOL_OP && body->operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < body->operation.sequence_op.num_expressions; i++) {
            collectDefinedVariables(&body->operation.sequence_op.expressions[i], defined_vars);
        }
    } else {
        collectDefinedVariables(body, defined_vars);
    }
}

// Collect variable references using an explicit work stack
/**
 * @brief Collects every variable name referenced within @p ast into @p refs without native recursion.
 *
 * Walks ESHKOL_VAR leaves, call arguments/function position, lambda bodies
 * (lambda parameters are not collected, since they shadow), define values,
 * let / let* / letrec bindings and bodies, sequences, and the AD-operator
 * function/point/order subexpressions (derivative, gradient, taylor,
 * derivative-n). Used by analyzeLambdaCaptures() to determine which outer
 * variables a lambda body references.
 *
 * @param refs Set of variable names to insert into.
 */
void collectVariableReferences(const eshkol_ast_t* ast, std::set<std::string>& refs) {
    std::vector<const eshkol_ast_t*> pending{ast};
    while (!pending.empty()) {
        ast = pending.back();
        pending.pop_back();
        if (!ast) continue;

        switch (ast->type) {
            case ESHKOL_VAR:
                // Found a variable reference
                if (ast->variable.id) {
                    refs.insert(ast->variable.id);
                }
                break;

            case ESHKOL_OP:
                {
                    enum class AstRoute {
                        Call, Lambda, Define, Let, Sequence, The,
                        Derivative, Gradient, Taylor, OtherOperations
                    };
                    switch (eshkol::routeAstOperation(ast->operation.op,
                        eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Let,
                            ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Taylor,
                            ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::OtherOperations,
                            ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                            ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP,
                            ESHKOL_EXTERN_VAR_OP, ESHKOL_LETREC_STAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP,
                            ESHKOL_COND_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                            ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                            ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                            ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP,
                            ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                            ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_JACOBIAN_OP,
                            ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                            ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP,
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
                            ESHKOL_SDNC_PRED_OP
                        >{}
                    )) {
                    case AstRoute::Call:
                        // Collect from function
                        if (ast->operation.call_op.func) {
                            pending.push_back(ast->operation.call_op.func);
                        }
                        // Collect from arguments
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            pending.push_back(&ast->operation.call_op.variables[i]);
                        }
                        break;

                    case AstRoute::Lambda:
                        // Don't collect from lambda parameters (they shadow)
                        // But do collect from lambda body
                        if (ast->operation.lambda_op.body) {
                            pending.push_back(ast->operation.lambda_op.body);
                        }
                        break;

                    case AstRoute::Define:
                        // Collect from defined value
                        if (ast->operation.define_op.value) {
                            pending.push_back(ast->operation.define_op.value);
                        }
                        break;

                    case AstRoute::Let:
                        // Collect from bindings and body
                        for (uint64_t i = 0; i < ast->operation.let_op.num_bindings; i++) {
                            pending.push_back(&ast->operation.let_op.bindings[i]);
                        }
                        if (ast->operation.let_op.body) {
                            pending.push_back(ast->operation.let_op.body);
                        }
                        break;

                    case AstRoute::Sequence:
                        // Collect from all expressions in sequence
                        for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                            pending.push_back(&ast->operation.sequence_op.expressions[i]);
                        }
                        break;

                    case AstRoute::The:
                        // (the T e): the wrapped expression may reference captured
                        // variables — collect them so closures capture correctly.
                        if (ast->operation.the_op.expr) {
                            pending.push_back(ast->operation.the_op.expr);
                        }
                        break;

                    case AstRoute::Derivative:
                        if (ast->operation.derivative_op.function) {
                            pending.push_back(ast->operation.derivative_op.function);
                        }
                        if (ast->operation.derivative_op.point) {
                            pending.push_back(ast->operation.derivative_op.point);
                        }
                        break;

                    case AstRoute::Gradient:
                        if (ast->operation.gradient_op.function) {
                            pending.push_back(ast->operation.gradient_op.function);
                        }
                        if (ast->operation.gradient_op.point) {
                            pending.push_back(ast->operation.gradient_op.point);
                        }
                        break;

                    case AstRoute::Taylor:
                        if (ast->operation.taylor_op.function) {
                            pending.push_back(ast->operation.taylor_op.function);
                        }
                        if (ast->operation.taylor_op.point) {
                            pending.push_back(ast->operation.taylor_op.point);
                        }
                        if (ast->operation.taylor_op.order) {
                            pending.push_back(ast->operation.taylor_op.order);
                        }
                        break;

                    case AstRoute::OtherOperations:
                        // These explicitly listed operations have no reference-collection action.
                        break;
                }
                }
                break;

            case ESHKOL_CONS:
                if (ast->cons_cell.car) {
                    pending.push_back(ast->cons_cell.car);
                }
                if (ast->cons_cell.cdr) {
                    pending.push_back(ast->cons_cell.cdr);
                }
                break;

            default:
                // Leaf nodes (numbers, strings, etc.) don't reference variables
                break;
        }
    }
}

static eshkol_ast_t make_parser_set_ast(const std::string& name,
                                        eshkol_ast_t value,
                                        uint32_t filename_id,
                                        uint32_t line,
                                        uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    ast.line = line;
    ast.column = column;
    ast.node_id = eshkol_node_id_new(filename_id, line, column);
    ast.operation.op = ESHKOL_SET_OP;
    ast.operation.set_op.name = eshkol_ast_string_copy(name);
    ast.operation.set_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>(value);
    return ast;
}

// Transform internal defines to letrec
// Takes a vector of body expressions and returns a transformed AST
// ALL internal define NAMES are collected into a letrec, regardless of
// position; an interspersed value define's INITIALIZER stays where it was
// written (emitted as a `set!` on its slot).
//
// Example:
//   (display "before")
//   (define a 1)
//   (define (helper x) (+ x 1))
//   (+ a (helper 2))
// Becomes:
//   (letrec* ((a '()) (helper (lambda (x) (+ x 1))))
//     (begin (display "before") (set! a 1) (+ a (helper 2))))
/**
 * @brief Collects all internal `define`s in a body into a single `letrec*`, per R7RS §5.3.3 (Racket-compatible interspersed-define semantics).
 *
 * Splits @p body_expressions into defines and non-define expressions,
 * regardless of where the defines appear in the body (interspersed defines
 * are accepted, matching Racket/MIT/Guile/Chez rather than requiring all
 * defines to precede all expressions). Every define contributes a `letrec*`
 * binding, so all internal names share one mutually-visible recursive scope
 * — function defines are wrapped in an ESHKOL_LAMBDA_OP capturing the
 * original parameters/rest-param/type annotations, and simple variable
 * defines use their value expression directly. All non-define expressions
 * are preserved in their original relative order and become the resulting
 * letrec*'s body (wrapped in an ESHKOL_SEQUENCE_OP if there is more than
 * one).
 *
 * Initializer *evaluation order* is source order, not binding order: a
 * value define that appears after any body expression keeps its initializer
 * at that source position (the slot is bound unset and a `set!` is emitted
 * in place), because hoisting it would evaluate it before the expressions
 * it was written after and silently observe pre-mutation state. Function
 * defines and leading value defines (those before any body expression) are
 * initialized in the `letrec*` head as before: creating a closure has no
 * observable effect, and a leading initializer is already first in source
 * order.
 *
 * @param body_expressions The body's expressions in source order.
 * @return An ESHKOL_LETREC_STAR_OP AST node; if there are no defines,
 *         returns @p body_expressions unchanged (a single expression, or a
 *         plain ESHKOL_SEQUENCE_OP of them).
 */
eshkol_ast_t transformInternalDefinesToLetrec(const std::vector<eshkol_ast_t>& body_expressions, uint32_t filename_id) {
    eshkol_ast_t result;

    // INTERSPERSED INTERNAL DEFINES (Racket-compatible semantics):
    //
    //  Per R7RS §5.3.3 internal definitions must be at the beginning of a
    //  body. In practice, however, interspersed defines are the norm in
    //  idiomatic Scheme — Noesis's Sigma pipeline uses them extensively.
    //  Racket (and most MIT/Guile/Chez derivatives) accept them and treat
    //  each `(define x V)` as introducing a binding that is visible for
    //  the remainder of the enclosing body: equivalent to hoisting ALL
    //  internal defines into a single `letrec*` with the non-define
    //  expressions forming the body, in source order.
    //
    //  The previous implementation hoisted only the INITIAL RUN of
    //  consecutive defines; later defines were left as raw AST nodes in
    //  the body sequence. Codegen then compiled each late define as a
    //  fresh local binding inside a sequence, which doesn't participate
    //  in the surrounding let's capture analysis. Self-recursive lambdas
    //  inside such defines have their body resolved against a stale view
    //  of enclosing-let bindings, corrupting captures of outer-scope
    //  variables. The Sigma fit.esk crash reduced to a two-define case:
    //
    //    (let ((n 2))
    //      (define (helper i) (if (>= i n) #t (helper (+ i 1))))
    //      (helper 0)
    //      (define (build-fitted i) (if (>= i n) 99 (build-fitted (+ i 1))))
    //      (build-fitted 0))
    //
    //  build-fitted's capture of n got wired to the wrong storage; at
    //  runtime the reference loaded `(list n)` cons bits instead of
    //  the scalar. Trapping (AOT exit 139 / JIT 138).
    //
    //  Architectural fix: collect ALL defines from the body regardless of
    //  position, emit them as a single `letrec*` binding set. Non-define
    //  expressions remain in their original relative order and form the
    //  letrec* body. Any expression that runs before a late-define
    //  binding's value expression (in source order) will see that
    //  binding as the Eshkol-standard initially-unset slot; referencing
    //  it there is a bug in the user's code (per R6RS / Racket), but
    //  most code doesn't. This matches the Racket semantics the
    //  Sigma/Noesis sources were written against.
    //
    //  Preserving side-effect order: non-define expressions appear in the
    //  letrec* body in their original source order, so `(display "a")`,
    //  `(helper 0)`, `(display "b")` all execute in that order.
    //
    //  ONLY THE NAMES ARE HOISTED, NOT EVERY INITIALIZER. Hoisting a value
    //  define's initializer as well reordered evaluation across the body and
    //  silently produced stale results:
    //
    //    (define (f n)
    //      (define v (make-vector 4 0.0))
    //      (define (fill! i) ... (vector-set! v i (+ i 1.0)) ...)
    //      (fill! 0)
    //      (define t (reshape v n n))   ; ran BEFORE (fill! 0)
    //      (tensor-data t))             ; => #(0 0 0 0), not #(1 2 3 4)
    //
    //  `reshape` snapshots its vector operand into tensor storage, so a
    //  hoisted initializer captured the pre-mutation zeros and every
    //  downstream matmul computed on them — wrong values, no error. The
    //  probe is order-only and needs no tensors at all:
    //  `(display "A") (define x (begin (display "B") 5)) (display "C")`
    //  printed "BAC" natively (the bytecode VM already printed "ABC").
    //
    //  So: a value define that appears after any body expression keeps its
    //  initializer at that source position — the letrec* head binds the slot
    //  unset and a `set!` is emitted in place. letrec* slots are activation
    //  cells read indirectly, so a hoisted lambda that closes over such a
    //  name still observes the value once the `set!` has run.
    //
    //  Function defines keep their hoisted lambda initializer: constructing a
    //  closure has no observable effect, and hoisting is what lets a body
    //  expression call a function whose define appears later. Leading value
    //  defines (before any body expression) are likewise unchanged — they are
    //  already first in source order.

    std::vector<eshkol_ast_t> defines;     // All internal defines, in source order
    std::vector<bool> defer_initializer;   // Parallel to `defines`
    std::vector<eshkol_ast_t> body_exprs;  // Non-define expressions + deferred
                                           // initializers, in source order

    // R7RS §5.3.2: splice any `(begin ...)` containing internal definitions
    // (including nested `begin`s) into the enclosing body before collecting
    // definitions.
    auto seq_contains_define = [](const auto& self, const eshkol_ast_t& e) -> bool {
        if (e.type == ESHKOL_OP && e.operation.op == ESHKOL_DEFINE_OP) return true;
        if (e.type == ESHKOL_OP && e.operation.op == ESHKOL_SEQUENCE_OP) {
            for (uint64_t j = 0; j < e.operation.sequence_op.num_expressions; ++j) {
                if (self(self, e.operation.sequence_op.expressions[j])) return true;
            }
        }
        return false;
    };
    auto flatten_body = [&](const auto& self, const eshkol_ast_t& e, std::vector<eshkol_ast_t>& out) -> void {
        if (e.type == ESHKOL_OP && e.operation.op == ESHKOL_SEQUENCE_OP &&
            seq_contains_define(seq_contains_define, e)) {
            for (uint64_t j = 0; j < e.operation.sequence_op.num_expressions; ++j) {
                self(self, e.operation.sequence_op.expressions[j], out);
            }
            return;
        }
        out.push_back(e);
    };
    std::vector<eshkol_ast_t> flat_expressions;
    flat_expressions.reserve(body_expressions.size());
    for (const auto& expr : body_expressions) {
        flatten_body(flatten_body, expr, flat_expressions);
    }

    bool seen_body_expression = false;
    for (size_t i = 0; i < flat_expressions.size(); i++) {
        const eshkol_ast_t& expr = flat_expressions[i];
        if (expr.type != ESHKOL_OP || expr.operation.op != ESHKOL_DEFINE_OP) {
            seen_body_expression = true;
            body_exprs.push_back(expr);
            continue;
        }

        const bool defer = seen_body_expression &&
                           !expr.operation.define_op.is_function &&
                           expr.operation.define_op.value != nullptr &&
                           expr.operation.define_op.name != nullptr;

        defines.push_back(expr);
        defer_initializer.push_back(defer);

        if (defer) {
            body_exprs.push_back(make_parser_set_ast(
                expr.operation.define_op.name,
                *expr.operation.define_op.value,
                filename_id,
                expr.line,
                expr.column));
        }
    }

    // R7RS §5.3.2: reject direct eager references to an internal definition
    // before its initializer has been evaluated (references inside a lambda
    // are delayed and allowed).
    if (!defines.empty()) {
        std::unordered_set<std::string> uninit;
        for (const auto& def : defines) {
            if (def.operation.define_op.name) uninit.insert(def.operation.define_op.name);
        }
        auto find_eager_ref = [](const auto& self, const eshkol_ast_t& e,
                                 const std::unordered_set<std::string>& targets) -> const char* {
            if (targets.empty()) return nullptr;
            if (e.type == ESHKOL_VAR && e.variable.id) {
                if (targets.count(e.variable.id)) return e.variable.id;
                return nullptr;
            }
            if (e.type != ESHKOL_OP) return nullptr;
            switch (e.operation.op) {
                case ESHKOL_LAMBDA_OP:
                case ESHKOL_QUOTE_OP:
                    return nullptr;
                case ESHKOL_CALL_OP:
                    if (e.operation.call_op.func) {
                        if (const char* r = self(self, *e.operation.call_op.func, targets)) return r;
                    }
                    for (uint64_t j = 0; j < e.operation.call_op.num_vars; ++j) {
                        if (const char* r = self(self, e.operation.call_op.variables[j], targets)) return r;
                    }
                    return nullptr;
                case ESHKOL_SEQUENCE_OP:
                    for (uint64_t j = 0; j < e.operation.sequence_op.num_expressions; ++j) {
                        if (const char* r = self(self, e.operation.sequence_op.expressions[j], targets)) return r;
                    }
                    return nullptr;
                case ESHKOL_SET_OP:
                    if (e.operation.set_op.value) {
                        if (const char* r = self(self, *e.operation.set_op.value, targets)) return r;
                    }
                    return nullptr;
                default:
                    return nullptr;
            }
        };
        for (size_t i = 0; i < defines.size(); ++i) {
            const auto& def = defines[i];
            if (!def.operation.define_op.is_function && !defer_initializer[i] &&
                def.operation.define_op.value) {
                if (const char* bad = find_eager_ref(find_eager_ref, *def.operation.define_op.value, uninit)) {
                    ::eshkol::parser_detail::parse_had_error() = true;
                    eshkol_error("variable '%s' referenced before initialization", bad);
                    result.type = ESHKOL_INVALID;
                    return result;
                }
            }
            if (def.operation.define_op.name) uninit.erase(def.operation.define_op.name);
        }
    }

    // Retain original variable names for the rest of this function so the
    // below code can continue to refer to `after_defines` semantically.
    std::vector<eshkol_ast_t>& after_defines = body_exprs;
    std::vector<eshkol_ast_t> before_defines;  // Unused under the new semantics

    // If no internal defines, return original body
    if (defines.empty()) {
        if (body_expressions.size() == 1) {
            return body_expressions[0];
        } else {
            // Create sequence
            result.type = ESHKOL_OP;
            result.operation.op = ESHKOL_SEQUENCE_OP;
            result.operation.sequence_op.num_expressions = body_expressions.size();
            result.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_expressions.size());
            for (size_t i = 0; i < body_expressions.size(); i++) {
                result.operation.sequence_op.expressions[i] = body_expressions[i];
            }
            return result;
        }
    }

    eshkol_debug("Transforming %zu internal defines to letrec*", defines.size());

    // Create letrec* AST (R7RS: internal defines use letrec* semantics)
    // letrec* evaluates bindings left-to-right, each can see previous bindings
    result.type = ESHKOL_OP;
    result.operation.op = ESHKOL_LETREC_STAR_OP;

    // Convert defines to bindings
    result.operation.let_op.num_bindings = defines.size();
    result.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(defines.size());
    result.operation.let_op.binding_types = nullptr;  // No type annotations for internal defines
    result.operation.let_op.name = nullptr;  // Not a named let

    for (size_t i = 0; i < defines.size(); i++) {
        const auto& def = defines[i];

        // Create variable node for binding
        eshkol_ast_t var_ast = {.type = ESHKOL_VAR};
        var_ast.variable.id = eshkol_ast_strdup(def.operation.define_op.name);
        var_ast.variable.data = nullptr;

        // Get value - if it's a function define, wrap in lambda
        eshkol_ast_t val_ast;
        if (def.operation.define_op.is_function) {
            // Create lambda for function definition
            val_ast.type = ESHKOL_OP;
            val_ast.operation.op = ESHKOL_LAMBDA_OP;
            val_ast.operation.lambda_op.num_params = def.operation.define_op.num_params;

            if (val_ast.operation.lambda_op.num_params > 0) {
                val_ast.operation.lambda_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(val_ast.operation.lambda_op.num_params);
                for (size_t j = 0; j < val_ast.operation.lambda_op.num_params; j++) {
                    val_ast.operation.lambda_op.parameters[j] = def.operation.define_op.parameters[j];
                }
            } else {
                val_ast.operation.lambda_op.parameters = nullptr;
            }

            val_ast.operation.lambda_op.body = def.operation.define_op.value;
            val_ast.operation.lambda_op.captured_vars = nullptr;
            val_ast.operation.lambda_op.num_captured = 0;
            val_ast.operation.lambda_op.is_variadic = def.operation.define_op.is_variadic;
            if (def.operation.define_op.rest_param) {
                val_ast.operation.lambda_op.rest_param = eshkol_ast_strdup(def.operation.define_op.rest_param);
            } else {
                val_ast.operation.lambda_op.rest_param = nullptr;
            }

            // HoTT type annotations - copy from define_op if present
            val_ast.operation.lambda_op.return_type = def.operation.define_op.return_type;
            if (val_ast.operation.lambda_op.num_params > 0 && def.operation.define_op.param_types) {
                val_ast.operation.lambda_op.param_types = eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(val_ast.operation.lambda_op.num_params);
                for (size_t j = 0; j < val_ast.operation.lambda_op.num_params; j++) {
                    val_ast.operation.lambda_op.param_types[j] = def.operation.define_op.param_types[j];
                }
            } else {
                val_ast.operation.lambda_op.param_types = nullptr;
            }
        } else if (defer_initializer[i]) {
            // Interspersed value define: the initializer stays at its source
            // position (emitted as a `set!` in the body above), so the slot is
            // bound unset here. Hoisting it would evaluate it before the body
            // expressions it was written after.
            // The slot's real type comes from the deferred initializer and is
            // synthesized at its `set!` site; TypeChecker::synthesizeLet()
            // recognizes an unset-and-later-assigned letrec* slot and keeps it
            // at the root supertype rather than narrowing it to Null.
            val_ast = eshkol_ast_t{};
            eshkol_ast_make_null(&val_ast);
            val_ast.line = def.line;
            val_ast.column = def.column;
            val_ast.node_id = eshkol_node_id_new(filename_id, def.line, def.column);
        } else {
            // Simple variable define - use value directly
            val_ast = *def.operation.define_op.value;
        }

        // Create binding as cons cell (var . val)
        result.operation.let_op.bindings[i].type = ESHKOL_CONS;
        result.operation.let_op.bindings[i].cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *result.operation.let_op.bindings[i].cons_cell.car = var_ast;
        result.operation.let_op.bindings[i].cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *result.operation.let_op.bindings[i].cons_cell.cdr = val_ast;
    }

    // Create body from expressions after defines
    eshkol_ast_t body;

    if (after_defines.empty()) {
        // No body expressions after defines - this is an error
        // But for robustness, return null
        eshkol_error("internal defines must be followed by at least one expression");
        eshkol_ast_make_null(&body);
    } else if (after_defines.size() == 1) {
        body = after_defines[0];
    } else {
        // Multiple expressions - wrap in sequence
        body.type = ESHKOL_OP;
        body.operation.op = ESHKOL_SEQUENCE_OP;
        body.operation.sequence_op.num_expressions = after_defines.size();
        body.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(after_defines.size());
        for (size_t i = 0; i < after_defines.size(); i++) {
            body.operation.sequence_op.expressions[i] = after_defines[i];
        }
    }

    result.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *result.operation.let_op.body = body;

    // If there are statements before the first define, wrap in sequence
    // (begin before1 before2 ... (letrec ...))
    if (!before_defines.empty()) {
        eshkol_ast_t final_result;
        final_result.type = ESHKOL_OP;
        final_result.operation.op = ESHKOL_SEQUENCE_OP;
        final_result.operation.sequence_op.num_expressions = before_defines.size() + 1;
        final_result.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(before_defines.size() + 1);

        // Copy before_defines statements first
        for (size_t i = 0; i < before_defines.size(); i++) {
            final_result.operation.sequence_op.expressions[i] = before_defines[i];
        }
        // Then the letrec
        final_result.operation.sequence_op.expressions[before_defines.size()] = result;

        return final_result;
    }

    return result;
}

// Analyze lambda for captured variables using STATIC AST ANALYSIS
// Returns a list of variable names that are captured from parent scope
// parent_defined_vars: variables available in the enclosing scope
/**
 * @brief Determines which outer-scope variables a lambda body captures, via static AST analysis.
 *
 * A referenced variable in @p lambda_body counts as a capture when it is
 * not one of @p params, not locally defined within @p lambda_body (per
 * collectBodyDefinedVariables()), and is present in @p parent_defined_vars
 * (the enclosing scope's defined names).
 *
 * @param lambda_body          The lambda's body AST.
 * @param params               The lambda's parameter list (these shadow outer bindings).
 * @param parent_defined_vars  Variable names defined in the enclosing scope.
 * @return The captured variable names.
 */
std::vector<std::string> analyzeLambdaCaptures(
    const eshkol_ast_t* lambda_body,
    const std::vector<eshkol_ast_t>& params,
    const std::set<std::string>& parent_defined_vars
) {
    // Collect parameter names (these shadow parent scope)
    std::set<std::string> param_names;
    for (const auto& param : params) {
        if (param.type == ESHKOL_VAR && param.variable.id) {
            param_names.insert(param.variable.id);
        }
    }
    
    // Collect variables defined in lambda body (these are local)
    std::set<std::string> local_defined;
    collectBodyDefinedVariables(lambda_body, local_defined);
    
    // Collect all variable references in lambda body
    std::set<std::string> all_refs;
    collectVariableReferences(lambda_body, all_refs);
    
    // Determine captures: referenced, not in params, not locally defined, but in parent scope
    std::vector<std::string> captures;
    for (const auto& var : all_refs) {
        if (param_names.count(var) == 0 &&          // Not a parameter
            local_defined.count(var) == 0 &&         // Not locally defined
            parent_defined_vars.count(var) > 0) {    // Available in parent scope
            captures.push_back(var);
            eshkol_debug("Lambda captures variable: %s", var.c_str());
        }
    }
    
    return captures;
}

// ===== END CLOSURE CAPTURE ANALYSIS =====

} // namespace parser_detail
} // namespace eshkol
