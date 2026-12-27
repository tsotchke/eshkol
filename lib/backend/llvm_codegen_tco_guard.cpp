// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

bool EshkolLLVMCodeGen::tailPositionHasSelfCall(const eshkol_ast_t* body,
                                 const std::string& loop_name) {
        if (!body || body->type != ESHKOL_OP) return false;
        const eshkol_operations_t* op = &body->operation;
        {
            enum class AstRoute {
                Call, If, Let, Sequence, And, When,
                Cond, Case, Guard, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::And,
                    ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::When,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                    ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP,
                    ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                    ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP,
                    ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP,
                    ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP,
                    ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                    ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP,
                    ESHKOL_FORALL_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP,
                    ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP,
                    ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP,
                    ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                    ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                    ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                    ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                    ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                    ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP,
                    ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                    ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP,
                    ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP,
                    ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                    ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP,
                    ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                const eshkol_ast_t* f = op->call_op.func;
                std::string name = (f && f->type == ESHKOL_VAR && f->variable.id)
                                       ? f->variable.id : std::string();
                if (name == loop_name) return true;
                if (name == "if") {
                    if (op->call_op.num_vars >= 2 &&
                        tailPositionHasSelfCall(&op->call_op.variables[1], loop_name)) return true;
                    if (op->call_op.num_vars >= 3 &&
                        tailPositionHasSelfCall(&op->call_op.variables[2], loop_name)) return true;
                }
                return false;
            }
            case AstRoute::If:
                if (op->call_op.num_vars >= 2 &&
                    tailPositionHasSelfCall(&op->call_op.variables[1], loop_name)) return true;
                if (op->call_op.num_vars >= 3 &&
                    tailPositionHasSelfCall(&op->call_op.variables[2], loop_name)) return true;
                return false;
            case AstRoute::Let:
                return tailPositionHasSelfCall(op->let_op.body, loop_name);
            case AstRoute::Sequence:
                if (op->sequence_op.num_expressions == 0) return false;
                return tailPositionHasSelfCall(
                    &op->sequence_op.expressions[op->sequence_op.num_expressions - 1],
                    loop_name);
            case AstRoute::And:
                if (op->sequence_op.num_expressions == 0) return false;
                return tailPositionHasSelfCall(
                    &op->sequence_op.expressions[op->sequence_op.num_expressions - 1],
                    loop_name);
            case AstRoute::When:
                if (op->call_op.num_vars <= 1) return false;
                return tailPositionHasSelfCall(
                    &op->call_op.variables[op->call_op.num_vars - 1], loop_name);
            case AstRoute::Cond:
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    const eshkol_ast_t* clause = &op->call_op.variables[i];
                    if (clause->type != ESHKOL_OP ||
                        clause->operation.op != ESHKOL_CALL_OP ||
                        clause->operation.call_op.num_vars == 0) continue;
                    uint64_t last = clause->operation.call_op.num_vars - 1;
                    if (tailPositionHasSelfCall(
                            &clause->operation.call_op.variables[last], loop_name)) return true;
                }
                return false;
            case AstRoute::Case:
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    const eshkol_ast_t* clause = &op->call_op.variables[i];
                    if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) continue;
                    const eshkol_ast_t* cbody = clause->cons_cell.cdr;
                    if (cbody->type != ESHKOL_OP ||
                        cbody->operation.op != ESHKOL_CALL_OP ||
                        cbody->operation.call_op.num_vars == 0) continue;
                    uint64_t last = cbody->operation.call_op.num_vars - 1;
                    if (tailPositionHasSelfCall(
                            &cbody->operation.call_op.variables[last], loop_name)) return true;
                }
                return false;
            case AstRoute::Guard:
                if (op->guard_op.body && op->guard_op.num_body_exprs > 0 &&
                    tailPositionHasSelfCall(&op->guard_op.body[0], loop_name)) return true;
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                    const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                    if (clause->type != ESHKOL_OP ||
                        clause->operation.op != ESHKOL_CALL_OP ||
                        clause->operation.call_op.num_vars == 0) continue;
                    uint64_t last = clause->operation.call_op.num_vars - 1;
                    if (tailPositionHasSelfCall(
                            &clause->operation.call_op.variables[last], loop_name)) return true;
                }
                return false;
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::guardCarriesLoop(const eshkol_operations_t* g, const std::string& loop_name) {
        return g->guard_op.body && g->guard_op.num_body_exprs > 0 &&
               tailPositionHasSelfCall(&g->guard_op.body[0], loop_name);
    }

EshkolLLVMCodeGen::GuardLoopClass EshkolLLVMCodeGen::classifyGuardForLoop(const eshkol_operations_t* g,
                                        const std::string& loop_name,
                                        const std::set<std::string>& loop_bound) {
        // Collapse: the innermost activation's handler provably always answers,
        // and answers with values the loop's own parameter storage already
        // holds. Requires a catch-all (so nothing is re-raised) and clauses
        // that cannot themselves raise (so nothing escapes sideways).
        bool catch_all = guardHasCatchAllClause(g);
        bool clauses_total = true;
        for (uint64_t i = 0; i < g->guard_op.num_clauses && clauses_total; i++) {
            const eshkol_ast_t* clause = &g->guard_op.clauses[i];
            if (clause->type != ESHKOL_OP ||
                clause->operation.op != ESHKOL_CALL_OP) {
                clauses_total = false;
                break;
            }
            const eshkol_ast_t* test = clause->operation.call_op.func;
            if (clause->operation.call_op.num_vars == 2 &&
                clause->operation.call_op.variables[0].type == ESHKOL_VAR &&
                clause->operation.call_op.variables[0].variable.id &&
                strcmp(clause->operation.call_op.variables[0].variable.id, "=>") == 0) {
                // The receiver application is a real call and may raise; do
                // not collapse a guard whose cond-style arrow clause can
                // transfer to an enclosing handler.
                clauses_total = false;
                break;
            }
            bool is_else = test && test->type == ESHKOL_VAR && test->variable.id &&
                           strcmp(test->variable.id, "else") == 0;
            if (!is_else && !guardClauseExprCannotRaise(test, loop_name)) {
                clauses_total = false;
                break;
            }
            for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                if (!guardClauseExprCannotRaise(&clause->operation.call_op.variables[j],
                                                loop_name)) {
                    clauses_total = false;
                    break;
                }
            }
        }
        if (catch_all && clauses_total) return GuardLoopClass::Collapse;

        // Replay: the frames stay and carry a snapshot of the loop parameters.
        // That restores everything the clauses can read PROVIDED they read only
        // parameters (and the guard's own exception variable, which the landing
        // pad recomputes) — never a binding the loop rebinds each iteration,
        // whose storage the next iteration has already overwritten.
        for (uint64_t i = 0; i < g->guard_op.num_clauses; i++) {
            const eshkol_ast_t* clause = &g->guard_op.clauses[i];
            for (const std::string& bound : loop_bound) {
                if (g->guard_op.var_name && bound == g->guard_op.var_name) continue;
                if (astReferencesVar(clause, bound)) return GuardLoopClass::Forbid;
            }
        }
        return GuardLoopClass::Replay;
    }

bool EshkolLLVMCodeGen::loopNeedsGuardReplay(const eshkol_ast_t* ast, const std::string& loop_name,
                              const std::set<std::string>& loop_bound) {
        if (!ast) return false;
        if (ast->type == ESHKOL_CONS) {
            return loopNeedsGuardReplay(ast->cons_cell.car, loop_name, loop_bound) ||
                   loopNeedsGuardReplay(ast->cons_cell.cdr, loop_name, loop_bound);
        }
        if (ast->type != ESHKOL_OP) return false;
        const eshkol_operations_t* op = &ast->operation;
        if (op->op == ESHKOL_GUARD_OP) {
            if (guardCarriesLoop(op, loop_name) &&
                classifyGuardForLoop(op, loop_name, loop_bound) == GuardLoopClass::Replay) {
                return true;
            }
            for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                if (loopNeedsGuardReplay(&op->guard_op.body[i], loop_name, loop_bound)) return true;
            }
            for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                if (loopNeedsGuardReplay(&op->guard_op.clauses[i], loop_name, loop_bound)) return true;
            }
            return false;
        }
        auto scanCallOperands = [&](const eshkol_operations_t* call) {
            if (loopNeedsGuardReplay(call->call_op.func, loop_name, loop_bound)) return true;
            for (uint64_t i = 0; i < call->call_op.num_vars; i++) {
                if (loopNeedsGuardReplay(&call->call_op.variables[i], loop_name, loop_bound)) return true;
            }
            return false;
        };
        {
            enum class AstRoute {
                If, Sequence, Let, Lambda, Define, Compose,
                Set, The, WithRegion, Borrow, Owned, Move,
                Shared, WeakRef, Tensor, Diff, Derivative, Taylor,
                Gradient, Jacobian, Hessian, Divergence, Curl, Laplacian,
                DirectionalDeriv, Raise, Values, CallWithValues, Match, CallCc,
                DynamicWind, LetValues, CaseLambda, LetSyntax, Parameterize, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::If,
                    ESHKOL_IF_OP, ESHKOL_CALL_OP, ESHKOL_COND_OP, ESHKOL_DO_OP,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                    ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                    ESHKOL_KB_QUERY_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP,
                    ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP,
                    ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FG_UPDATE_CPT_OP,
                    ESHKOL_FG_OBSERVE_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                    ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                    ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                    ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                    ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                    ESHKOL_SDNC_PRED_OP, ESHKOL_MAKE_PARAMETER_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Compose, ESHKOL_COMPOSE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Taylor,
                    ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Curl, ESHKOL_CURL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetSyntax,
                    ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP,
                    ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_CASE_OP,
                    ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                    ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_DEFINE_SYNTAX_OP,
                    ESHKOL_LOGIC_VAR_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP,
                    ESHKOL_SYNTAX_ERROR_OP
                >{}
            )) {
            case AstRoute::If:
                return scanCallOperands(op);
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (loopNeedsGuardReplay(&op->sequence_op.expressions[i], loop_name, loop_bound))
                        return true;
                }
                return false;
            case AstRoute::Let: {
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    const eshkol_ast_t* init_expr =
                        (binding->type == ESHKOL_CONS) ? binding->cons_cell.cdr : binding;
                    if (init_expr && loopNeedsGuardReplay(init_expr, loop_name, loop_bound))
                        return true;
                }
                return loopNeedsGuardReplay(op->let_op.body, loop_name, loop_bound);
            }
            case AstRoute::Lambda:
                return loopNeedsGuardReplay(op->lambda_op.body, loop_name, loop_bound);
            case AstRoute::Define:
                return loopNeedsGuardReplay(op->define_op.value, loop_name, loop_bound);
            case AstRoute::Compose:
                return loopNeedsGuardReplay(op->compose_op.func_a, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->compose_op.func_b, loop_name, loop_bound);
            case AstRoute::Set:
                return loopNeedsGuardReplay(op->set_op.value, loop_name, loop_bound);
            case AstRoute::The:
                return loopNeedsGuardReplay(op->the_op.expr, loop_name, loop_bound);
            case AstRoute::WithRegion:
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                    if (loopNeedsGuardReplay(&op->with_region_op.body[i], loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::Borrow:
                if (loopNeedsGuardReplay(op->borrow_op.value, loop_name, loop_bound)) return true;
                for (uint64_t i = 0; i < op->borrow_op.num_body_exprs; i++) {
                    if (loopNeedsGuardReplay(&op->borrow_op.body[i], loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::Owned:
                return loopNeedsGuardReplay(op->owned_op.value, loop_name, loop_bound);
            case AstRoute::Move:
                return loopNeedsGuardReplay(op->move_op.value, loop_name, loop_bound);
            case AstRoute::Shared:
                return loopNeedsGuardReplay(op->shared_op.value, loop_name, loop_bound);
            case AstRoute::WeakRef:
                return loopNeedsGuardReplay(op->weak_ref_op.value, loop_name, loop_bound);
            case AstRoute::Tensor:
                for (uint64_t i = 0; i < op->tensor_op.total_elements; i++) {
                    if (loopNeedsGuardReplay(&op->tensor_op.elements[i], loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::Diff:
                return loopNeedsGuardReplay(op->diff_op.expression, loop_name, loop_bound);
            case AstRoute::Derivative:
                return loopNeedsGuardReplay(op->derivative_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->derivative_op.point, loop_name, loop_bound);
            case AstRoute::Taylor:
                return loopNeedsGuardReplay(op->taylor_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->taylor_op.point, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->taylor_op.order, loop_name, loop_bound);
            case AstRoute::Gradient:
                return loopNeedsGuardReplay(op->gradient_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->gradient_op.point, loop_name, loop_bound);
            case AstRoute::Jacobian:
                return loopNeedsGuardReplay(op->jacobian_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->jacobian_op.point, loop_name, loop_bound);
            case AstRoute::Hessian:
                return loopNeedsGuardReplay(op->hessian_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->hessian_op.point, loop_name, loop_bound);
            case AstRoute::Divergence:
                return loopNeedsGuardReplay(op->divergence_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->divergence_op.point, loop_name, loop_bound);
            case AstRoute::Curl:
                return loopNeedsGuardReplay(op->curl_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->curl_op.point, loop_name, loop_bound);
            case AstRoute::Laplacian:
                return loopNeedsGuardReplay(op->laplacian_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->laplacian_op.point, loop_name, loop_bound);
            case AstRoute::DirectionalDeriv:
                return loopNeedsGuardReplay(op->directional_deriv_op.function, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->directional_deriv_op.point, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->directional_deriv_op.direction, loop_name, loop_bound);
            case AstRoute::Raise:
                return loopNeedsGuardReplay(op->raise_op.exception, loop_name, loop_bound);
            case AstRoute::Values:
                for (uint64_t i = 0; i < op->values_op.num_values; i++) {
                    if (loopNeedsGuardReplay(&op->values_op.expressions[i], loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::CallWithValues:
                return loopNeedsGuardReplay(op->call_with_values_op.producer, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->call_with_values_op.consumer, loop_name, loop_bound);
            case AstRoute::Match:
                if (loopNeedsGuardReplay(op->match_op.expr, loop_name, loop_bound)) return true;
                for (uint64_t i = 0; i < op->match_op.num_clauses; i++) {
                    if (loopNeedsGuardReplay(op->match_op.clauses[i].guard, loop_name, loop_bound) ||
                        loopNeedsGuardReplay(op->match_op.clauses[i].body, loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::CallCc:
                return loopNeedsGuardReplay(op->call_cc_op.proc, loop_name, loop_bound);
            case AstRoute::DynamicWind:
                return loopNeedsGuardReplay(op->dynamic_wind_op.before, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->dynamic_wind_op.thunk, loop_name, loop_bound) ||
                       loopNeedsGuardReplay(op->dynamic_wind_op.after, loop_name, loop_bound);
            case AstRoute::LetValues:
                for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                    if (loopNeedsGuardReplay(&op->let_values_op.producers[i], loop_name, loop_bound)) return true;
                }
                return loopNeedsGuardReplay(op->let_values_op.body, loop_name, loop_bound);
            case AstRoute::CaseLambda:
                for (uint64_t i = 0; i < op->case_lambda_op.num_clauses; i++) {
                    if (loopNeedsGuardReplay(&op->case_lambda_op.clauses[i], loop_name, loop_bound)) return true;
                }
                return false;
            case AstRoute::LetSyntax:
                return loopNeedsGuardReplay(op->let_syntax_op.body, loop_name, loop_bound);
            case AstRoute::Parameterize:
                for (uint64_t i = 0; i < op->parameterize_op.num_bindings; i++) {
                    if (loopNeedsGuardReplay(&op->parameterize_op.params[i], loop_name, loop_bound) ||
                        loopNeedsGuardReplay(&op->parameterize_op.values[i], loop_name, loop_bound)) return true;
                }
                return loopNeedsGuardReplay(op->parameterize_op.body, loop_name, loop_bound);
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

void EshkolLLVMCodeGen::setupGuardReplayForLoop(eshkol::BindingCodegen::TailCallContext& tco_ctx,
                                 const eshkol_ast_t* loop_body,
                                 const std::string& loop_name) {
        tco_ctx.guard_replay = false;
        tco_ctx.guard_replay_mark = nullptr;
        tco_ctx.guard_replay_slots = nullptr;
        tco_ctx.open_guard_forbid = 0;
        tco_loop_bound_names_.clear();
        if (!loop_body) return;

        // Recorded on the codegen object as well: codegenGuard classifies each
        // guard as it reaches it, long after this loop's body AST is out of
        // reach, and needs the same binder set to do it.
        collectLoopBoundNames(loop_body, tco_loop_bound_names_);
        for (const std::string& pname : tco_ctx.param_names) {
            tco_loop_bound_names_.erase(pname);
        }
        if (!loopNeedsGuardReplay(loop_body, loop_name, tco_loop_bound_names_)) return;

        Function* fn = builder->GetInsertBlock()->getParent();
        if (!fn || fn->empty()) return;

        // Entry-block storage: a longjmp back into this frame clobbers every
        // register, and llvm.stackrestore on the back edge reclaims everything
        // allocated inside the loop — so both of these have to live above both.
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        BasicBlock& entry_bb = fn->getEntryBlock();
        builder->SetInsertPoint(&entry_bb, entry_bb.begin());
        AllocaInst* mark_slot = builder->CreateAlloca(int64_type, nullptr, "guard_replay_mark");
        AllocaInst* snap_slots = builder->CreateAlloca(
            tagged_value_type,
            ConstantInt::get(int64_type, (uint64_t)(
                tco_ctx.param_allocas.empty() ? 1 : tco_ctx.param_allocas.size())),
            "guard_replay_slots");
        builder->restoreIP(saved_ip);

        builder->CreateStore(
            builder->CreateCall(getGuardReplayFn(GuardReplayFn::Depth), {}, "guard_chain_mark"),
            mark_slot);

        tco_ctx.guard_replay = true;
        tco_ctx.guard_replay_mark = mark_slot;
        tco_ctx.guard_replay_slots = snap_slots;
        eshkol_debug("SW-58: loop '%s' uses the guard replay lowering (arity %zu)",
                     loop_name.c_str(), tco_ctx.param_allocas.size());
    }

Function* EshkolLLVMCodeGen::getGuardReplayFn(GuardReplayFn which) {
        const char* name = nullptr;
        FunctionType* ty = nullptr;
        switch (which) {
            case GuardReplayFn::Depth:
                name = "eshkol_exception_handler_depth";
                ty = FunctionType::get(int64_type, {}, false);
                break;
            case GuardReplayFn::UnwindTo:
                name = "eshkol_exception_handlers_unwind_to";
                ty = FunctionType::get(builder->getVoidTy(), {int64_type}, false);
                break;
            case GuardReplayFn::Snapshot:
                name = "eshkol_guard_replay_snapshot";
                ty = FunctionType::get(builder->getVoidTy(),
                                       {builder->getPtrTy(), int64_type, int64_type}, false);
                break;
            case GuardReplayFn::Restore:
                name = "eshkol_guard_replay_restore";
                ty = FunctionType::get(builder->getInt32Ty(),
                                       {builder->getPtrTy(), int64_type}, false);
                break;
        }
        Function* f = module->getFunction(name);
        if (!f) {
            f = Function::Create(ty, Function::ExternalLinkage, name, module.get());
        }
        return f;
    }

void EshkolLLVMCodeGen::emitGuardReplayUnwindAt(Value* mark_slot) {
        if (!mark_slot) return;
        if (builder->GetInsertBlock() && builder->GetInsertBlock()->getTerminator()) return;
        Value* mark = builder->CreateLoad(int64_type, mark_slot, "guard_replay_mark_v");
        builder->CreateCall(getGuardReplayFn(GuardReplayFn::UnwindTo), {mark});
    }

bool EshkolLLVMCodeGen::isInTailPosition(const eshkol_ast_t* expr, const eshkol_ast_t* body) {
        if (!expr || !body) return false;

        // Direct match - expr IS the body
        if (expr == body) return true;

        // Handle operations
        if (body->type == ESHKOL_OP) {
            const eshkol_operations_t* op = &body->operation;

            {
                enum class AstRoute {
                    Call, If, Let, Sequence, Guard, Cond,
                    Case, When, And, OtherOperations
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::When,
                        ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::And,
                        ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                        ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                        ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP,
                        ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                        ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP,
                        ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP,
                        ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP,
                        ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                        ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP,
                        ESHKOL_FORALL_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP,
                        ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP,
                        ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP,
                        ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                        ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                        ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                        ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                        ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                        ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP,
                        ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                        ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP,
                        ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP,
                        ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                        ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP,
                        ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                    >{}
                )) {
                case AstRoute::Call: {
                    // PARSER QUIRK: "if" is stored as CALL_OP with func name "if"
                    std::string call_name = (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                                            op->call_op.func->variable.id) ?
                                            op->call_op.func->variable.id : "";
                    if (call_name == "if") {
                        // IF is stored as CALL_OP: variables[0]=cond, [1]=then, [2]=else
                        // Both branches (then/else) are in tail position
                        if (op->call_op.num_vars >= 2 &&
                            isInTailPosition(expr, &op->call_op.variables[1])) {
                            return true;
                        }
                        if (op->call_op.num_vars >= 3 &&
                            isInTailPosition(expr, &op->call_op.variables[2])) {
                            return true;
                        }
                        return false;
                    }
                    // Regular call: check if expr IS this call
                    return (expr->type == ESHKOL_OP && &expr->operation == op);
                }

                case AstRoute::If:
                    // IF_OP uses call_op: variables[0]=cond, [1]=then, [2]=else
                    // Both branches (then/else) are in tail position
                    if (op->call_op.num_vars >= 2 &&
                        isInTailPosition(expr, &op->call_op.variables[1])) {
                        return true;
                    }
                    if (op->call_op.num_vars >= 3 &&
                        isInTailPosition(expr, &op->call_op.variables[2])) {
                        return true;
                    }
                    return false;

                case AstRoute::Let:
                    // Body of let is in tail position
                    return isInTailPosition(expr, op->let_op.body);

                case AstRoute::Sequence:
                    // Last expression in sequence is in tail position
                    if (op->sequence_op.num_expressions > 0) {
                        return isInTailPosition(expr,
                            &op->sequence_op.expressions[op->sequence_op.num_expressions - 1]);
                    }
                    return false;

                case AstRoute::Guard:
                    // ESH-0222: guard used to fall through to `default: return
                    // false`, so isSelfTailRecursive() could never see a
                    // self-call buried in a guard as tail — even when it
                    // genuinely was (Selene's resident tick loop: the guard's
                    // protected body's last expression, and each handler
                    // clause's last expression, both recurse). That silently
                    // disabled TCO and fell back to unbounded real recursion.
                    //
                    // guard's body is parser-normalized to a single node
                    // (body[0]); whatever tail position guard itself has, that
                    // node inherits.
                    if (op->guard_op.body && op->guard_op.num_body_exprs > 0 &&
                        isInTailPosition(expr, &op->guard_op.body[0])) {
                        return true;
                    }
                    // A handler clause's LAST body expression is also in tail
                    // position — it's what the whole `guard` evaluates to when
                    // that clause fires.
                    for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                        const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                        if (clause->type == ESHKOL_OP &&
                            clause->operation.op == ESHKOL_CALL_OP &&
                            clause->operation.call_op.num_vars > 0) {
                            uint64_t last = clause->operation.call_op.num_vars - 1;
                            if (isInTailPosition(expr, &clause->operation.call_op.variables[last])) {
                                return true;
                            }
                        }
                    }
                    return false;

                case AstRoute::Cond:
                    // COND_OP uses call_op: each variables[i] is a clause,
                    // itself a CALL_OP whose func is the test (NOT tail) and
                    // whose variables are the clause body (implicit begin).
                    // Only the LAST body expression of each clause inherits
                    // cond's own tail position; an `else` clause has the same
                    // shape (func names "else"). Mirrors the tail rules in
                    // TailCallCodegen::allSelfCallsInTailPosition (COND_OP).
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_OP ||
                            clause->operation.op != ESHKOL_CALL_OP ||
                            clause->operation.call_op.num_vars == 0 ||
                            eshkol::arrowClauseReceiver(clause)) {
                            continue;
                        }
                        uint64_t last = clause->operation.call_op.num_vars - 1;
                        if (isInTailPosition(expr,
                                &clause->operation.call_op.variables[last])) {
                            return true;
                        }
                    }
                    return false;

                case AstRoute::Case:
                    // CASE_OP uses call_op: func = key (NOT tail),
                    // variables[i] = clause CONS(car=datums, cdr=body). The
                    // body is a CALL_OP(func unused, variables=body exprs);
                    // only its LAST expression inherits case's tail position.
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) {
                            continue;
                        }
                        const eshkol_ast_t* body = clause->cons_cell.cdr;
                        if (body->type != ESHKOL_OP ||
                            body->operation.op != ESHKOL_CALL_OP ||
                            body->operation.call_op.num_vars == 0 ||
                            eshkol::arrowClauseReceiver(body)) {
                            continue;
                        }
                        uint64_t last = body->operation.call_op.num_vars - 1;
                        if (isInTailPosition(expr,
                                &body->operation.call_op.variables[last])) {
                            return true;
                        }
                    }
                    return false;

                case AstRoute::When:
                    // when/unless use call_op: variables[0] = test (NOT tail),
                    // variables[1..] = body (implicit begin). Only the LAST
                    // body expression is in tail position.
                    if (op->call_op.num_vars > 1) {
                        return isInTailPosition(expr,
                            &op->call_op.variables[op->call_op.num_vars - 1]);
                    }
                    return false;

                case AstRoute::And:
                    // and/or use sequence_op: every operand but the last is a
                    // (non-tail) short-circuit test; only the LAST operand
                    // supplies the result and inherits the form's tail position.
                    if (op->sequence_op.num_expressions > 0) {
                        return isInTailPosition(expr,
                            &op->sequence_op.expressions[
                                op->sequence_op.num_expressions - 1]);
                    }
                    return false;

                case AstRoute::OtherOperations:
                    return false;
            }
            }
        }

        return false;
    }

size_t EshkolLLVMCodeGen::countAllRecursiveCalls(const eshkol_ast_t* ast, const std::string& func_name) {
        if (!ast) return 0;

        size_t count = 0;

        if (ast->type == ESHKOL_OP) {
            const eshkol_operations_t* op = &ast->operation;

            {
                enum class AstRoute {
                    Call, If, Let, Sequence, Cond, Case,
                    When, And, Guard, Lambda, OtherOperations
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::When,
                        ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::And,
                        ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                        ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP,
                        ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                        ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                        ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP,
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
                    std::string call_name = (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                                            op->call_op.func->variable.id) ?
                                            op->call_op.func->variable.id : "(unknown)";

                    // Handle "if" specially
                    if (call_name == "if") {
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            count += countAllRecursiveCalls(&op->call_op.variables[i], func_name);
                        }
                        break;
                    }

                    // Count if this is a recursive call
                    if (call_name == func_name) {
                        count++;
                    }
                    // ESH-0227: (apply f ...) with f == func_name is also a
                    // self-recursive call (routed through apply). Count it so a
                    // define whose ONLY recursion is apply-based is not
                    // mis-classified as non-recursive (total==0 short-circuit),
                    // which would leave TCO disabled and the apply loop
                    // overflowing the stack.
                    if (call_name == "apply" && op->call_op.num_vars >= 1) {
                        const eshkol_ast_t* applied = &op->call_op.variables[0];
                        if (applied->type == ESHKOL_VAR && applied->variable.id &&
                            func_name == applied->variable.id) {
                            count++;
                        }
                    }
                    // Recurse into arguments
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        count += countAllRecursiveCalls(&op->call_op.variables[i], func_name);
                    }
                    break;
                }

                case AstRoute::If:
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        count += countAllRecursiveCalls(&op->call_op.variables[i], func_name);
                    }
                    break;

                case AstRoute::Let:
                    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &op->let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            count += countAllRecursiveCalls(binding->cons_cell.cdr, func_name);
                        }
                    }
                    count += countAllRecursiveCalls(op->let_op.body, func_name);
                    break;

                case AstRoute::Sequence:
                    for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                        count += countAllRecursiveCalls(&op->sequence_op.expressions[i], func_name);
                    }
                    break;

                case AstRoute::Cond:
                    // Each clause (CALL_OP) has func = test and variables =
                    // body. Count self-calls in BOTH (tail and non-tail) so the
                    // total matches findTailCalls' tail-only count only when
                    // every self-call is genuinely in tail position.
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_OP ||
                            clause->operation.op != ESHKOL_CALL_OP) {
                            continue;
                        }
                        count += countAllRecursiveCalls(clause->operation.call_op.func, func_name);
                        for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                            count += countAllRecursiveCalls(
                                &clause->operation.call_op.variables[j], func_name);
                        }
                    }
                    break;

                case AstRoute::Case:
                    // func = key expression; each clause is CONS(car=datums,
                    // cdr=body CALL_OP). Datums are quoted literals (no calls);
                    // count the key and every clause body expression.
                    count += countAllRecursiveCalls(op->call_op.func, func_name);
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) continue;
                        const eshkol_ast_t* body = clause->cons_cell.cdr;
                        if (body->type != ESHKOL_OP ||
                            body->operation.op != ESHKOL_CALL_OP) continue;
                        for (uint64_t j = 0; j < body->operation.call_op.num_vars; j++) {
                            count += countAllRecursiveCalls(
                                &body->operation.call_op.variables[j], func_name);
                        }
                    }
                    break;

                case AstRoute::When:
                    // variables[0] = test, variables[1..] = body; count all.
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        count += countAllRecursiveCalls(&op->call_op.variables[i], func_name);
                    }
                    break;

                case AstRoute::And:
                    // sequence_op operands; count self-calls in all of them.
                    for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                        count += countAllRecursiveCalls(&op->sequence_op.expressions[i], func_name);
                    }
                    break;

                case AstRoute::Guard:
                    // ESH-0222: previously fell to `default: break`, so a
                    // self-call hidden inside a guard body/handler was
                    // completely invisible to this counter — total_recursive_calls
                    // silently came out as 0 for functions whose only
                    // recursion lives inside a `guard`, which made
                    // isSelfTailRecursive() report "no recursion at all" and
                    // disable TCO outright (the exact shape of Selene's
                    // resident tick loop: `(define (loop ...) (if ... (guard
                    // ...)))`).
                    if (op->guard_op.body && op->guard_op.num_body_exprs > 0) {
                        count += countAllRecursiveCalls(&op->guard_op.body[0], func_name);
                    }
                    for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                        const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                        if (clause->type == ESHKOL_OP && clause->operation.op == ESHKOL_CALL_OP) {
                            for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                                count += countAllRecursiveCalls(&clause->operation.call_op.variables[j], func_name);
                            }
                        }
                    }
                    break;

                case AstRoute::Lambda:
                    // Don't recurse into nested lambdas - they have their own scope
                    break;

                case AstRoute::OtherOperations:
                    break;
            }
            }
        }
        return count;
    }

void EshkolLLVMCodeGen::findTailCalls(const eshkol_ast_t* ast, const eshkol_ast_t* body,
                       const std::string& func_name,
                       std::vector<const eshkol_operations_t*>& tail_calls) {
        if (!ast) return;

        if (ast->type == ESHKOL_OP) {
            const eshkol_operations_t* op = &ast->operation;

            {
                enum class AstRoute {
                    Call, If, Let, Sequence, Cond, Case,
                    When, And, Guard, Lambda, OtherOperations
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::When,
                        ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::And,
                        ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                        ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP,
                        ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                        ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                        ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP,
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
                    // Check if this is a call to the function we're looking for
                    std::string call_name = (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                                            op->call_op.func->variable.id) ?
                                            op->call_op.func->variable.id : "(unknown)";

                    // PARSER QUIRK: "if" is stored as CALL_OP with func name "if"
                    // Handle it specially as an if expression
                    if (call_name == "if") {
                        // IF is stored as CALL_OP: variables[0]=cond, [1]=then, [2]=else
                        // Both branches (then/else) are in tail position
                        if (op->call_op.num_vars >= 1) {
                            findTailCalls(&op->call_op.variables[0], body, func_name, tail_calls);
                        }
                        if (op->call_op.num_vars >= 2) {
                            findTailCalls(&op->call_op.variables[1], body, func_name, tail_calls);
                        }
                        if (op->call_op.num_vars >= 3) {
                            findTailCalls(&op->call_op.variables[2], body, func_name, tail_calls);
                        }
                        break;
                    }

                    if (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                        op->call_op.func->variable.id &&
                        std::string(op->call_op.func->variable.id) == func_name) {
                        // Check if this call is in tail position
                        bool in_tail = isInTailPosition(ast, body);
                        if (in_tail) {
                            tail_calls.push_back(op);
                        }
                    }
                    // ESH-0227: (apply f ...) with f == func_name in tail
                    // position is a tail self-call routed through apply. Record
                    // it so isSelfTailRecursive's all-in-tail equality holds for
                    // apply-based loops (this vector is used only for its size;
                    // codegenApply performs the actual back-edge rewrite). A
                    // non-tail apply-self-call is deliberately NOT recorded, so
                    // it makes the counts differ and correctly disables TCO.
                    if (call_name == "apply" && op->call_op.num_vars >= 1) {
                        const eshkol_ast_t* applied = &op->call_op.variables[0];
                        if (applied->type == ESHKOL_VAR && applied->variable.id &&
                            func_name == std::string(applied->variable.id) &&
                            isInTailPosition(ast, body)) {
                            tail_calls.push_back(op);
                        }
                    }
                    // Recurse into arguments
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        findTailCalls(&op->call_op.variables[i], body, func_name, tail_calls);
                    }
                    break;
                }

                case AstRoute::If:
                    // IF_OP uses call_op: variables[0]=cond, [1]=then, [2]=else
                    // Search condition and both branches
                    if (op->call_op.num_vars >= 1) {
                        findTailCalls(&op->call_op.variables[0], body, func_name, tail_calls);
                    }
                    if (op->call_op.num_vars >= 2) {
                        findTailCalls(&op->call_op.variables[1], body, func_name, tail_calls);
                    }
                    if (op->call_op.num_vars >= 3) {
                        findTailCalls(&op->call_op.variables[2], body, func_name, tail_calls);
                    }
                    break;

                case AstRoute::Let:
                    // Search bindings
                    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &op->let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            findTailCalls(binding->cons_cell.cdr, body, func_name, tail_calls);
                        }
                    }
                    findTailCalls(op->let_op.body, body, func_name, tail_calls);
                    break;

                case AstRoute::Sequence:
                    for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                        findTailCalls(&op->sequence_op.expressions[i], body, func_name, tail_calls);
                    }
                    break;

                case AstRoute::Cond:
                    // Walk into every clause's test (func) and body exprs.
                    // isInTailPosition (now COND-aware) decides which reached
                    // self-calls actually qualify as tail. Without this case
                    // the switch fell to `default: break` and no self-call in a
                    // cond was ever recorded — so isSelfTailRecursive saw
                    // tail_calls=0 != total>0 and disabled TCO (the exact
                    // reason the earlier cond/case attempt was a no-op: it
                    // updated isInTailPosition + countAllRecursiveCalls but
                    // left THIS function untouched).
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_OP ||
                            clause->operation.op != ESHKOL_CALL_OP) {
                            continue;
                        }
                        findTailCalls(clause->operation.call_op.func, body, func_name, tail_calls);
                        for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                            findTailCalls(&clause->operation.call_op.variables[j],
                                          body, func_name, tail_calls);
                        }
                    }
                    break;

                case AstRoute::Case:
                    findTailCalls(op->call_op.func, body, func_name, tail_calls);
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) continue;
                        const eshkol_ast_t* body_ast = clause->cons_cell.cdr;
                        if (body_ast->type != ESHKOL_OP ||
                            body_ast->operation.op != ESHKOL_CALL_OP) continue;
                        for (uint64_t j = 0; j < body_ast->operation.call_op.num_vars; j++) {
                            findTailCalls(&body_ast->operation.call_op.variables[j],
                                          body, func_name, tail_calls);
                        }
                    }
                    break;

                case AstRoute::When:
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        findTailCalls(&op->call_op.variables[i], body, func_name, tail_calls);
                    }
                    break;

                case AstRoute::And:
                    for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                        findTailCalls(&op->sequence_op.expressions[i], body, func_name, tail_calls);
                    }
                    break;

                case AstRoute::Guard:
                    // ESH-0222: search guard's protected body and every
                    // handler clause for self-calls; isInTailPosition() (now
                    // guard-aware) decides which ones actually qualify.
                    if (op->guard_op.body && op->guard_op.num_body_exprs > 0) {
                        findTailCalls(&op->guard_op.body[0], body, func_name, tail_calls);
                    }
                    for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                        const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                        if (clause->type == ESHKOL_OP && clause->operation.op == ESHKOL_CALL_OP) {
                            for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                                findTailCalls(&clause->operation.call_op.variables[j], body, func_name, tail_calls);
                            }
                        }
                    }
                    break;

                case AstRoute::Lambda:
                    // Don't recurse into nested lambdas - they have their own scope
                    break;

                case AstRoute::OtherOperations:
                    break;
            }
            }
        }
    }

void EshkolLLVMCodeGen::collectMutualTailCallSites(const eshkol_ast_t* ast, const eshkol_ast_t* body,
                                     const std::string& self_name) {
        if (!ast) return;

        if (ast->type == ESHKOL_OP) {
            const eshkol_operations_t* op = &ast->operation;

            {
                enum class AstRoute {
                    Call, If, Sequence, Let, Cond, Case,
                    When, And, Lambda, OtherOperations
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::When,
                        ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::And,
                        ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                        ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP,
                        ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                        ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                        ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP,
                        ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP,
                        ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP,
                        ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP,
                        ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP,
                        ESHKOL_GUARD_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP,
                        ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP,
                        ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP,
                        ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                        ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                        ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                        ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                        ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                        ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP,
                        ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                        ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP,
                        ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP,
                        ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                        ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP,
                        ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                    >{}
                )) {
                case AstRoute::Call: {
                    std::string call_name = (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                                            op->call_op.func->variable.id) ?
                                            op->call_op.func->variable.id : "";

                    if (call_name == "if") {
                        // IF: condition is NOT tail, both branches inherit tail position
                        // Don't recurse into condition for tail-call collection
                        if (op->call_op.num_vars >= 2)
                            collectMutualTailCallSites(&op->call_op.variables[1], body, self_name);
                        if (op->call_op.num_vars >= 3)
                            collectMutualTailCallSites(&op->call_op.variables[2], body, self_name);
                        break;
                    }

                    if (call_name == "begin") {
                        // BEGIN: only last expression is in tail position
                        if (op->call_op.num_vars > 0)
                            collectMutualTailCallSites(
                                &op->call_op.variables[op->call_op.num_vars - 1], body, self_name);
                        break;
                    }

                    // Regular function call: check if it's in tail position and not self-recursive
                    if (!call_name.empty() && call_name != self_name &&
                        call_name != "if" && call_name != "begin" && call_name != "and" &&
                        call_name != "or" && call_name != "not" && call_name != "when" &&
                        call_name != "unless" && call_name != "cond" && call_name != "case" &&
                        call_name != "let" && call_name != "let*" && call_name != "letrec" &&
                        call_name != "letrec*" && call_name != "define" && call_name != "set!" &&
                        call_name != "display" && call_name != "newline" && call_name != "write") {
                        if (isInTailPosition(ast, body)) {
                            mutual_tail_call_sites_.insert(&ast->operation);
                            eshkol_debug("Mutual TCO: found tail call to %s in %s",
                                        call_name.c_str(), self_name.c_str());
                        }
                    }
                    // Don't recurse into arguments — they are NOT in tail position
                    break;
                }

                case AstRoute::If:
                    // Both branches inherit tail position
                    if (op->call_op.num_vars >= 2)
                        collectMutualTailCallSites(&op->call_op.variables[1], body, self_name);
                    if (op->call_op.num_vars >= 3)
                        collectMutualTailCallSites(&op->call_op.variables[2], body, self_name);
                    break;

                case AstRoute::Sequence:
                    // Only last expression is in tail position
                    if (op->sequence_op.num_expressions > 0)
                        collectMutualTailCallSites(
                            &op->sequence_op.expressions[op->sequence_op.num_expressions - 1],
                            body, self_name);
                    break;

                case AstRoute::Let:
                    // Body inherits tail position
                    collectMutualTailCallSites(op->let_op.body, body, self_name);
                    break;

                // ESH-0102b: the six non-`if` conditional forms.
                //
                // This walker decides which call sites are OFFERED to the
                // mutual-TCO lowering in codegenCall; isInTailPosition() then
                // confirms each offer. Until this fix the walker only descended
                // through `if` / `begin` / `let`, while isInTailPosition already
                // understood cond, case, when, unless, and, or — so the ORACLE
                // was strictly wider than the TRAVERSAL and a mutual tail call
                // spelled with any of those six forms was never even considered.
                // It lowered to an ordinary call, grew the native stack one frame
                // per hop, and died of stack exhaustion (SIGBUS with the fatal-
                // signal diagnostic) a few million hops in, while the identical
                // program spelled with `if` ran flat. R7RS section 3.5 makes all
                // of these tail positions, so this was a conformance defect, not
                // a missing optimization. The traversal below mirrors, form for
                // form, the tail rules already encoded in isInTailPosition().
                //
                // GUARD_OP is still NOT descended into, and the tail-transfer
                // dispatcher does not change that — for a reason deeper than the
                // one #478 recorded.
                //
                // #478 excluded it because `musttail` discards the caller frame
                // and would skip the handler-stack pop that leaving a `guard`
                // owes. A transfer does not have that problem: it returns, so the
                // pop happens. But performing the pop is the WRONG THING. R7RS
                // 7.3 derives `guard` from `with-exception-handler` wrapping the
                // body, so the handler is installed for the body's entire dynamic
                // extent — a call in a guard body is NOT in a tail context, and
                // the guard must still be able to catch what the callee raises.
                // Measured against chibi-scheme 0.12 (R7RS reference), with the
                // fixtures in the PR's evidence directory:
                //
                //   (define (a n) (guard (e (#t (list 'caught-by-a n))) (b n)))
                //   (define (b n) (if (= n 0) (raise 'boom) (a (- n 1))))
                //   (a 3)   =>  reference (caught-by-a 0);  Eshkol (caught-by-a 0)
                //
                // With the site transferred, `a` pops its handler before `b`
                // runs and the same program reports an unhandled exception; the
                // nested-guard variant answers with the WRONG handler. Making it
                // sound is not a matter of where the pop goes: the handler's
                // escape target is a `jmp_buf` in the frame a transfer destroys,
                // so a guard can only survive a tail transfer once its handler is
                // a heap-owned continuation the driver can invoke, rather than a
                // setjmp landing pad (ADR-0006 §4). Until then a tail call under
                // `guard` keeps its ordinary, bounded, loud lowering.
                //
                // isInTailPosition() still answers `true` for these positions —
                // it is consulted by the self-TCO path as well, whose separate
                // treatment of guard bodies (ESH-0222) is what SW-58 records.
                // See docs/reference/language/tail-calls.md.

                case AstRoute::Cond:
                    // COND_OP uses call_op: each variables[i] is a clause, itself
                    // a CALL_OP whose func is the test (NOT tail) and whose vars
                    // are the clause body (implicit begin). Only the LAST body
                    // expression of each clause inherits cond's tail position.
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_OP ||
                            clause->operation.op != ESHKOL_CALL_OP ||
                            clause->operation.call_op.num_vars == 0 ||
                            eshkol::arrowClauseReceiver(clause)) {
                            continue;
                        }
                        uint64_t last = clause->operation.call_op.num_vars - 1;
                        collectMutualTailCallSites(
                            &clause->operation.call_op.variables[last], body, self_name);
                    }
                    break;

                case AstRoute::Case:
                    // CASE_OP uses call_op: func = key (NOT tail), variables[i] =
                    // clause CONS(car=datums, cdr=body). The body is a CALL_OP
                    // whose LAST expression inherits case's tail position.
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* clause = &op->call_op.variables[i];
                        if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) {
                            continue;
                        }
                        const eshkol_ast_t* clause_body = clause->cons_cell.cdr;
                        if (clause_body->type != ESHKOL_OP ||
                            clause_body->operation.op != ESHKOL_CALL_OP ||
                            clause_body->operation.call_op.num_vars == 0 ||
                            eshkol::arrowClauseReceiver(clause_body)) {
                            continue;
                        }
                        uint64_t last = clause_body->operation.call_op.num_vars - 1;
                        collectMutualTailCallSites(
                            &clause_body->operation.call_op.variables[last], body, self_name);
                    }
                    break;

                case AstRoute::When:
                    // when/unless use call_op: variables[0] = test (NOT tail),
                    // variables[1..] = body (implicit begin). Only the LAST body
                    // expression is in tail position.
                    if (op->call_op.num_vars > 1) {
                        collectMutualTailCallSites(
                            &op->call_op.variables[op->call_op.num_vars - 1], body, self_name);
                    }
                    break;

                case AstRoute::And:
                    // and/or use sequence_op: every operand but the last is a
                    // (non-tail) short-circuit test; only the LAST operand
                    // supplies the result and inherits the form's tail position.
                    if (op->sequence_op.num_expressions > 0) {
                        collectMutualTailCallSites(
                            &op->sequence_op.expressions[
                                op->sequence_op.num_expressions - 1],
                            body, self_name);
                    }
                    break;

                case AstRoute::Lambda:
                    // Don't recurse into nested lambdas
                    break;

                case AstRoute::OtherOperations:
                    break;
            }
            }
        }
    }

bool EshkolLLVMCodeGen::isSelfTailRecursive(const eshkol_operations_t* op, const std::string& func_name) {
        if (!op) return false;

        // Get the body based on operation type
        const eshkol_ast_t* body = nullptr;
        if (op->op == ESHKOL_LAMBDA_OP) {
            body = op->lambda_op.body;
        } else if (op->op == ESHKOL_DEFINE_OP && op->define_op.is_function) {
            body = op->define_op.value;
        } else {
            return false;
        }

        if (!body) return false;

        // Count ALL recursive calls (both tail and non-tail)
        size_t total_recursive_calls = countAllRecursiveCalls(body, func_name);
        if (total_recursive_calls == 0) {
            return false;  // No recursive calls at all
        }

        // Find only the tail calls
        std::vector<const eshkol_operations_t*> tail_calls;
        findTailCalls(body, body, func_name, tail_calls);

        // TCO is only safe if ALL recursive calls are in tail position
        // If there are non-tail recursive calls, TCO would corrupt the block structure
        bool all_in_tail = (tail_calls.size() == total_recursive_calls);

        if (!all_in_tail) {
            eshkol_debug("TCO: %s has %zu recursive calls but only %zu in tail position - TCO disabled",
                        func_name.c_str(), total_recursive_calls, tail_calls.size());
        }

        return all_in_tail;
    }

const std::set<std::string>& EshkolLLVMCodeGen::iterScopeNurseryMutators() {
        static const std::set<std::string> s = {
            "vector-set!", "vector-fill!", "hash-table-set!",
            "set-car!", "set-cdr!",
        };
        return s;
    }

bool EshkolLLVMCodeGen::iterScopeIsParallelCallSite(const std::string& name, bool& all_args_are_callbacks) {
        static const std::set<std::string> single_callback = {
            "parallel-map", "parallel-fold", "parallel-filter",
            "parallel-for-each", "future",
        };
        all_args_are_callbacks = (name == "parallel-execute");
        return all_args_are_callbacks || single_callback.count(name) != 0;
    }

void EshkolLLVMCodeGen::iterScopeMarkFnUnsafe(const std::string& name,
                                const std::unordered_map<std::string, const eshkol_ast_t*>& all_fn_bodies,
                                std::set<std::string>& visiting_fns) {
        if (!visiting_fns.insert(name).second) return;
        auto it = all_fn_bodies.find(name);
        if (it == all_fn_bodies.end() || !it->second) return;
        iterScopeWalkParallelReach(it->second, /*mark=*/true, all_fn_bodies, visiting_fns);
    }

void EshkolLLVMCodeGen::iterScopeWalkParallelReach(const eshkol_ast_t* node, bool mark,
                                     const std::unordered_map<std::string, const eshkol_ast_t*>& all_fn_bodies,
                                     std::set<std::string>& visiting_fns) {
        if (!node) return;
        thread_local size_t walk_depth = 0;
        if (walk_depth >= eshkol_reader_max_pass_depth()) return;
        struct WalkDepthGuard {
            size_t& d;
            explicit WalkDepthGuard(size_t& depth) : d(depth) { ++d; }
            ~WalkDepthGuard() { --d; }
        } depth_guard(walk_depth);
        if (mark) {
            // Dedup + cycle guard: once a node is recorded its whole subtree
            // has already been walked in mark mode.
            if (!parallel_worker_ast_nodes.insert((const void*)node).second) return;
        }
        if (node->type != ESHKOL_OP) return;
        const eshkol_operations_t* op = &node->operation;

        if (op->op == ESHKOL_CALL_OP && op->call_op.func &&
            op->call_op.func->type == ESHKOL_VAR && op->call_op.func->variable.id) {
            const std::string callee = op->call_op.func->variable.id;
            bool all_thunks = false;
            if (iterScopeIsParallelCallSite(callee, all_thunks)) {
                uint64_t limit = all_thunks ? op->call_op.num_vars
                                             : std::min<uint64_t>(1, op->call_op.num_vars);
                for (uint64_t i = 0; i < limit; i++) {
                    const eshkol_ast_t* arg = &op->call_op.variables[i];
                    if (arg->type == ESHKOL_VAR && arg->variable.id) {
                        iterScopeMarkFnUnsafe(arg->variable.id, all_fn_bodies, visiting_fns);
                    } else {
                        iterScopeWalkParallelReach(arg, /*mark=*/true, all_fn_bodies, visiting_fns);
                    }
                }
            }
        }

        {
            enum class AstRoute {
                Define, Call, If, Sequence, When, Let,
                Lambda, WithRegion, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::When,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_COND_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                    ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP,
                    ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                    ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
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
            case AstRoute::Define:
                if (op->define_op.value)
                    iterScopeWalkParallelReach(op->define_op.value, mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::Call:
                if (op->call_op.func)
                    iterScopeWalkParallelReach(op->call_op.func, mark, all_fn_bodies, visiting_fns);
                for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                    iterScopeWalkParallelReach(&op->call_op.variables[i], mark, all_fn_bodies, visiting_fns);
                // A user-defined callee is reached by every one of its
                // callers' dynamic extents; if THIS call happens under
                // mark=true (i.e. we are already inside worker-reachable
                // code), the callee is worker-reachable too.
                if (mark && op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
                    op->call_op.func->variable.id) {
                    iterScopeMarkFnUnsafe(op->call_op.func->variable.id, all_fn_bodies, visiting_fns);
                }
                break;
            case AstRoute::If:
                for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                    iterScopeWalkParallelReach(&op->call_op.variables[i], mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++)
                    iterScopeWalkParallelReach(&op->sequence_op.expressions[i], mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::When:
                if (op->call_op.func)
                    iterScopeWalkParallelReach(op->call_op.func, mark, all_fn_bodies, visiting_fns);
                for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                    iterScopeWalkParallelReach(&op->call_op.variables[i], mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::Let:
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* b = &op->let_op.bindings[i];
                    if (b->type == ESHKOL_CONS && b->cons_cell.cdr)
                        iterScopeWalkParallelReach(b->cons_cell.cdr, mark, all_fn_bodies, visiting_fns);
                }
                iterScopeWalkParallelReach(op->let_op.body, mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::Lambda:
                iterScopeWalkParallelReach(op->lambda_op.body, mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::WithRegion:
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++)
                    iterScopeWalkParallelReach(&op->with_region_op.body[i], mark, all_fn_bodies, visiting_fns);
                break;
            case AstRoute::OtherOperations:
                break;  // leaves / forms with no further calls to trace
        }
        }
    }

void EshkolLLVMCodeGen::computeParallelWorkerReachability(const eshkol_ast_t* asts, size_t num_asts) {
        std::unordered_map<std::string, const eshkol_ast_t*> all_fn_bodies;
        for (size_t i = 0; i < num_asts; i++) {
            const eshkol_ast_t* node = &asts[i];
            if (node->type == ESHKOL_OP && node->operation.op == ESHKOL_DEFINE_OP &&
                node->operation.define_op.name && node->operation.define_op.value) {
                all_fn_bodies[node->operation.define_op.name] = node->operation.define_op.value;
            }
        }
        std::set<std::string> visiting_fns;
        for (size_t i = 0; i < num_asts; i++) {
            iterScopeWalkParallelReach(&asts[i], /*mark=*/false, all_fn_bodies, visiting_fns);
        }
        eshkol_debug("ESH-0214c: parallel-worker reachability pre-pass marked %zu AST nodes unsafe for iter-scope",
                     parallel_worker_ast_nodes.size());
    }

const std::set<std::string>& EshkolLLVMCodeGen::iterScopeSafeBuiltins() {
        static const std::set<std::string> s = {
            // arithmetic / numeric
            "+", "-", "*", "/", "=", "<", ">", "<=", ">=",
            "abs", "min", "max", "modulo", "remainder", "quotient",
            "expt", "sqrt", "exp", "log", "sin", "cos", "tan",
            "asin", "acos", "atan", "sinh", "cosh", "tanh",
            "floor", "ceiling", "round", "truncate", "square",
            "gcd", "lcm", "exact->inexact", "inexact->exact", "exact", "inexact",
            "number->string", "string->number",
            // SW-164: the exact-tower accessors and constructor. These are pure
            // functions of their arguments that allocate a RESULT and retain no
            // pointer anywhere — the same standing as `+` or `expt` two lines
            // up; they were omitted rather than excluded. The omission cost far
            // more than itself, because an unrecognized callee rejects the
            // WHOLE loop: one `(numerator r)` in a body cost that loop every
            // iteration's reclamation, not just its own result. It is also how
            // a rational LITERAL disabled reclamation, the reader having
            // desugared `1/2` into a `(make-rational 1 2)` call
            // (.scratch/math-stream-repros/r_*.esk, r2_*.esk).
            "numerator", "denominator", "make-rational", "/rational",
            "rationalize", "exact-integer?", "exact-rational?",
            "nan?", "infinite?", "finite?",
            // predicates
            "null?", "pair?", "list?", "number?", "integer?", "real?",
            "rational?", "complex?", "exact?", "inexact?", "zero?",
            "positive?", "negative?", "odd?", "even?", "boolean?",
            "string?", "symbol?", "char?", "vector?", "procedure?",
            "eof-object?", "eq?", "eqv?", "equal?", "not",
            "string=?", "string<?", "string>?", "string<=?", "string>=?",
            "string-null?", "char=?", "char<?", "char>?",
            "char-alphabetic?", "char-numeric?", "char-whitespace?",
            "boolean=?", "symbol=?",
            // lists (non-mutating)
            "cons", "car", "cdr", "caar", "cadr", "cdar", "cddr",
            "caddr", "cadddr", "list", "length", "append", "reverse",
            "list-ref", "list-tail", "list-copy",
            "assoc", "assq", "assv", "member", "memq", "memv",
            // strings (non-mutating)
            "string-append", "substring", "string-length", "string-byte-length",
            "string-ref", "string-copy", "string->list", "list->string",
            "string-upcase", "string-downcase", "symbol->string", "string",
            // chars
            "char->integer", "integer->char", "char-upcase", "char-downcase",
            // vectors (non-mutating)
            "vector", "make-vector", "vector-ref", "vector-length",
            "vector->list", "list->vector", "vector-copy",
            // I/O: read side + data output (no pointer retention)
            "display", "newline", "write", "write-string", "write-char",
            "write-line", "read-line", "read-string", "read-char",
            "peek-char", "char-ready?",
            "open-input-file", "open-output-file", "open-output-file-append",
            "close-port", "close-input-port", "close-output-port",
            "eof-object", "flush-output-port", "file-exists?",
            "current-input-port", "current-output-port", "current-error-port",
        };
        return s;
    }

const std::map<std::string, int>& EshkolLLVMCodeGen::iterScopeHigherOrderBuiltins() {
        static const std::map<std::string, int> m = {
            {"map", 0}, {"for-each", 0}, {"filter", 0},
            {"fold-left", 0}, {"fold-right", 0}, {"reduce", 0},
            {"vector-map", 0}, {"vector-for-each", 0},
        };
        return m;
    }

const std::set<std::string>& EshkolLLVMCodeGen::iterScopeBlacklist() {
        static const std::set<std::string> s = {
            "read",                 // reader interns symbols into global state
            "string->symbol", "gensym",  // symbol interning
            "eval", "apply", "load", "require", "compile",
            "error", "raise", "raise-continuable", "exit", "abort",
            "call/cc", "call-with-current-continuation", "dynamic-wind",
            "delay", "force", "make-promise",   // promise memoization mutates
            "make-parameter", "parameterize",
            "spawn", "thread-start", "make-thread", "future",
            "parallel-map", "parallel-filter", "parallel-reduce",
            "parallel-execute", "parallel-for-each",
        };
        return s;
    }

bool EshkolLLVMCodeGen::iterScopeNumericTensorElement(const eshkol_ast_t* expr) {
        if (!expr) return false;
        switch (expr->type) {
            case ESHKOL_INT8: case ESHKOL_INT16: case ESHKOL_INT32: case ESHKOL_INT64:
            case ESHKOL_UINT8: case ESHKOL_UINT16: case ESHKOL_UINT32: case ESHKOL_UINT64:
            case ESHKOL_DOUBLE:
                return true;
            default:
                return false;
        }
    }

bool EshkolLLVMCodeGen::iterScopeSafeTensorLiteral(const eshkol_ast_t* elements,
                                   const uint64_t* dimensions,
                                   uint64_t num_dimensions,
                                   uint64_t total_elements,
                                   std::set<std::string>& local_fns,
                                   std::set<std::string>& analyzing,
                                   int depth) {
        // The allocation is reclaimed with the iteration arena. Admit only
        // well-formed, numeric literal tensors here: ESHKOL_TENSOR_OP also
        // represents evaluated tensor expressions with arbitrary effects.
        if (num_dimensions == 0 || !dimensions ||
            (total_elements != 0 && !elements)) {
            return false;
        }
        uint64_t element_count = 1;
        for (uint64_t i = 0; i < num_dimensions; i++) {
            const uint64_t dimension = dimensions[i];
            if (dimension != 0 && element_count > (~uint64_t{0}) / dimension) {
                return false;
            }
            element_count *= dimension;
        }
        if (element_count != total_elements) return false;
        for (uint64_t i = 0; i < total_elements; i++) {
            const eshkol_ast_t* element = &elements[i];
            if (!iterScopeNumericTensorElement(element) ||
                !iterScopeSafeExpr(element, local_fns, analyzing, depth + 1)) {
                return false;
            }
        }
        return true;
    }

bool EshkolLLVMCodeGen::iterScopeSafeTensorDotOperand(const eshkol_ast_t* expr,
                                       uint64_t* vector_length,
                                       std::set<std::string>& local_fns,
                                       std::set<std::string>& analyzing,
                                       int depth) {
        if (!expr || !vector_length) return false;
        const eshkol_ast_t* elements = nullptr;
        const uint64_t* dimensions = nullptr;
        uint64_t num_dimensions = 0;
        uint64_t total_elements = 0;
        if (expr->type == ESHKOL_OP && expr->operation.op == ESHKOL_TENSOR_OP) {
            elements = expr->operation.tensor_op.elements;
            dimensions = expr->operation.tensor_op.dimensions;
            num_dimensions = expr->operation.tensor_op.num_dimensions;
            total_elements = expr->operation.tensor_op.total_elements;
        } else if (expr->type == ESHKOL_TENSOR) {
            elements = expr->tensor_val.elements;
            dimensions = expr->tensor_val.dimensions;
            num_dimensions = expr->tensor_val.num_dimensions;
            total_elements = expr->tensor_val.total_elements;
        } else {
            return false;
        }
        if (num_dimensions != 1 || !dimensions || dimensions[0] == 0 ||
            dimensions[0] != total_elements || !elements) {
            return false;
        }
        for (uint64_t i = 0; i < total_elements; i++) {
            const eshkol_ast_t* element = &elements[i];
            if (!element || element->type != ESHKOL_DOUBLE ||
                !iterScopeSafeExpr(element, local_fns, analyzing, depth + 1)) {
                return false;
            }
        }
        *vector_length = total_elements;
        return true;
    }

bool EshkolLLVMCodeGen::iterScopeSafeExpr(const eshkol_ast_t* expr,
                           std::set<std::string>& local_fns,
                           std::set<std::string>& analyzing,
                           int depth) {
        if (!expr) return true;
        if (depth > 200) return false;  // pathological nesting: give up safely

        switch (expr->type) {
            case ESHKOL_VAR:
            case ESHKOL_NULL:
            case ESHKOL_INT8: case ESHKOL_INT16: case ESHKOL_INT32: case ESHKOL_INT64:
            case ESHKOL_UINT8: case ESHKOL_UINT16: case ESHKOL_UINT32: case ESHKOL_UINT64:
            case ESHKOL_DOUBLE: case ESHKOL_STRING: case ESHKOL_CHAR:
            case ESHKOL_BOOL: case ESHKOL_BIGNUM_LITERAL: case ESHKOL_SYMBOL:
            case ESHKOL_CONS:  // quoted data: allocation without escape channels
                return true;
            case ESHKOL_TENSOR:
                return iterScopeSafeTensorLiteral(
                    expr->tensor_val.elements, expr->tensor_val.dimensions,
                    expr->tensor_val.num_dimensions, expr->tensor_val.total_elements,
                    local_fns, analyzing, depth);
            case ESHKOL_OP:
                break;
            default:
                return false;  // unknown node kind: conservative
        }

        const eshkol_operations_t* op = &expr->operation;
        {
            enum class AstRoute {
                Call, If, Sequence, When, Cond, Let, Lambda,
                Quote, WithRegion, Guard, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::When,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quote, ESHKOL_QUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                    ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                    ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                    ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                    ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                    ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                    ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                    ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_RAISE_OP,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                    ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                    ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                    ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                    ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                    ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                    ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                    ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                    ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                    ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                    ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                    ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                    ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                    ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                    ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                // ((lambda ...) args): body + args
                if (op->call_op.func && op->call_op.func->type == ESHKOL_OP &&
                    op->call_op.func->operation.op == ESHKOL_LAMBDA_OP) {
                    bool lambda_body_safe = false;
                    {
                        IterScopeExitAdmissionGuard disallow_exit(
                            iter_scope_direct_exit_allowed_, false);
                        IterScopeExitAdmissionGuard disallow_dot(
                            iter_scope_tensor_dot_allowed_, false);
                        lambda_body_safe = iterScopeSafeExpr(
                            op->call_op.func->operation.lambda_op.body,
                            local_fns, analyzing, depth + 1);
                    }
                    if (!lambda_body_safe) return false;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                    return true;
                }
                if (!op->call_op.func || op->call_op.func->type != ESHKOL_VAR ||
                    !op->call_op.func->variable.id) {
                    return false;  // computed callee: cannot analyze
                }
                const std::string name = op->call_op.func->variable.id;

                // `exit` is admitted only in the owning loop body. Its
                // codegen finishes the active arena scope only after the
                // status expression has evaluated and validated; the
                // callback is unavailable in helpers, lambdas, guards, and
                // nested named loops, so those contexts remain unsafe.
                if (name == "exit") {
                    const std::string exit_func_key = name + "_func";
                    if (!iter_scope_direct_exit_allowed_ || local_fns.size() != 1 ||
                        local_fns.count(name) != 0 ||
                        function_body_ast.count(name) != 0 ||
                        symbol_table.count(name) != 0 || symbol_table.count(exit_func_key) != 0 ||
                        global_symbol_table.count(name) != 0 ||
                        global_symbol_table.count(exit_func_key) != 0 ||
                        op->call_op.num_vars != 1 ||
                        !iterScopeSafeExpr(&op->call_op.variables[0], local_fns,
                                           analyzing, depth + 1)) {
                        return false;
                    }
                    iter_scope_has_terminal_exit_ = true;
                    return true;
                }

                // tensor-dot's ordinary 1-D literal path returns a scalar.
                // Its AD path records tape nodes in the tape's owner arena, so
                // keep this loop on the nursery path, which isolates only the
                // iteration-local literal buffers. Computed, integer, unequal,
                // empty, or higher-rank operands stay conservative.
                if (name == "tensor-dot") {
                    const std::string dot_func_key = name + "_func";
                    if (!iter_scope_tensor_dot_allowed_ || local_fns.size() != 1 ||
                        local_fns.count(name) != 0 || op->call_op.num_vars != 2) {
                        return false;
                    }
                    // A source body can be recorded for an inactive module
                    // definition. Only the active symbol tables decide whether
                    // codegen will shadow the native builtin at this call site.
                    if (symbol_table.count(name) != 0 ||
                        symbol_table.count(dot_func_key) != 0 ||
                        global_symbol_table.count(name) != 0 ||
                        global_symbol_table.count(dot_func_key) != 0) {
                        return false;
                    }
                    uint64_t left_length = 0, right_length = 0;
                    if (!iterScopeSafeTensorDotOperand(
                            &op->call_op.variables[0], &left_length,
                            local_fns, analyzing, depth + 1) ||
                        !iterScopeSafeTensorDotOperand(
                            &op->call_op.variables[1], &right_length,
                            local_fns, analyzing, depth + 1) ||
                        left_length != right_length) {
                        return false;
                    }
                    iter_scope_needs_nursery_ = true;
                    return true;
                }

                // ESH-0214e: a barriered structural mutator (vector-set! /
                // vector-fill! / hash-table-set! / set-car! / set-cdr!) is
                // ADMITTED, and flips this loop to nursery-region lowering. Its
                // codegen unconditionally promotes any nursery value it stores
                // into the mutated structure out of the nursery (write barrier on
                // the structure pointer), so the store no longer defeats
                // reclamation. Its arguments are ordinary expressions and must
                // themselves be escape-safe. Checked BEFORE the trailing-'!'
                // hard-disable below so these five names are not swept up by it.
                if (iterScopeNurseryMutators().count(name)) {
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                    iter_scope_needs_nursery_ = true;
                    return true;
                }

                // Mutators by convention: any name ending in '!' writes into
                // pre-existing structure -- the one channel the dynamic check
                // cannot see. Hard-disable.
                if (!name.empty() && name.back() == '!') return false;
                if (iterScopeBlacklist().count(name)) return false;

                // The parser stores `if` as CALL_OP "if" (see the ESH-0214
                // note in tail_call_codegen.cpp): pure control flow, walk all.
                // Self-calls to the loop (or a locally nested named let) are
                // back edges / plain calls into analyzed code: walk args.
                const bool is_control = (name == "if");
                if (is_control || local_fns.count(name)) {
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                    return true;
                }

                // Higher-order safe builtins: the function-position argument
                // must be analyzable; the rest are ordinary expressions.
                auto ho_it = iterScopeHigherOrderBuiltins().find(name);
                if (ho_it != iterScopeHigherOrderBuiltins().end()) {
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        const eshkol_ast_t* arg = &op->call_op.variables[i];
                        if ((int)i == ho_it->second) {
                            if (arg->type == ESHKOL_OP &&
                                arg->operation.op == ESHKOL_LAMBDA_OP) {
                                bool callback_body_safe = false;
                                {
                                    IterScopeExitAdmissionGuard disallow_exit(
                                        iter_scope_direct_exit_allowed_, false);
                                    IterScopeExitAdmissionGuard disallow_dot(
                                        iter_scope_tensor_dot_allowed_, false);
                                    callback_body_safe = iterScopeSafeExpr(
                                        arg->operation.lambda_op.body,
                                        local_fns, analyzing, depth + 1);
                                }
                                if (!callback_body_safe) return false;
                            } else if (arg->type == ESHKOL_VAR && arg->variable.id &&
                                       (local_fns.count(arg->variable.id) ||
                                        iterScopeSafeUserFn(arg->variable.id, analyzing, depth + 1))) {
                                // analyzable local loop or user define
                            } else {
                                return false;  // unknown function value
                            }
                        } else if (!iterScopeSafeExpr(arg, local_fns, analyzing, depth + 1)) {
                            return false;
                        }
                    }
                    return true;
                }

                if (iterScopeSafeBuiltins().count(name)) {
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                    return true;
                }

                // Known user-defined function: analyze its body (memoized,
                // cycle-safe). Its arguments are ordinary expressions here.
                if (iterScopeSafeUserFn(name, analyzing, depth + 1)) {
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                    return true;
                }

                return false;  // unknown callee
            }

            case AstRoute::If:
                // Legacy layout (call_op fields) -- kept for parity with
                // findTailCalls even though the parser emits CALL_OP "if".
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                           local_fns, analyzing, depth + 1)) return false;
                }
                return true;

            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (!iterScopeSafeExpr(&op->sequence_op.expressions[i],
                                           local_fns, analyzing, depth + 1)) return false;
                }
                return true;

            case AstRoute::Cond: {
                // SW-164: a cond CLAUSE is not a call, even though the parser
                // stores it in a CALL_OP node. Its `func` slot holds the
                // clause's TEST (or the bare symbol `else`), and its variables
                // are the clause body.
                //
                // Walking the clauses as ordinary expressions therefore handed
                // each one to the CALL_OP arm above, which asked "is this a
                // callee I can analyze?", found a computed callee rather than a
                // name in `(unit k)`, and rejected the loop — and an `else`
                // clause failed the same way, as an unknown function called
                // "else". Since an unrecognized callee rejects the WHOLE loop,
                // any cond whose test was a call, which is very nearly every
                // cond, silently forfeited its per-iteration reclamation. That
                // was invisible until the body allocated
                // (.scratch/math-stream-repros/ho6_cond_test_alloc.esk against
                // ho7_if_test_alloc.esk, the same loop written with nested
                // `if`, which was always flat).
                //
                // So take the clause apart here rather than delegating.
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    const eshkol_ast_t* clause = &op->call_op.variables[i];
                    if (!clause) continue;
                    if (clause->type == ESHKOL_OP &&
                        clause->operation.op == ESHKOL_CALL_OP) {
                        const eshkol_ast_t* test = clause->operation.call_op.func;
                        // `else` is a keyword in this position, not a callee.
                        const bool is_else =
                            test && test->type == ESHKOL_VAR && test->variable.id &&
                            std::strcmp(test->variable.id, "else") == 0;
                        if (test && !is_else &&
                            !iterScopeSafeExpr(test, local_fns, analyzing, depth + 1)) {
                            return false;
                        }
                        for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                            if (!iterScopeSafeExpr(
                                    &clause->operation.call_op.variables[j],
                                    local_fns, analyzing, depth + 1)) return false;
                        }
                        continue;
                    }
                    if (!iterScopeSafeExpr(clause, local_fns, analyzing, depth + 1)) {
                        return false;
                    }
                }
                return true;
            }

            case AstRoute::When:
                // when/unless use the call_op layout directly: variables[0] is
                // the test and variables[1..] the body, so every part IS an
                // ordinary expression here — unlike a cond clause above.
                if (op->call_op.func &&
                    !iterScopeSafeExpr(op->call_op.func, local_fns, analyzing, depth + 1)) {
                    return false;
                }
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!iterScopeSafeExpr(&op->call_op.variables[i],
                                           local_fns, analyzing, depth + 1)) return false;
                }
                return true;

            case AstRoute::Let: {
                // A NAMED let introduces a locally callable loop: register its
                // name so self-calls inside its body are analyzable.
                bool added = false;
                std::string inner_name;
                if (op->op == ESHKOL_LET_OP && op->let_op.name) {
                    inner_name = op->let_op.name;
                    added = local_fns.insert(inner_name).second;
                }
                bool ok = true;
                bool shadows_exit = op->op == ESHKOL_LET_OP &&
                    op->let_op.name && std::strcmp(op->let_op.name, "exit") == 0;
                bool shadows_tensor_dot = op->op == ESHKOL_LET_OP &&
                    op->let_op.name && std::strcmp(op->let_op.name, "tensor-dot") == 0;
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    const eshkol_ast_t* pattern =
                        binding->type == ESHKOL_CONS ? binding->cons_cell.car : nullptr;
                    if (pattern && pattern->type == ESHKOL_VAR && pattern->variable.id &&
                        std::strcmp(pattern->variable.id, "exit") == 0) {
                        shadows_exit = true;
                    }
                    if (pattern && pattern->type == ESHKOL_VAR && pattern->variable.id &&
                        std::strcmp(pattern->variable.id, "tensor-dot") == 0) {
                        shadows_tensor_dot = true;
                    }
                }
                if (shadows_exit || shadows_tensor_dot) {
                    IterScopeExitAdmissionGuard disallow_exit(
                        iter_scope_direct_exit_allowed_,
                        iter_scope_direct_exit_allowed_ && !shadows_exit);
                    IterScopeExitAdmissionGuard disallow_dot(
                        iter_scope_tensor_dot_allowed_,
                        iter_scope_tensor_dot_allowed_ && !shadows_tensor_dot);
                    for (uint64_t i = 0; ok && i < op->let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &op->let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            ok = iterScopeSafeExpr(binding->cons_cell.cdr,
                                                   local_fns, analyzing, depth + 1);
                        }
                    }
                    if (ok) {
                        ok = iterScopeSafeExpr(op->let_op.body, local_fns, analyzing, depth + 1);
                    }
                } else {
                    for (uint64_t i = 0; ok && i < op->let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &op->let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            ok = iterScopeSafeExpr(binding->cons_cell.cdr,
                                                   local_fns, analyzing, depth + 1);
                        }
                    }
                    if (ok && op->op == ESHKOL_LET_OP && op->let_op.name) {
                        IterScopeExitAdmissionGuard disallow_exit(
                            iter_scope_direct_exit_allowed_, false);
                        IterScopeExitAdmissionGuard disallow_dot(
                            iter_scope_tensor_dot_allowed_, false);
                        ok = iterScopeSafeExpr(op->let_op.body, local_fns, analyzing, depth + 1);
                    } else if (ok) {
                        ok = iterScopeSafeExpr(op->let_op.body, local_fns, analyzing, depth + 1);
                    }
                }
                if (added) local_fns.erase(inner_name);
                return ok;
            }

            case AstRoute::Lambda:
                // The closure allocation itself can only travel through the
                // dynamically checked channels (args/result) or a mutation
                // (excluded); its body executes under this same analysis.
                {
                    IterScopeExitAdmissionGuard disallow_exit(
                        iter_scope_direct_exit_allowed_, false);
                    IterScopeExitAdmissionGuard disallow_dot(
                        iter_scope_tensor_dot_allowed_, false);
                    return iterScopeSafeExpr(op->lambda_op.body, local_fns, analyzing, depth + 1);
                }

            case AstRoute::Quote:
                return true;

            case AstRoute::WithRegion:
                // Orthogonal: with-region redirects body allocations into its
                // own arena and frees them itself; walk the body for escape
                // channels all the same.
                {
                IterScopeExitAdmissionGuard disallow_exit(
                    iter_scope_direct_exit_allowed_, false);
                IterScopeExitAdmissionGuard disallow_dot(
                    iter_scope_tensor_dot_allowed_, false);
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                    if (!iterScopeSafeExpr(&op->with_region_op.body[i],
                                           local_fns, analyzing, depth + 1)) return false;
                }
                return true;
                }

            case AstRoute::Guard: {
                IterScopeExitAdmissionGuard disallow_exit(
                    iter_scope_direct_exit_allowed_, false);
                // ESH-0214b (Bug 1): a guard is iter-scope-safe iff it can
                // never let an exception propagate PAST the loop body. That
                // holds exactly when the guard has a CATCH-ALL clause (test is
                // boolean #t or the symbol `else`): then every raise inside the
                // iteration is caught, the handler yields a value, and control
                // rejoins the normal flow -> the back edge's / exit's
                // iter_scope_end is always reached and the shared scope stack
                // stays balanced (LIFO). WITHOUT a catch-all an unmatched raise
                // re-raises (longjmp) straight past the back edge, leaving an
                // un-ended scope that corrupts the stack -- so those stay
                // unsafe. On top of that, every body expression AND every
                // clause (test + result exprs) must itself be escape-free.
                //
                // Clause layout mirrors codegenGuard: each clause is a CALL_OP
                // whose `func` is the test (the symbol `else`, or a #t literal
                // for a catch-all) and whose `variables[]` are the result
                // exprs.
                bool has_catch_all = false;
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                    const eshkol_ast_t* clause = &op->guard_op.clauses[i];
                    if (!clause || clause->type != ESHKOL_OP ||
                        clause->operation.op != ESHKOL_CALL_OP) {
                        return false;  // malformed clause: cannot analyze
                    }
                    const eshkol_ast_t* test = clause->operation.call_op.func;
                    // Detect catch-all: `else` symbol or a #t boolean literal.
                    if (test) {
                        if (test->type == ESHKOL_VAR && test->variable.id &&
                            strcmp(test->variable.id, "else") == 0) {
                            has_catch_all = true;
                        } else if (test->type == ESHKOL_BOOL && test->int64_val != 0) {
                            has_catch_all = true;
                        }
                    }
                    // The test itself is evaluated every iteration a raise is
                    // caught -- it must be escape-free too (`else`/#t are
                    // trivially safe by the VAR/BOOL leaf cases).
                    if (!iterScopeSafeExpr(test, local_fns, analyzing, depth + 1)) {
                        return false;
                    }
                    for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                        if (!iterScopeSafeExpr(&clause->operation.call_op.variables[j],
                                               local_fns, analyzing, depth + 1)) return false;
                    }
                }
                if (!has_catch_all) return false;
                for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                    if (!iterScopeSafeExpr(&op->guard_op.body[i],
                                           local_fns, analyzing, depth + 1)) return false;
                }
                return true;
            }

            case AstRoute::OtherOperations:
                if (op->op == ESHKOL_TENSOR_OP) {
                    return iterScopeSafeTensorLiteral(
                        op->tensor_op.elements, op->tensor_op.dimensions,
                        op->tensor_op.num_dimensions, op->tensor_op.total_elements,
                        local_fns, analyzing, depth);
                }
                // set!/define/raise/call-cc/dynamic-wind/case/match/
                // do/parallel/AD/consciousness/... : conservative no. The
                // loop keeps its exact pre-feature behavior. (guard is handled
                // above, but only when it has a catch-all clause.)
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::iterScopeSafeUserFn(const std::string& name,
                             std::set<std::string>& analyzing,
                             int depth) {
        auto memo_it = iter_scope_fn_memo.find(name);
        if (memo_it != iter_scope_fn_memo.end()) {
            // ESH-0214e: a memo HIT must still propagate the callee's nursery
            // requirement into the loop being analyzed now — a barriered
            // mutation reached only through this cached-safe define must still
            // flip the whole loop to nursery lowering, or the arena-scope path
            // would rewind a slot the mutation stored into persistent state.
            if (memo_it->second) {
                auto nit = iter_scope_fn_nursery_memo.find(name);
                if (nit != iter_scope_fn_nursery_memo.end() && nit->second)
                    iter_scope_needs_nursery_ = true;
            }
            return memo_it->second;
        }
        if (analyzing.count(name)) return true;  // inductive: cycle back-edge

        auto ast_it = function_body_ast.find(name);
        if (ast_it == function_body_ast.end() || !ast_it->second) return false;

        analyzing.insert(name);
        std::set<std::string> callee_local_fns;
        // ESH-0214e: isolate THIS function's own nursery requirement so it can be
        // memoized per-function, then fold it back into the caller's running
        // accumulation (only when the function is actually escape-safe).
        bool saved_nursery = iter_scope_needs_nursery_;
        iter_scope_needs_nursery_ = false;
        bool ok = false;
        {
            IterScopeExitAdmissionGuard disallow_exit(
                iter_scope_direct_exit_allowed_, false);
            IterScopeExitAdmissionGuard disallow_dot(
                iter_scope_tensor_dot_allowed_, false);
            ok = iterScopeSafeExpr(ast_it->second, callee_local_fns, analyzing, depth + 1);
        }
        bool fn_nursery = iter_scope_needs_nursery_;
        iter_scope_needs_nursery_ = saved_nursery || (ok && fn_nursery);
        analyzing.erase(name);
        iter_scope_fn_memo[name] = ok;
        iter_scope_fn_nursery_memo[name] = ok && fn_nursery;
        return ok;
    }

bool EshkolLLVMCodeGen::doFormIterScopeSafe(
        const std::vector<const eshkol_ast_t*>& parts, bool* needs_nursery) {
        *needs_nursery = false;
        for (const auto* part : parts) {
            if (!part) continue;  // omitted step
            // Only inspect single expressions. Do not assume a direct exit
            // can unwind an arena here: another part may require a nursery.
            // Likewise a loop variable may shadow the tensor-dot primitive.
            bool nursery = false;
            if (part->type == ESHKOL_CONS ||
                !loopBodyIterScopeSafe(part, std::string(), &nursery, true, true))
                return false;
            *needs_nursery |= nursery;
        }
        return true;
    }

bool EshkolLLVMCodeGen::loopBodyIterScopeSafe(const eshkol_ast_t* body, const std::string& loop_name,
                               bool* out_needs_nursery,
                               bool loop_shadows_exit,
                               bool loop_shadows_tensor_dot) {
        if (out_needs_nursery) *out_needs_nursery = false;
        static const bool disabled = (getenv("ESHKOL_NO_ITER_SCOPE") != nullptr);
        if (disabled || !body) return false;
        // Iteration scopes are arena regions, a hosted runtime facility; a
        // freestanding loop allocates nothing on an arena to reclaim.
        if (freestanding_codegen_) return false;
        // ESH-0214c: reject outright if this loop's body is reachable (via
        // ordinary calls) from a parallel-map/-fold/-filter/-for-each/
        // -execute or future callback argument -- see the pre-pass docblock
        // above computeParallelWorkerReachability(). The scope stack this
        // feature pushes/pops lives in __global_arena, which every worker
        // thread shares without synchronization; concurrent scope ops from
        // multiple threads race and corrupt it (parallel_flags_byte_regression.esk).
        // The ESH-0214e nursery region stack is likewise thread-local, so the
        // same rejection covers the nursery path (a mutating loop reachable from
        // a worker keeps its pre-feature behavior: no reclamation).
        if (parallel_worker_ast_nodes.count((const void*)body)) {
            eshkol_debug("ESH-0214c: loop '%s' iter-scope disabled "
                         "(reachable from a parallel/future callback)", loop_name.c_str());
            return false;
        }
        std::set<std::string> local_fns = {loop_name};
        std::set<std::string> analyzing;
        iter_scope_needs_nursery_ = false;  // ESH-0214e: reset per loop analysis
        const bool saved_direct_exit_allowed = iter_scope_direct_exit_allowed_;
        const bool saved_has_terminal_exit = iter_scope_has_terminal_exit_;
        const bool saved_tensor_dot_allowed = iter_scope_tensor_dot_allowed_;
        iter_scope_direct_exit_allowed_ = !loop_shadows_exit;
        iter_scope_has_terminal_exit_ = false;
        iter_scope_tensor_dot_allowed_ = !loop_shadows_tensor_dot;
        bool ok = iterScopeSafeExpr(body, local_fns, analyzing, 0);
        const bool has_terminal_exit = iter_scope_has_terminal_exit_;
        iter_scope_direct_exit_allowed_ = saved_direct_exit_allowed;
        iter_scope_has_terminal_exit_ = saved_has_terminal_exit;
        iter_scope_tensor_dot_allowed_ = saved_tensor_dot_allowed;
        bool nursery = ok && iter_scope_needs_nursery_;
        if (ok && has_terminal_exit && nursery) {
            // The exit callback closes arena scopes only; nursery-region
            // cleanup has a distinct stack and remains conservatively off.
            ok = false;
            nursery = false;
        }
        if (out_needs_nursery) *out_needs_nursery = nursery;
        eshkol_debug("ESH-0214b/e: loop '%s' iter-scope %s%s",
                     loop_name.c_str(), ok ? "ENABLED" : "disabled (analysis)",
                     nursery ? " [nursery: partial reclamation]" : "");
        return ok;
    }

void EshkolLLVMCodeGen::emitLoopScopeBegin() {
        FunctionCallee begin_fn = module->getOrInsertFunction(
            "eshkol_arena_loop_scope_begin",
            FunctionType::get(void_type, {PointerType::getUnqual(*context)}, false));
        Value* arena_ptr = getArenaPtr();
        if (arena_ptr) builder->CreateCall(begin_fn, {arena_ptr});
    }

std::vector<Value*> EshkolLLVMCodeGen::emitIterScopeEndImpl(const std::vector<Value*>& out_values,
                                             bool finish) {
        FunctionCallee iter_end_fn = module->getOrInsertFunction(
            finish ? "eshkol_arena_iter_scope_finish"
                   : "eshkol_arena_iter_scope_end",
            FunctionType::get(void_type,
                {PointerType::getUnqual(*context), PointerType::getUnqual(*context), int64_type},
                false));

        const size_t n = out_values.size();
        ArrayType* arr_type = ArrayType::get(tagged_value_type, n ? n : 1);

        // Entry-hoisted scratch (one alloca per call site, executed once per
        // function activation -- see the ESH-0214 alloca-in-loop lessons).
        Function* current_func = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        if (current_func && !current_func->empty()) {
            BasicBlock& entry_bb = current_func->getEntryBlock();
            builder->SetInsertPoint(&entry_bb, entry_bb.begin());
        }
        Value* arr = builder->CreateAlloca(arr_type, nullptr, "iter_scope_vals");
        builder->restoreIP(saved_ip);

        for (size_t i = 0; i < n; i++) {
            Value* slot = builder->CreateConstInBoundsGEP2_64(arr_type, arr, 0, i);
            builder->CreateStore(out_values[i], slot);
        }
        Value* arena_ptr = getArenaPtr();
        builder->CreateCall(iter_end_fn,
            {arena_ptr, arr, ConstantInt::get(int64_type, (uint64_t)n)});

        // Read the (possibly promoted) values back out.
        std::vector<Value*> promoted;
        promoted.reserve(n);
        for (size_t i = 0; i < n; i++) {
            Value* slot = builder->CreateConstInBoundsGEP2_64(arr_type, arr, 0, i);
            promoted.push_back(builder->CreateLoad(tagged_value_type, slot,
                                                   "iter_scope_promoted"));
        }
        return promoted;
    }

std::vector<Value*> EshkolLLVMCodeGen::emitIterScopeEnd(const std::vector<Value*>& out_values) {
        return emitIterScopeEndImpl(out_values, /*finish=*/false);
    }

Value* EshkolLLVMCodeGen::emitIterScopeFinish(Value* out_value) {
        std::vector<Value*> v = emitIterScopeEndImpl({out_value}, /*finish=*/true);
        return v.empty() ? out_value : v[0];
    }

void EshkolLLVMCodeGen::finishIterScopeBeforeExit() {
        if (!binding_ || !binding_->getTCOContext().iter_scope) return;
        emitIterScopeEndImpl(std::vector<Value*>{}, /*finish=*/true);
    }

EshkolLLVMCodeGen::IterNurseryFns EshkolLLVMCodeGen::getIterNurseryFns() {
        PointerType* p = PointerType::get(*context, 0);
        IterNurseryFns f;
        f.create = module->getOrInsertFunction("region_create",
            FunctionType::get(p, {p, int64_type}, false));
        f.push = module->getOrInsertFunction("region_push",
            FunctionType::get(void_type, {p}, false));
        f.pop = module->getOrInsertFunction("region_pop",
            FunctionType::get(void_type, {}, false));
        f.enter = module->getOrInsertFunction("eshkol_region_enter",
            FunctionType::get(p, {p}, false));
        f.leave = module->getOrInsertFunction("eshkol_region_leave",
            FunctionType::get(void_type, {p}, false));
        f.recycle = module->getOrInsertFunction("eshkol_iter_nursery_recycle",
            FunctionType::get(void_type, {p, p, int64_type}, false));
        f.escape_into = module->getOrInsertFunction("region_escape_tagged_value_into",
            FunctionType::get(void_type, {p, p}, false));
        return f;
    }

void EshkolLLVMCodeGen::emitIterNurseryOpen(eshkol::BindingCodegen::TailCallContext& tco_ctx) {
        IterNurseryFns f = getIterNurseryFns();
        Value* name = builder->CreateGlobalString("iter-nursery", "iter_nursery_name");
        // Generous first-block size: a tick body's transient burst usually fits
        // one block, so steady-state reset keeps a single block and never mallocs.
        Value* size_hint = ConstantInt::get(int64_type, (uint64_t)65536);
        Value* region = builder->CreateCall(f.create, {name, size_hint}, "iter_nursery");
        builder->CreateCall(f.push, {region});
        Value* saved = builder->CreateCall(f.enter, {region}, "iter_nursery_saved_arena");
        tco_ctx.nursery_region = region;
        tco_ctx.nursery_saved_arena = saved;
    }

std::vector<Value*> EshkolLLVMCodeGen::emitIterNurseryRecycle(const std::vector<Value*>& out_values,
                                               Value* region) {
        IterNurseryFns f = getIterNurseryFns();
        const size_t n = out_values.size();
        ArrayType* arr_type = ArrayType::get(tagged_value_type, n ? n : 1);
        Function* current_func = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        if (current_func && !current_func->empty()) {
            BasicBlock& entry_bb = current_func->getEntryBlock();
            builder->SetInsertPoint(&entry_bb, entry_bb.begin());
        }
        Value* arr = builder->CreateAlloca(arr_type, nullptr, "iter_nursery_vals");
        builder->restoreIP(saved_ip);
        for (size_t i = 0; i < n; i++) {
            Value* slot = builder->CreateConstInBoundsGEP2_64(arr_type, arr, 0, i);
            builder->CreateStore(out_values[i], slot);
        }
        builder->CreateCall(f.recycle,
            {region, arr, ConstantInt::get(int64_type, (uint64_t)n)});
        std::vector<Value*> promoted;
        promoted.reserve(n);
        for (size_t i = 0; i < n; i++) {
            Value* slot = builder->CreateConstInBoundsGEP2_64(arr_type, arr, 0, i);
            promoted.push_back(builder->CreateLoad(tagged_value_type, slot,
                                                   "iter_nursery_promoted"));
        }
        return promoted;
    }

Value* EshkolLLVMCodeGen::emitIterNurseryClose(Value* result, Value* saved_arena) {
        IterNurseryFns f = getIterNurseryFns();
        Value* escaped = result;
        if (result && result->getType() == tagged_value_type) {
            Function* current_func = builder->GetInsertBlock()->getParent();
            IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
            if (current_func && !current_func->empty()) {
                BasicBlock& entry_bb = current_func->getEntryBlock();
                builder->SetInsertPoint(&entry_bb, entry_bb.begin());
            }
            AllocaInst* in_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                        "iter_nursery_result_in");
            AllocaInst* out_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                         "iter_nursery_result_out");
            builder->restoreIP(saved_ip);
            builder->CreateStore(result, in_slot);
            builder->CreateCall(f.escape_into, {out_slot, in_slot});
            escaped = builder->CreateLoad(tagged_value_type, out_slot,
                                          "iter_nursery_escaped_result");
        }
        builder->CreateCall(f.pop, {});
        builder->CreateCall(f.leave, {saved_arena});
        return escaped;
    }

Value* EshkolLLVMCodeGen::codegenTailCallFromContext(const eshkol_operations_t* call_op,
                                       eshkol::BindingCodegen::TailCallContext& tco_ctx) {
        eshkol_debug("TCO: codegenTailCallFromContext called, enabled=%d, loop_header=%p",
                     tco_ctx.enabled, (void*)tco_ctx.loop_header);

        if (!tco_ctx.enabled || !tco_ctx.loop_header) {
            return nullptr;  // TCO not active, caller should use normal call
        }

        // LE-23: a back edge is a `br` to `loop_header`, which lives in the
        // loop's own function. If codegen has descended into a nested lambda
        // (a for-each/map callback, a stored closure) the branch target is not
        // in the function being emitted and the jump would be nonsense. The
        // lambda path normally clears `enabled` for exactly this reason; this
        // is the invariant stated where it can also be checked.
        {
            Function* active_function = builder->GetInsertBlock()
                ? builder->GetInsertBlock()->getParent()
                : current_function;
            if (tco_ctx.owner_function && active_function &&
                tco_ctx.owner_function != active_function) {
                return nullptr;  // not our frame; caller emits a normal call
            }
        }

        // Gather the argument AST nodes from the direct self-call operands and
        // emit the shared loop back-edge. Extracted into emitTCOBackEdge so the
        // apply-in-tail-position path (ESH-0227) can reuse the identical
        // arg-eval/store/branch sequence with argument nodes it recovered from
        // a statically-spelled `(apply f ... (list ...))`.
        std::vector<const eshkol_ast_t*> arg_nodes;
        arg_nodes.reserve(call_op->call_op.num_vars);
        for (uint64_t i = 0; i < call_op->call_op.num_vars; i++) {
            arg_nodes.push_back(&call_op->call_op.variables[i]);
        }
        return emitTCOBackEdge(arg_nodes, tco_ctx);
    }

Value* EshkolLLVMCodeGen::emitTCOBackEdge(const std::vector<const eshkol_ast_t*>& arg_nodes,
                           eshkol::BindingCodegen::TailCallContext& tco_ctx) {
        if (!tco_ctx.enabled || !tco_ctx.loop_header) {
            return nullptr;
        }

        // SW-58: inside a `guard` whose clauses read a binding this loop
        // rebinds every iteration. Neither lowering can serve it — the drain
        // destroys the enclosing handlers, and a snapshot of the loop
        // PARAMETERS cannot restore a binding that is not one. Decline the loop
        // transform; the caller emits a real call, which is what R7RS's own
        // non-tail `guard` body costs and is exactly what the reference
        // implementation does.
        if (tco_ctx.open_guard_forbid > 0) {
            eshkol_debug("SW-58: declining TCO for %s — guard clause reads a loop rebinding",
                         tco_ctx.func_name.c_str());
            return nullptr;
        }

        // Check arity matches
        if (arg_nodes.size() != tco_ctx.param_allocas.size()) {
            eshkol_warn_at(
                eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                current_source_line, current_source_column,
                eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                "TCO: arity mismatch in tail call to %s (expected %zu, got %zu)",
                tco_ctx.func_name.c_str(), tco_ctx.param_allocas.size(),
                arg_nodes.size());
            return nullptr;
        }

        eshkol_debug("TCO: Generating tail call jump for %s", tco_ctx.func_name.c_str());

        // TAIL POSITION GUARD (Noesis residual audit v3 BUG D):
        // The check at codegenCall is "is the function-name TCO-active",
        // not "is this call in tail position". For
        //   (loop x (loop y z))
        // the OUTER call is in tail position but the INNER call appears as
        // the OUTER call's argument — and arguments are NEVER in tail
        // position (R5RS §3.5). Without disabling TCO during arg
        // evaluation, the inner call here emits its TCO `br loop_header`
        // mid-stream; the outer call's subsequent stores then land after
        // a terminator, and LLVM verifier rejects with "Terminator found
        // in middle of basic block" — surfaces in fit.esk's recursive
        // accumulator pattern, in tree-walker recursions, etc.
        //
        // Save & clear the TCO context across arg evaluation so any nested
        // self-recursive calls fall back to the normal closure-call path.
        // After args are evaluated and packed to tagged_value, restore the
        // context to emit the outer call's TCO branch.
        bool saved_enabled = tco_ctx.enabled;
        BasicBlock* saved_header = tco_ctx.loop_header;
        tco_ctx.enabled = false;
        tco_ctx.loop_header = nullptr;

        // Evaluate all arguments first (to temporaries)
        std::vector<Value*> new_values;
        for (size_t i = 0; i < arg_nodes.size(); i++) {
            Value* arg = codegenAST(arg_nodes[i]);
            if (!arg) {
                eshkol_error("TCO: Failed to evaluate argument %zu", i);
                tco_ctx.enabled = saved_enabled;
                tco_ctx.loop_header = saved_header;
                return nullptr;
            }
            // Pack to tagged_value if needed
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            new_values.push_back(arg);
        }

        // Restore TCO context now that arg evaluation is done. The OUTER
        // call emitted below IS in tail position so it gets the TCO branch.
        tco_ctx.enabled = saved_enabled;
        tco_ctx.loop_header = saved_header;

        // ESH-0214b: this back edge ends the current iteration -- release its
        // arena scope BEFORE storing the new parameter values. The freshly
        // evaluated argument values are the only data flowing into the next
        // iteration; the runtime helper pops the scope (reclaiming everything
        // this iteration allocated) unless one of them points into it, in
        // which case it commits (keeps the memory, balanced stack). The
        // values themselves live in SSA registers / C-stack slots, never in
        // the span being rewound, so releasing first is safe.
        // SW-58: in the replay lowering the handler frames this back edge
        // leaves standing answer with the DEPARTING activation's values, so
        // those values are read out here — before the stores below overwrite
        // them — and are carried through the per-iteration reclamation below
        // alongside the outgoing arguments. They are live data of a live guard,
        // exactly as they would be in a real activation, so the iteration's
        // arena scope must commit rather than reclaim if either points into it.
        const bool back_edge_snapshots =
            tco_ctx.guard_replay && tco_ctx.open_guard_handlers > 0 &&
            tco_ctx.guard_replay_slots != nullptr;
        std::vector<Value*> snapshot_values;
        if (back_edge_snapshots) {
            snapshot_values.reserve(tco_ctx.param_allocas.size());
            for (size_t i = 0; i < tco_ctx.param_allocas.size(); ++i) {
                // Tail-call parameter cells may be entry allocas or durable
                // arena cells. Load through the binding helper so this replay path stays
                // storage-class agnostic and uses the same lookup semantics as
                // the assignment-conversion code.
                Value* live = binding_->loadVariable(tco_ctx.param_names[i]);
                if (!live) {
                    eshkol_error("SW-58: missing TCO parameter cell for %s",
                                 tco_ctx.param_names[i].c_str());
                    return nullptr;
                }
                snapshot_values.push_back(live);
            }
        }

        std::vector<Value*> reclaim_live = new_values;
        reclaim_live.insert(reclaim_live.end(), snapshot_values.begin(), snapshot_values.end());

        if (tco_ctx.iter_scope) {
            // SW-164: the runtime promotes the loop-carried values out of the
            // span it rewinds, so the values that survive the call are the ones
            // that must reach the next iteration.
            // SW-58: the departing activation's snapshot values are live data of
            // a live guard, so they travel through the same reclamation and are
            // read back promoted too -- exactly as the nursery lowering below does.
            std::vector<Value*> scope_promoted = emitIterScopeEnd(reclaim_live);
            new_values.assign(scope_promoted.begin(),
                              scope_promoted.begin() + (long)new_values.size());
            if (back_edge_snapshots) {
                snapshot_values.assign(
                    scope_promoted.begin() + (long)new_values.size(),
                    scope_promoted.end());
            }
        } else if (tco_ctx.iter_nursery && tco_ctx.nursery_region) {
            // ESH-0214e: promote the loop-carried out-values out of the nursery
            // (the write barrier already promoted every persistent-mutation
            // escapee at its store), THEN reset the nursery. The recycle returns
            // the PROMOTED values (surviving in the enclosing arena); store those
            // into the parameter allocas since the originals are now reclaimed.
            std::vector<Value*> promoted =
                emitIterNurseryRecycle(reclaim_live, tco_ctx.nursery_region);
            new_values.assign(promoted.begin(), promoted.begin() + (long)new_values.size());
            if (back_edge_snapshots) {
                snapshot_values.assign(promoted.begin() + (long)new_values.size(), promoted.end());
            }
        }

        // SW-58: hand the departing activation's values to the handler frames
        // this back edge is about to leave standing. One per open guard: each
        // is a distinct live handler in the reference semantics, and each
        // answers with the same activation's variables.
        if (back_edge_snapshots) {
            for (size_t i = 0; i < snapshot_values.size(); i++) {
                Value* slot = builder->CreateGEP(
                    tagged_value_type, tco_ctx.guard_replay_slots,
                    ConstantInt::get(int64_type, (uint64_t)i), "guard_replay_out");
                builder->CreateStore(snapshot_values[i], slot);
            }
            builder->CreateCall(
                getGuardReplayFn(GuardReplayFn::Snapshot),
                {tco_ctx.guard_replay_slots,
                 ConstantInt::get(int64_type, (uint64_t)snapshot_values.size()),
                 ConstantInt::get(int64_type, (uint64_t)tco_ctx.open_guard_handlers)});
        }

        // Store all new values to parameter allocas
        for (size_t i = 0; i < new_values.size(); i++) {
            builder->CreateStore(new_values[i], tco_ctx.param_allocas[i]);
        }

        // ESH-0222: this branch is about to skip past any `guard` cleanup
        // code that a normal (non-tail-call) return through this control
        // path would have run — specifically codegenGuard's post-body
        // eshkol_pop_exception_handler() call, which only fires when the
        // body's block is NOT already terminated. Drain every handler push
        // still open within this loop iteration so the runtime handler
        // chain (g_exception_handler_stack) stays balanced across
        // iterations instead of growing forever and retaining stale
        // jmp_buf pointers into stack memory we're about to reclaim below.
        //
        // SW-58 amends this: draining is correct only when the collapsed
        // activations' guards are provably unobservable — a catch-all clause
        // whose tests and bodies cannot raise, so the innermost handler always
        // answers and answers with values the loop's own parameter storage
        // holds. When they are observable the frames are KEPT (they carry the
        // snapshot written just above) and retired at loop exit instead.
        if (tco_ctx.open_guard_handlers > 0 && !back_edge_snapshots) {
            Function* pop_handler_fn = module->getFunction("eshkol_pop_exception_handler");
            if (!pop_handler_fn) {
                FunctionType* pop_type = FunctionType::get(builder->getVoidTy(), {}, false);
                pop_handler_fn = Function::Create(pop_type, Function::ExternalLinkage,
                                                   "eshkol_pop_exception_handler", module.get());
            }
            for (unsigned i = 0; i < tco_ctx.open_guard_handlers; i++) {
                builder->CreateCall(pop_handler_fn, {});
            }
            tco_ctx.open_guard_handlers = 0;
        }

        // ESH-0222: reclaim any dynamically-sized stack allocations made
        // during this iteration (e.g. guard's setjmp jmp_buf — allocaJmpBuf()
        // sizes it from a runtime call, so LLVM cannot statically hoist or
        // reuse it across iterations of this branch-based loop). Without
        // this, every iteration that passes through `guard` (or any other
        // dynamic alloca) permanently lowers the stack pointer a little more
        // until the native stack overflows — this is the direct mechanism
        // behind "stack overflow" crashes in long-running tick loops with a
        // per-iteration error boundary.
        if (tco_ctx.loop_stack_save) {
            Function* stackrestore_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::stackrestore,
                                                               {builder->getPtrTy()});
            builder->CreateCall(stackrestore_fn, {tco_ctx.loop_stack_save});
        }

        // SW-10: cooperative execution-timeout poll on the tail-call back-edge.
        //
        // This is the ONE place every self-tail-call back-edge is emitted, for
        // both `define`-TCO and named-let, and a TCO loop is precisely the
        // shape that runs forever without entering a new frame — so the
        // function-entry guard never sees it and `ESHKOL_TIMEOUT_MS` had
        // nothing to act on. The watchdog thread can only *request* an
        // interrupt; this is the code that notices.
        //
        // Cost is a load of the interrupt flag and a not-taken branch per
        // iteration: eshkol_limit_poll_interrupt() returns immediately when no
        // interrupt is pending, and no timer is even armed unless the user
        // asked for one. It reads and writes no program value, so it cannot
        // perturb arithmetic — gradients stay bit-identical.
        //
        // Only where a hosted watchdog can raise the interrupt in the first
        // place: see timeoutInterruptPollEnabled().
        if (timeoutInterruptPollEnabled()) {
            Function* poll_fn = module->getFunction("eshkol_limit_poll_interrupt");
            if (!poll_fn) {
                FunctionType* poll_type =
                    FunctionType::get(Type::getVoidTy(*context), {}, false);
                poll_fn = Function::Create(poll_type, Function::ExternalLinkage,
                                           "eshkol_limit_poll_interrupt",
                                           module.get());
            }
            builder->CreateCall(poll_fn, {});
        }

        // Create unreachable sentinel BEFORE the branch (can't add instructions
        // after terminator). Caller never observes this value — the block ends
        // with the unconditional jump back to the loop header.
        Value* unreachable_sentinel = packNullToTaggedValue();

        // Jump back to loop header. Enclosing expression emitters may still
        // emit cleanup or a merge after this call; give them an unreachable
        // block rather than allowing instructions after this terminator.
        builder->CreateBr(tco_ctx.loop_header);
        BasicBlock* post_tco_dead = BasicBlock::Create(
            *context, "post_tco_dead", builder->GetInsertBlock()->getParent());
        builder->SetInsertPoint(post_tco_dead);

        return unreachable_sentinel;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
