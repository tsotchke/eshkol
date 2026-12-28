// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

bool EshkolLLVMCodeGen::paramListShadows(const eshkol_ast_t* params, uint64_t num_params,
                          const char* rest_param, const std::string& var) {
        if (rest_param && var == rest_param) return true;
        if (!params) return false;
        for (uint64_t i = 0; i < num_params; i++) {
            if (params[i].type == ESHKOL_VAR && params[i].variable.id &&
                var == params[i].variable.id) {
                return true;
            }
        }
        return false;
    }

bool EshkolLLVMCodeGen::bindingListShadows(const eshkol_ast_t* bindings, uint64_t num_bindings,
                            const std::string& var) {
        if (!bindings) return false;
        for (uint64_t i = 0; i < num_bindings; i++) {
            const eshkol_ast_t* b = &bindings[i];
            const eshkol_ast_t* name_ast = nullptr;
            if (b->type == ESHKOL_CONS) {
                name_ast = b->cons_cell.car;
            } else if (b->type == ESHKOL_VAR) {
                name_ast = b;
            }
            if (name_ast && name_ast->type == ESHKOL_VAR && name_ast->variable.id &&
                var == name_ast->variable.id) {
                return true;
            }
        }
        return false;
    }

bool EshkolLLVMCodeGen::astScanVar(const eshkol_ast_t* ast, const std::string& var,
                    VarScanMode mode, unsigned scope_depth) {
        if (!ast) return false;
        // Walk raw cons structure: `do` bindings ((var init step) ...), cond/case
        // clauses and every other list-shaped payload live in CONS cells, not in
        // ESHKOL_OP nodes. Quoted data is unreachable from here (QUOTE_OP is a
        // leaf below), and a set! can only be recognized via an ESHKOL_SET_OP
        // node, so walking cons cells cannot manufacture a false positive out of
        // a literal list.
        if (ast->type == ESHKOL_CONS) {
            return astScanVar(ast->cons_cell.car, var, mode, scope_depth) ||
                   astScanVar(ast->cons_cell.cdr, var, mode, scope_depth);
        }
        if (ast->type != ESHKOL_OP) return false;
        const eshkol_operations_t* op = &ast->operation;
        {
            enum class AstRoute {
                Set, Call, Sequence, Let, Lambda, Define,
                Guard, WithRegion, Raise, Values, CallWithValues, LetValues,
                Match, CallCc, DynamicWind, Owned, Move, Borrow,
                Shared, WeakRef, Compose, Tensor, Diff, Derivative,
                Taylor, Gradient, Jacobian, Hessian, Divergence, Curl,
                Laplacian, DirectionalDeriv, Parameterize, CaseLambda, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call,
                    ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                    ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP,
                    ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                    ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                    ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                    ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                    ESHKOL_FG_INFER_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_FREE_ENERGY_OP,
                    ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                    ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                    ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                    ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_MAKE_PARAMETER_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Compose, ESHKOL_COMPOSE_OP>{},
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
                eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP,
                    ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                    ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP,
                    ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP,
                    ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                    ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Set:
                if (mode == VarScanMode::SetTarget &&
                    scope_depth == 0 &&
                    op->set_op.name && var == op->set_op.name) return true;
                return astScanVar(op->set_op.value, var, mode, scope_depth);
            // ---- call_op layout: func + variables[] --------------------------
            case AstRoute::Call:
            // `do`: call_op.func is CONS(bindings, CONS(test, results)) and
            // call_op.variables[] is the body (see codegenDo).











































             {
                if (op->call_op.func && astScanVar(op->call_op.func, var, mode, scope_depth)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (astScanVar(&op->call_op.variables[i], var, mode, scope_depth)) return true;
                }
                return false;
            }
            // ---- sequence_op layout: expressions[] ---------------------------
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (astScanVar(&op->sequence_op.expressions[i], var, mode, scope_depth)) return true;
                }
                return false;
            case AstRoute::Let: {
                // ESH-0074c: a NAMED let compiles to a loop procedure that takes
                // its free variables as capture arguments, so it captures `var`
                // exactly like a lambda would.
                const bool named = op->op == ESHKOL_LET_OP && op->let_op.name;
                const bool binds_var = bindingListShadows(
                    op->let_op.bindings, op->let_op.num_bindings, var) ||
                    (named && var == op->let_op.name);
                if ((mode == VarScanMode::ClosureCapture ||
                     mode == VarScanMode::ObservationContext) &&
                    scope_depth == 0 && named && !binds_var &&
                    astReferencesVar(op->let_op.body, var)) {
                    return true;
                }
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    const eshkol_ast_t* value =
                        binding->type == ESHKOL_CONS ? binding->cons_cell.cdr : nullptr;
                    unsigned value_depth = scope_depth;
                    if (op->op == ESHKOL_LETREC_OP ||
                        op->op == ESHKOL_LETREC_STAR_OP) {
                        value_depth += binds_var ? 1u : 0u;
                    }
                    if (value && astScanVar(value, var, mode, value_depth)) return true;
                    if (op->op == ESHKOL_LET_STAR_OP && bindingListShadows(
                            binding, 1, var)) {
                        scope_depth++;
                    }
                }
                unsigned body_depth = scope_depth;
                if (binds_var) body_depth++;
                if (astScanVar(op->let_op.body, var, mode, body_depth)) return true;
                return false;
            }
            case AstRoute::Lambda:
                if ((mode == VarScanMode::ClosureCapture ||
                     mode == VarScanMode::ObservationContext) &&
                    scope_depth == 0 &&
                    !paramListShadows(op->lambda_op.parameters, op->lambda_op.num_params,
                                      op->lambda_op.is_variadic ? op->lambda_op.rest_param : nullptr,
                                      var) &&
                    astReferencesVar(op->lambda_op.body, var)) {
                    return true;
                }
                if (mode == VarScanMode::SetTarget &&
                    paramListShadows(op->lambda_op.parameters, op->lambda_op.num_params,
                                     op->lambda_op.is_variadic ? op->lambda_op.rest_param : nullptr,
                                     var)) {
                    return false;
                }
                return astScanVar(op->lambda_op.body, var, mode,
                                  scope_depth + (paramListShadows(
                                      op->lambda_op.parameters,
                                      op->lambda_op.num_params,
                                      op->lambda_op.is_variadic ? op->lambda_op.rest_param : nullptr,
                                      var) ? 1u : 0u));
            case AstRoute::Define:
                // NOT a ClosureCapture site, deliberately. An internal
                // `(define (bump) …)` is compiled by codegenFunctionDefinition,
                // whose capture mechanism is MODULE-LEVEL capture storage
                // (`<fn>_nested_N_capture_<var>`) re-seeded from the enclosing
                // binding at every execution of the define — it never arena-moves
                // the enclosing cell, so it does not split a `do` loop and it does
                // not want one either. Measured: forcing arena storage for
                //     (do ((i 0 (+ i 1)) (a 0)) ((= i 3) a)
                //         (define (bump) (set! a (+ a i))) (bump))
                // turned a correct 3 into a type error. `(define bump (lambda …))`
                // is a different shape and is caught by the LAMBDA_OP case above.
                if (mode == VarScanMode::ObservationContext && scope_depth == 0 &&
                    astReferencesVar(op->define_op.value, var)) return true;
                if (mode == VarScanMode::SetTarget && op->define_op.name &&
                    scope_depth == 0 && var == op->define_op.name) return false;
                return astScanVar(op->define_op.value, var, mode,
                                  scope_depth + ((op->define_op.name &&
                                                  var == op->define_op.name) ? 1u : 0u));
            // ---- named layouts ----------------------------------------------
            case AstRoute::Guard: {
                const bool handler_shadows = op->guard_op.var_name &&
                    var == op->guard_op.var_name;
                if (mode == VarScanMode::ObservationContext && scope_depth == 0 &&
                    !handler_shadows &&
                    astReferencesVar(op->guard_op.clauses, var)) {
                    return true;
                }
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                    if (astScanVar(&op->guard_op.clauses[i], var, mode,
                                   scope_depth + (handler_shadows ? 1u : 0u))) return true;
                }
                for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                    if (astScanVar(&op->guard_op.body[i], var, mode, scope_depth)) return true;
                }
                return false;
            }
            case AstRoute::WithRegion:
                // A set! of an enclosing binding from inside a with-region body
                // stores a value that may live in that region into a location
                // that outlives it. Such a binding gets an arena cell, owned by
                // the region current at binding time, so codegenSet's region
                // write barrier can tell from the cell's address where the
                // value has to be promoted to. A stack slot has no owner the
                // barrier could find.
                if (mode == VarScanMode::ObservationContext && scope_depth == 0) {
                    for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                        if (astScanVar(&op->with_region_op.body[i], var,
                                       VarScanMode::SetTarget, scope_depth)) return true;
                    }
                }
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                    if (astScanVar(&op->with_region_op.body[i], var, mode, scope_depth)) return true;
                }
                return false;
            case AstRoute::Raise:
                return astScanVar(op->raise_op.exception, var, mode, scope_depth);
            case AstRoute::Values:
                for (uint64_t i = 0; i < op->values_op.num_values; i++) {
                    if (astScanVar(&op->values_op.expressions[i], var, mode, scope_depth)) return true;
                }
                return false;
            case AstRoute::CallWithValues:
                return astScanVar(op->call_with_values_op.producer, var, mode, scope_depth) ||
                       astScanVar(op->call_with_values_op.consumer, var, mode, scope_depth);
            case AstRoute::LetValues: {
                for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                    if (astScanVar(&op->let_values_op.producers[i], var, mode,
                                   scope_depth)) return true;
                    if (op->op == ESHKOL_LET_STAR_VALUES_OP) {
                        for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++) {
                            if (op->let_values_op.binding_vars[i][j] &&
                                var == op->let_values_op.binding_vars[i][j]) {
                                scope_depth++;
                                break;
                            }
                        }
                    }
                }
                bool values_shadow = false;
                for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++)
                    for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++)
                        if (op->let_values_op.binding_vars[i][j] &&
                            var == op->let_values_op.binding_vars[i][j]) values_shadow = true;
                if (mode == VarScanMode::SetTarget && scope_depth == 0) {
                    for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++)
                        for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++)
                            if (op->let_values_op.binding_vars[i][j] &&
                                var == op->let_values_op.binding_vars[i][j])
                                return false;
                }
                return astScanVar(op->let_values_op.body, var, mode,
                                  scope_depth + (values_shadow ? 1u : 0u));
            }
            case AstRoute::Match:
                return matchUsesOuterName(op, var, [&](const eshkol_ast_t* expr) {
                    return astScanVar(expr, var, mode, scope_depth);
                });
            case AstRoute::CallCc:
                return astScanVar(op->call_cc_op.proc, var, mode, scope_depth);
            case AstRoute::DynamicWind:
                if (mode == VarScanMode::ObservationContext && scope_depth == 0 &&
                    (astReferencesVar(op->dynamic_wind_op.before, var) ||
                     astReferencesVar(op->dynamic_wind_op.thunk, var) ||
                     astReferencesVar(op->dynamic_wind_op.after, var))) {
                    return true;
                }
                return astScanVar(op->dynamic_wind_op.before, var, mode, scope_depth) ||
                       astScanVar(op->dynamic_wind_op.thunk, var, mode, scope_depth) ||
                       astScanVar(op->dynamic_wind_op.after, var, mode, scope_depth);
            case AstRoute::Owned:
                return astScanVar(op->owned_op.value, var, mode);
            case AstRoute::Move:
                return astScanVar(op->move_op.value, var, mode);
            case AstRoute::Borrow: {
                if (astScanVar(op->borrow_op.value, var, mode)) return true;
                for (uint64_t i = 0; i < op->borrow_op.num_body_exprs; i++) {
                    if (astScanVar(&op->borrow_op.body[i], var, mode)) return true;
                }
                return false;
            }
            case AstRoute::Shared:
                return astScanVar(op->shared_op.value, var, mode);
            case AstRoute::WeakRef:
                return astScanVar(op->weak_ref_op.value, var, mode);
            case AstRoute::Compose:
                return astScanVar(op->compose_op.func_a, var, mode) ||
                       astScanVar(op->compose_op.func_b, var, mode);
            case AstRoute::Tensor:
                for (uint64_t i = 0; i < op->tensor_op.total_elements; i++) {
                    if (astScanVar(&op->tensor_op.elements[i], var, mode)) return true;
                }
                return false;
            // ---- automatic-differentiation ops: each has its OWN union member
            // (function/point/…), NOT the call_op layout — see eshkol.h.
            case AstRoute::Diff:
                return astScanVar(op->diff_op.expression, var, mode);
            case AstRoute::Derivative:
                return astScanVar(op->derivative_op.function, var, mode) ||
                       astScanVar(op->derivative_op.point, var, mode);
            case AstRoute::Taylor:
                return astScanVar(op->taylor_op.function, var, mode) ||
                       astScanVar(op->taylor_op.point, var, mode) ||
                       astScanVar(op->taylor_op.order, var, mode);
            case AstRoute::Gradient:
                return astScanVar(op->gradient_op.function, var, mode) ||
                       astScanVar(op->gradient_op.point, var, mode);
            case AstRoute::Jacobian:
                return astScanVar(op->jacobian_op.function, var, mode) ||
                       astScanVar(op->jacobian_op.point, var, mode);
            case AstRoute::Hessian:
                return astScanVar(op->hessian_op.function, var, mode) ||
                       astScanVar(op->hessian_op.point, var, mode);
            case AstRoute::Divergence:
                return astScanVar(op->divergence_op.function, var, mode) ||
                       astScanVar(op->divergence_op.point, var, mode);
            case AstRoute::Curl:
                return astScanVar(op->curl_op.function, var, mode) ||
                       astScanVar(op->curl_op.point, var, mode);
            case AstRoute::Laplacian:
                return astScanVar(op->laplacian_op.function, var, mode) ||
                       astScanVar(op->laplacian_op.point, var, mode);
            case AstRoute::DirectionalDeriv:
                return astScanVar(op->directional_deriv_op.function, var, mode) ||
                       astScanVar(op->directional_deriv_op.point, var, mode) ||
                       astScanVar(op->directional_deriv_op.direction, var, mode);
            case AstRoute::Parameterize:
                return mode == VarScanMode::ObservationContext &&
                       eshkol_mutation_form_observes(ESHKOL_MUTATION_FORM_PARAMETERIZE);
            case AstRoute::CaseLambda:
                return mode == VarScanMode::ObservationContext &&
                       eshkol_mutation_form_observes(ESHKOL_MUTATION_FORM_CASE_LAMBDA);
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::collectFlatMutationTargets(const eshkol_ast_t* ast,
                                    std::unordered_set<std::string>& targets) {
        if (!ast) return true;
        if (ast->type == ESHKOL_CONS) {
            return collectFlatMutationTargets(ast->cons_cell.car, targets) &&
                   collectFlatMutationTargets(ast->cons_cell.cdr, targets);
        }
        if (ast->type != ESHKOL_OP) return true;
        const eshkol_operations_t* op = &ast->operation;
        {
            enum class AstRoute { Set, Sequence, Call, OtherOperations };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Call,
                    ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP, ESHKOL_LET_OP, ESHKOL_LET_STAR_OP,
                    ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                    ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP,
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
            case AstRoute::Set:
                if (op->set_op.name) targets.insert(op->set_op.name);
                return collectFlatMutationTargets(op->set_op.value, targets);
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; ++i)
                    if (!collectFlatMutationTargets(
                            &op->sequence_op.expressions[i], targets)) return false;
                return true;
            case AstRoute::Call:
                if (!collectFlatMutationTargets(op->call_op.func, targets)) return false;
                for (uint64_t i = 0; i < op->call_op.num_vars; ++i)
                    if (!collectFlatMutationTargets(&op->call_op.variables[i], targets))
                        return false;
                return true;
            case AstRoute::OtherOperations:
                // A nested binder or a union layout not listed above needs the
                // shadow-aware recursive query below.
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::astSetsVar(const eshkol_ast_t* ast, const std::string& var) {
        if (ast && !flat_mutation_ineligible_.count(ast)) {
            auto it = flat_mutation_targets_.find(ast);
            if (it == flat_mutation_targets_.end()) {
                std::unordered_set<std::string> targets;
                if (collectFlatMutationTargets(ast, targets)) {
                    it = flat_mutation_targets_.emplace(ast, std::move(targets)).first;
                } else {
                    flat_mutation_ineligible_.insert(ast);
                }
            }
            if (it != flat_mutation_targets_.end())
                return it->second.count(var) != 0;
        }
        return astScanVar(ast, var, VarScanMode::SetTarget);
    }

bool EshkolLLVMCodeGen::astVarCapturedByNestedClosure(const eshkol_ast_t* ast, const std::string& var) {
        return astScanVar(ast, var, VarScanMode::ClosureCapture);
    }

bool EshkolLLVMCodeGen::astMayBeObservedAfterMutation(const eshkol_ast_t* ast,
                                       const std::string& var) {
        return astScanVar(ast, var, VarScanMode::ObservationContext);
    }

bool EshkolLLVMCodeGen::continuationUseStaysLocal(const eshkol_ast_t* ast, const std::string& name) {
        if (!ast) return true;
        if (ast->type == ESHKOL_CONS) {
            return continuationUseStaysLocal(ast->cons_cell.car, name) &&
                   continuationUseStaysLocal(ast->cons_cell.cdr, name);
        }
        // A bare reference hands the continuation to something else.
        if (ast->type == ESHKOL_VAR) {
            return !(ast->variable.id && name == ast->variable.id);
        }
        if (ast->type != ESHKOL_OP) return true;
        const eshkol_operations_t* op = &ast->operation;
        {
            enum class AstRoute { Call, If, Sequence, Set, Lambda, OtherOperations };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If,
                    ESHKOL_IF_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_COND_OP,
                    ESHKOL_CASE_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP,
                    ESHKOL_LETREC_STAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_MATCH_OP,
                    ESHKOL_DO_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                    ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                    ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP,
                    ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP,
                    ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP,
                    ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                    ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP,
                    ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP,
                    ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP,
                    ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP,
                    ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP,
                    ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP,
                    ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP,
                    ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                    ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP,
                    ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP,
                    ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP,
                    ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                    ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                    ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                    ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                const eshkol_ast_t* f = op->call_op.func;
                const bool calls_it = f && f->type == ESHKOL_VAR && f->variable.id &&
                                      name == f->variable.id;
                if (!calls_it && !continuationUseStaysLocal(f, name)) return false;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!continuationUseStaysLocal(&op->call_op.variables[i], name))
                        return false;
                }
                return true;
            }
            // Same func + variables[] layout, but no operator exemption: the
            // head of an `if` is a value, not a callee.
            case AstRoute::If: {
                if (!continuationUseStaysLocal(op->call_op.func, name)) return false;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!continuationUseStaysLocal(&op->call_op.variables[i], name))
                        return false;
                }
                return true;
            }
            // A multi-expression lambda body is a sequence, so this is the
            // shape the common `(lambda (k) … (k v) …)` idiom actually takes.
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (!continuationUseStaysLocal(&op->sequence_op.expressions[i], name))
                        return false;
                }
                return true;
            case AstRoute::Set:
                // (set! g k) reaches the VAR case through the value and fails.
                return continuationUseStaysLocal(op->set_op.value, name);
            case AstRoute::Lambda:
                // Any reference from inside a nested lambda may outlive us.
                if (paramListShadows(op->lambda_op.parameters, op->lambda_op.num_params,
                                     op->lambda_op.is_variadic ? op->lambda_op.rest_param
                                                               : nullptr,
                                     name)) {
                    return true;
                }
                return !astReferencesVar(op->lambda_op.body, name);
            case AstRoute::OtherOperations:
                return !astReferencesVar(ast, name);
        }
        }
    }

bool EshkolLLVMCodeGen::astReferencesVarScoped(const eshkol_ast_t* ast, const std::string& var,
                                bool shadowed) {
        if (!ast) return false;
        if (ast->type == ESHKOL_VAR) {
            return !shadowed && ast->variable.id && var == ast->variable.id;
        }
        if (ast->type == ESHKOL_CONS) {
            return astReferencesVarScoped(ast->cons_cell.car, var, shadowed) ||
                   astReferencesVarScoped(ast->cons_cell.cdr, var, shadowed);
        }
        if (ast->type != ESHKOL_OP) return false;

        const eshkol_operations_t* op = &ast->operation;

        // A user-shadowable builtin is parsed into its own OP node, not into a
        // CALL_OP whose `func` is a VAR — `(walk e acc)` is ESHKOL_WALK_OP, and
        // the identifier `walk` appears nowhere in the subtree. A letrec- or
        // define-bound `walk` is nonetheless referenced by that node (see
        // userShadowableOps and the hasUserShadow redirect in codegenOperation),
        // so the reference test has to name the op itself. Dropping this made
        // codegenLambda's letrec-cell capture scan miss the binding entirely and
        // the body then loaded the enclosing frame's alloca from inside the
        // lambda function — "Referring to an instruction in another function!".
        // The scope rule is the same as for a VAR: an inner binder that rebinds
        // the name means this node no longer refers to the outer one.
        {
            const auto& shadowable = userShadowableOps();
            auto shadow_it = shadowable.find(op->op);
            if (!shadowed && shadow_it != shadowable.end() &&
                var == shadow_it->second) {
                return true;
            }
        }

        {
            enum class AstRoute {
                Set, Call, Sequence, Let, Lambda, Define,
                Guard, Match, LetValues, CallCc, DynamicWind, WithRegion, Unify,
                OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call,
                    ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                    ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unify,
                    ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                    ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                    ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                    ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                    ESHKOL_FG_INFER_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_FREE_ENERGY_OP,
                    ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                    ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                    ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                    ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_MAKE_PARAMETER_OP,
                    ESHKOL_EXTERN_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_VAR_OP,
                    ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP,
                    ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                    ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                    ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                    ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                    ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                    ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_RAISE_OP,
                    ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP,
                    ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                    ESHKOL_PARAMETERIZE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                    ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Set:
                return (!shadowed && op->set_op.name && var == op->set_op.name) ||
                       astReferencesVarScoped(op->set_op.value, var, shadowed);
            case AstRoute::Call:
                if (astReferencesVarScoped(op->call_op.func, var, shadowed)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (astReferencesVarScoped(&op->call_op.variables[i], var, shadowed)) return true;
                }
                return false;
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (astReferencesVarScoped(&op->sequence_op.expressions[i], var, shadowed)) return true;
                }
                return false;
            case AstRoute::Let: {
                bool binds_var = bindingListShadows(
                    op->let_op.bindings, op->let_op.num_bindings, var);
                if (op->let_op.name && var == op->let_op.name) binds_var = true;
                bool current_shadowed = shadowed;
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    const eshkol_ast_t* value =
                        binding->type == ESHKOL_CONS ? binding->cons_cell.cdr : nullptr;
                    bool value_shadowed = current_shadowed;
                    if (op->op == ESHKOL_LETREC_OP ||
                        op->op == ESHKOL_LETREC_STAR_OP) {
                        value_shadowed = shadowed || binds_var;
                    }
                    if (value && astReferencesVarScoped(value, var, value_shadowed)) return true;
                    if (op->op == ESHKOL_LET_STAR_OP && bindingListShadows(
                            binding, 1, var)) {
                        current_shadowed = true;
                    }
                }
                return astReferencesVarScoped(op->let_op.body, var,
                                              current_shadowed || binds_var);
            }
            case AstRoute::Lambda:
                return astReferencesVarScoped(
                    op->lambda_op.body, var,
                    shadowed || paramListShadows(
                        op->lambda_op.parameters, op->lambda_op.num_params,
                        op->lambda_op.is_variadic ? op->lambda_op.rest_param : nullptr,
                        var));
            case AstRoute::Define:
                return astReferencesVarScoped(
                    op->define_op.value, var,
                    shadowed || (op->define_op.name && var == op->define_op.name) ||
                    paramListShadows(op->define_op.parameters,
                                     op->define_op.num_params,
                                     op->define_op.is_variadic ? op->define_op.rest_param : nullptr,
                                     var));
            case AstRoute::Guard: {
                const bool handler_shadows = op->guard_op.var_name &&
                    var == op->guard_op.var_name;
                for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                    if (astReferencesVarScoped(&op->guard_op.body[i], var, shadowed)) return true;
                }
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                    if (astReferencesVarScoped(&op->guard_op.clauses[i], var,
                                               shadowed || handler_shadows)) return true;
                }
                return false;
            }
            case AstRoute::LetValues: {
                bool current_shadowed = shadowed;
                for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                    if (astReferencesVarScoped(&op->let_values_op.producers[i], var,
                                               current_shadowed)) return true;
                    if (op->op == ESHKOL_LET_STAR_VALUES_OP) {
                        for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++) {
                            if (op->let_values_op.binding_vars[i][j] &&
                                var == op->let_values_op.binding_vars[i][j]) {
                                current_shadowed = true;
                                break;
                            }
                        }
                    }
                }
                if (astReferencesVarScoped(op->let_values_op.body, var,
                                           current_shadowed ||
                                           [&]() {
                                               for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++)
                                                   for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++)
                                                       if (op->let_values_op.binding_vars[i][j] &&
                                                           var == op->let_values_op.binding_vars[i][j]) return true;
                                               return false;
                                           }())) return true;
                return false;
            }
            case AstRoute::Match:
                return matchUsesOuterName(op, var, [&](const eshkol_ast_t* expr) {
                    return astReferencesVarScoped(expr, var, shadowed);
                });
            case AstRoute::CallCc:
                return astReferencesVarScoped(op->call_cc_op.proc, var, shadowed);
            case AstRoute::DynamicWind:
                return astReferencesVarScoped(op->dynamic_wind_op.before, var, shadowed) ||
                       astReferencesVarScoped(op->dynamic_wind_op.thunk, var, shadowed) ||
                       astReferencesVarScoped(op->dynamic_wind_op.after, var, shadowed);
            case AstRoute::WithRegion:
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++)
                    if (astReferencesVarScoped(&op->with_region_op.body[i], var, shadowed)) return true;
                return false;
            case AstRoute::Unify:
                if (astReferencesVarScoped(op->call_op.func, var, shadowed)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (astReferencesVarScoped(&op->call_op.variables[i], var, shadowed)) return true;
                }
                return false;
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::astReferencesVar(const eshkol_ast_t* ast, const std::string& var) {
        return astReferencesVarScoped(ast, var, false);
    }

bool EshkolLLVMCodeGen::astUsesNameAsValue(const eshkol_ast_t* ast, const std::string& name) {
        if (!ast) return false;
        if (ast->type == ESHKOL_VAR) {
            return ast->variable.id && name == ast->variable.id;
        }
        if (ast->type == ESHKOL_CONS) {
            return astUsesNameAsValue(ast->cons_cell.car, name) ||
                   astUsesNameAsValue(ast->cons_cell.cdr, name);
        }
        if (ast->type != ESHKOL_OP) return false;

        const eshkol_operations_t* op = &ast->operation;
        {
            enum class AstRoute {
                Call, If, Sequence, Set, Let, Lambda,
                Define, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If,
                    ESHKOL_IF_OP, ESHKOL_COND_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                    ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                    ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                    ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                    ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP,
                    ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP,
                    ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP,
                    ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                    ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP,
                    ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP,
                    ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP,
                    ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP,
                    ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP,
                    ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP,
                    ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP,
                    ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                    ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP,
                    ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP,
                    ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP,
                    ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                    ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                    ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                    ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                // The callee position of a direct `(name …)` call does not make
                // the procedure escape; every argument position does.
                const eshkol_ast_t* callee = op->call_op.func;
                const bool direct_self_call =
                    callee && callee->type == ESHKOL_VAR && callee->variable.id &&
                    name == callee->variable.id;
                if (!direct_self_call && astUsesNameAsValue(callee, name)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (astUsesNameAsValue(&op->call_op.variables[i], name)) return true;
                }
                return false;
            }
            case AstRoute::If:
                if (astUsesNameAsValue(op->call_op.func, name)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (astUsesNameAsValue(&op->call_op.variables[i], name)) return true;
                }
                return false;
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (astUsesNameAsValue(&op->sequence_op.expressions[i], name)) return true;
                }
                return false;
            case AstRoute::Set:
                return (op->set_op.name && name == op->set_op.name) ||
                       astUsesNameAsValue(op->set_op.value, name);
            case AstRoute::Let:
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    if (astUsesNameAsValue(&op->let_op.bindings[i], name)) return true;
                }
                return astUsesNameAsValue(op->let_op.body, name);
            case AstRoute::Lambda:
                return astUsesNameAsValue(op->lambda_op.body, name);
            case AstRoute::Define:
                return astUsesNameAsValue(op->define_op.value, name);
            case AstRoute::OtherOperations:
                // Conservative: any reference at all counts as an escape.
                return astReferencesVar(ast, name);
        }
        }
    }

void EshkolLLVMCodeGen::findFreeVariablesImpl(const eshkol_ast_t* ast,
                          const std::unordered_map<std::string, Value*>& current_scope,
                          const eshkol_ast_t* parameters, uint64_t num_params,
                          std::vector<std::string>& free_vars,
                          std::unordered_set<std::string>& bound_vars) {
        if (!ast) return;

        switch (ast->type) {
            case ESHKOL_VAR: {
                std::string var_name = ast->variable.id;


                // Check if this variable is a parameter of the current lambda
                bool is_parameter = false;
                if (parameters) {
                    for (uint64_t i = 0; i < num_params; i++) {
                        if (parameters[i].type == ESHKOL_VAR &&
                            parameters[i].variable.id &&
                            var_name == parameters[i].variable.id) {
                            is_parameter = true;
                            break;
                        }
                    }
                }

                // NESTED CLOSURE FIX: Also check if bound by an enclosing lambda
                if (!is_parameter && bound_vars.find(var_name) != bound_vars.end()) {
                    is_parameter = true;  // Treat enclosing lambda params as bound
                }

                // A named-let loop procedure referenced by name -- called, or
                // passed as a value to map, for-each, ... -- needs the cells of
                // its own free variables wherever it is entered, so a lambda
                // that refers to it captures those variables too.
                if (!is_parameter) {
                    auto fn_it = function_table.find(var_name);
                    auto nlc_it = (fn_it != function_table.end())
                        ? named_let_captures.find(fn_it->second)
                        : named_let_captures.end();
                    if (nlc_it != named_let_captures.end()) {
                        for (const std::string& cap_name : nlc_it->second) {
                            bool cap_bound = bound_vars.find(cap_name) != bound_vars.end();
                            for (uint64_t p = 0; !cap_bound && parameters && p < num_params; p++) {
                                if (parameters[p].type == ESHKOL_VAR && parameters[p].variable.id &&
                                    cap_name == parameters[p].variable.id) {
                                    cap_bound = true;
                                }
                            }
                            if (!cap_bound &&
                                current_scope.find(cap_name) != current_scope.end() &&
                                std::find(free_vars.begin(), free_vars.end(), cap_name) == free_vars.end()) {
                                free_vars.push_back(cap_name);
                            }
                        }
                    }
                }

                // If not a parameter and exists in current scope or REPL registry, it's a free variable
                if (!is_parameter) {
                    bool is_free_var = false;

                    // LETREC REFACTOR: Skip names that are letrec-bound (they're accessed via globals/allocas, not captures)
                    if (letrec_excluded_capture_names.find(var_name) != letrec_excluded_capture_names.end()) {
                        // This is a letrec-bound name - don't capture it
                        break;
                    }

                    // Check local symbol table first
                    if (current_scope.find(var_name) != current_scope.end()) {
                        Value* val = current_scope.at(var_name);
                        // Skip if it's a Function (built-ins, user-defined functions, etc.)
                        if (val && !isa<Function>(val)) {
                            is_free_var = true;
                        }
                    }
                    // REPL MODE: Also check REPL registry for cross-module variables
                    else if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                        // Only capture names registered as symbols (user-defined variables).
                        // Stdlib functions registered only in eshkol::llvm_codegen_detail::replFunctionAddresses()
                        // must NOT be captured — they have no closure tagged_value to
                        // store, and capturing them produces a garbage callable-check
                        // failure at runtime. User lambdas are registered in BOTH maps,
                        // so they still capture correctly via this branch.
                        //
                        // Stdlib top-level data globals (e.g. SRFI 41 `stream-null`)
                        // also live in eshkol::llvm_codegen_detail::replSymbolAddresses() but MUST NOT be
                        // captured — they're accessible by external-GlobalVariable
                        // load (see lookup path in codegenAST ~line 7480), and
                        // capturing them snapshots whatever bits were at the
                        // address at lambda-creation time (often pre-init zeros),
                        // not the live module state. Restrict capture to names
                        // explicitly marked as user variables.
                        if (eshkol::llvm_codegen_detail::replSymbolAddresses().find(var_name) != eshkol::llvm_codegen_detail::replSymbolAddresses().end()
                            && eshkol::llvm_codegen_detail::replUserVariableNames().count(var_name) > 0) {
                            is_free_var = true;
                        }
                    }

                    if (is_free_var) {
                        // Check if already in free_vars to avoid duplicates
                        if (std::find(free_vars.begin(), free_vars.end(), var_name) == free_vars.end()) {
                            free_vars.push_back(var_name);
                        }
                    }
                }
                break;
            }
            case ESHKOL_OP: {
                const eshkol_operations_t* op = &ast->operation;
                {
                    enum class AstRoute {
                        Call, Sequence, Let, LetStar, Lambda, Cond,
                        And, If, Define, Set, Gradient, Derivative,
                        Taylor, DirectionalDeriv, When, DynamicWind, CallCc, Guard,
                        Raise, Values, CallWithValues, Match, WithRegion, Borrow,
                        Owned, Move, Shared, WeakRef, Diff, Jacobian,
                        Hessian, Divergence, Curl, Laplacian, Unify, Tensor,
                        LogicVar, LetValues, LetStarValues, CaseLambda, Parameterize, OtherOperations
                    };
                    switch (eshkol::routeAstOperation(op->op,
                        eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Let, ESHKOL_LET_OP>{},
                        eshkol::AstRouteGroup<AstRoute::LetStar,
                            ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                        eshkol::AstRouteGroup<AstRoute::And,
                            ESHKOL_AND_OP, ESHKOL_OR_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Taylor,
                            ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                        eshkol::AstRouteGroup<AstRoute::When,
                            ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_DO_OP, ESHKOL_CASE_OP,
                            ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                        eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                        eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                        eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                        eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Curl, ESHKOL_CURL_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Unify,
                            ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                            ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                            ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                            ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                            ESHKOL_FG_INFER_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_FREE_ENERGY_OP,
                            ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                            ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                            ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                            ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                            ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_MAKE_PARAMETER_OP,
                            ESHKOL_EXTERN_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                        eshkol::AstRouteGroup<AstRoute::LogicVar, ESHKOL_LOGIC_VAR_OP>{},
                        eshkol::AstRouteGroup<AstRoute::LetValues, ESHKOL_LET_VALUES_OP>{},
                        eshkol::AstRouteGroup<AstRoute::LetStarValues, ESHKOL_LET_STAR_VALUES_OP>{},
                        eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::OtherOperations,
                            ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                            ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                            ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_TYPE_ANNOTATION_OP,
                            ESHKOL_FORALL_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                            ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                            ESHKOL_THE_OP
                        >{}
                    )) {
                    case AstRoute::Call: {
                        // Check the function expression - it could be a captured lambda or variable
                        if (op->call_op.func) {
                            findFreeVariablesImpl(op->call_op.func, current_scope, parameters, num_params, free_vars, bound_vars);
                            if (op->call_op.func->type == ESHKOL_VAR &&
                                op->call_op.func->variable.id) {
                                std::string call_name = op->call_op.func->variable.id;
                                auto fn_it = function_table.find(call_name);
                                if (fn_it != function_table.end()) {
                                    auto nlc_it = named_let_captures.find(fn_it->second);
                                    if (nlc_it != named_let_captures.end()) {
                                        for (const std::string& cap_name : nlc_it->second) {
                                            bool is_bound = bound_vars.find(cap_name) != bound_vars.end();
                                            if (!is_bound && parameters) {
                                                for (uint64_t p = 0; p < num_params; p++) {
                                                    if (parameters[p].type == ESHKOL_VAR &&
                                                        parameters[p].variable.id &&
                                                        cap_name == parameters[p].variable.id) {
                                                        is_bound = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if (!is_bound &&
                                                current_scope.find(cap_name) != current_scope.end() &&
                                                std::find(free_vars.begin(), free_vars.end(), cap_name) == free_vars.end()) {
                                                free_vars.push_back(cap_name);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            findFreeVariablesImpl(&op->call_op.variables[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    }
                    case AstRoute::Sequence:
                        for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                            findFreeVariablesImpl(&op->sequence_op.expressions[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Let: {
                        // CRITICAL: Handle let expressions to find free variables in bindings and body
                        //
                        // LE-20 (SHADOWED-BINDING SCOPE FIX): a binding form's names are
                        // bound in its BODY ONLY, so they must be pushed onto `bound_vars`
                        // for the body walk — never subtracted from `free_vars` afterwards.
                        // The old code walked the body with the enclosing bound set and then
                        // erased every let-bound name from the WHOLE `free_vars` vector. That
                        // erase is not scoped: it also deleted a capture that a SIBLING
                        // sub-expression, walked earlier, had legitimately recorded. Concretely
                        //     (let try ((a 0))
                        //       (let* ((acc1 (* acc 2))                 ; records `acc` — correct
                        //              (acc2 (let loop ((k 0) (acc acc1)) ...))))  ; erased it
                        // dropped `acc` (a parameter of the enclosing named let) from `try`'s
                        // capture list, and codegenVariable then reported
                        // "Undefined variable: acc" at the legal reference `(* acc 2)`.
                        // Walking with a per-scope bound set makes the inner rebinding invisible
                        // to everything outside the inner form, which is the R7RS rule and what
                        // the bytecode VM already implements.
                        std::vector<std::string> let_bound_names;
                        for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                            const eshkol_ast_t* binding = &op->let_op.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.car) {
                                const eshkol_ast_t* var_ast = binding->cons_cell.car;
                                if (var_ast->type == ESHKOL_VAR && var_ast->variable.id) {
                                    let_bound_names.push_back(var_ast->variable.id);
                                }
                            }
                        }

                        // Search binding VALUE expressions. R7RS 4.2.2/4.2.4: the inits of
                        // `let` and of a named `let` are evaluated in the scope OUTSIDE the
                        // binding form, so they are walked with the enclosing bound set —
                        // a name the form itself binds does NOT shadow them.
                        for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                            const eshkol_ast_t* binding = &op->let_op.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                findFreeVariablesImpl(binding->cons_cell.cdr, current_scope, parameters, num_params, free_vars, bound_vars);
                            }
                        }

                        // Search let body with the new names bound. For a named let the loop
                        // name is bound in the body too (it names the loop procedure).
                        if (op->let_op.body) {
                            std::unordered_set<std::string> body_bound_vars = bound_vars;
                            body_bound_vars.insert(let_bound_names.begin(), let_bound_names.end());
                            if (op->let_op.name) {
                                body_bound_vars.insert(op->let_op.name);
                            }
                            findFreeVariablesImpl(op->let_op.body, current_scope, parameters, num_params, free_vars, body_bound_vars);
                        }
                        break;
                    }
                    case AstRoute::LetStar: {
                        // Handle let*, letrec, and letrec* — same per-scope rule as `let`
                        // (see the LE-20 note above), but with each form's own init scoping:
                        //   let*    — init i sees bindings 0..i-1
                        //   letrec/letrec* — every init sees every name in the group
                        std::vector<std::string> binding_names(op->let_op.num_bindings);
                        for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                            const eshkol_ast_t* binding = &op->let_op.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.car) {
                                const eshkol_ast_t* var_ast = binding->cons_cell.car;
                                if (var_ast->type == ESHKOL_VAR && var_ast->variable.id) {
                                    binding_names[i] = var_ast->variable.id;
                                }
                            }
                        }

                        const bool inits_see_whole_group = (op->op != ESHKOL_LET_STAR_OP);
                        std::unordered_set<std::string> init_bound_vars = bound_vars;
                        if (inits_see_whole_group) {
                            for (const std::string& name : binding_names) {
                                if (!name.empty()) init_bound_vars.insert(name);
                            }
                        }

                        // Search binding VALUE expressions
                        for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                            const eshkol_ast_t* binding = &op->let_op.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                findFreeVariablesImpl(binding->cons_cell.cdr, current_scope, parameters, num_params, free_vars, init_bound_vars);
                            }
                            // let*: this binding is in scope for every LATER init.
                            if (!inits_see_whole_group && !binding_names[i].empty()) {
                                init_bound_vars.insert(binding_names[i]);
                            }
                        }

                        // Search let body with the whole group bound
                        if (op->let_op.body) {
                            std::unordered_set<std::string> body_bound_vars = bound_vars;
                            for (const std::string& name : binding_names) {
                                if (!name.empty()) body_bound_vars.insert(name);
                            }
                            if (op->let_op.name) {
                                body_bound_vars.insert(op->let_op.name);
                            }
                            findFreeVariablesImpl(op->let_op.body, current_scope, parameters, num_params, free_vars, body_bound_vars);
                        }
                        break;
                    }
                    case AstRoute::Lambda: {
                        // NESTED CLOSURE FIX: For nested lambdas, add current lambda's parameters
                        // to bound_vars before recursing, so they're not mistaken for globals
                        std::unordered_set<std::string> nested_bound_vars = bound_vars;
                        if (parameters) {
                            for (uint64_t i = 0; i < num_params; i++) {
                                if (parameters[i].type == ESHKOL_VAR && parameters[i].variable.id) {
                                    nested_bound_vars.insert(parameters[i].variable.id);
                                }
                            }
                        }
                        // Nested lambda - search its body too (but its parameters are bound)
                        if (op->lambda_op.body) {
                            findFreeVariablesImpl(op->lambda_op.body, current_scope,
                                             op->lambda_op.parameters, op->lambda_op.num_params, free_vars, nested_bound_vars);
                        }
                        break;
                    }
                    case AstRoute::Cond:
                        // Handle cond expressions - search all clauses
                        // cond uses call_op structure where each variable is a clause
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            const eshkol_ast_t* clause = &op->call_op.variables[i];
                            // Each clause is a CALL_OP: (test expr...)
                            if (clause->type == ESHKOL_OP && clause->operation.op == ESHKOL_CALL_OP) {
                                // The func is the test expression
                                if (clause->operation.call_op.func) {
                                    findFreeVariablesImpl(clause->operation.call_op.func, current_scope, parameters, num_params, free_vars, bound_vars);
                                }
                                // The variables are the body expressions
                                for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                                    findFreeVariablesImpl(&clause->operation.call_op.variables[j], current_scope, parameters, num_params, free_vars, bound_vars);
                                }
                            }
                        }
                        break;
                    case AstRoute::And:
                        // Handle and/or expressions - search all arguments
                        // NOTE: AND_OP/OR_OP use sequence_op structure, NOT call_op!
                        for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                            findFreeVariablesImpl(&op->sequence_op.expressions[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::If:
                        // IF_OP uses call_op: variables[0]=cond, [1]=then, [2]=else
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            findFreeVariablesImpl(&op->call_op.variables[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Define:
                        // Handle define expressions - search the value
                        if (op->define_op.value) {
                            findFreeVariablesImpl(op->define_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Set: {
                        // Handle set! - the variable being mutated may be a free variable
                        std::string set_var_name = op->set_op.name;

                        // LETREC REFACTOR: Skip names that are letrec-bound (they're accessed via globals, not captures)
                        if (letrec_excluded_capture_names.find(set_var_name) != letrec_excluded_capture_names.end()) {
                            // This is a letrec-bound name - don't capture it, just process the value
                            if (op->set_op.value) {
                                findFreeVariablesImpl(op->set_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                            }
                            break;
                        }

                        // Check if the variable being set is from outer scope
                        bool is_parameter = false;
                        if (parameters) {
                            for (uint64_t i = 0; i < num_params; i++) {
                                if (parameters[i].type == ESHKOL_VAR &&
                                    parameters[i].variable.id &&
                                    set_var_name == parameters[i].variable.id) {
                                    is_parameter = true;
                                    break;
                                }
                            }
                        }

                        // NESTED CLOSURE FIX: Also check bound_vars
                        if (!is_parameter && bound_vars.find(set_var_name) != bound_vars.end()) {
                            is_parameter = true;
                        }

                        // If not a parameter, check if it's in outer scope (free variable)
                        if (!is_parameter && current_scope.find(set_var_name) != current_scope.end()) {
                            Value* val = current_scope.at(set_var_name);
                            if (val && !isa<Function>(val)) {
                                if (std::find(free_vars.begin(), free_vars.end(), set_var_name) == free_vars.end()) {
                                    free_vars.push_back(set_var_name);
                                }
                            }
                        }

                        // Also search the value expression for free variables
                        if (op->set_op.value) {
                            findFreeVariablesImpl(op->set_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    }
                    case AstRoute::Gradient:
                        // GRADIENT FREE VARS FIX: Search both function and point expressions
                        if (op->gradient_op.function) {
                            findFreeVariablesImpl(op->gradient_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->gradient_op.point) {
                            findFreeVariablesImpl(op->gradient_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Derivative:
                        // DERIVATIVE FREE VARS FIX: Search both function and point expressions
                        if (op->derivative_op.function) {
                            findFreeVariablesImpl(op->derivative_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->derivative_op.point) {
                            findFreeVariablesImpl(op->derivative_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Taylor:
                        // ESH-0186: search function, point, and order expressions
                        if (op->taylor_op.function) {
                            findFreeVariablesImpl(op->taylor_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->taylor_op.point) {
                            findFreeVariablesImpl(op->taylor_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->taylor_op.order) {
                            findFreeVariablesImpl(op->taylor_op.order, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::DirectionalDeriv:
                        // DIRECTIONAL_DERIV FREE VARS FIX: Search function, point, and direction
                        if (op->directional_deriv_op.function) {
                            findFreeVariablesImpl(op->directional_deriv_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->directional_deriv_op.point) {
                            findFreeVariablesImpl(op->directional_deriv_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->directional_deriv_op.direction) {
                            findFreeVariablesImpl(op->directional_deriv_op.direction, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::When:
                        // These use call_op: search all variables
                        if (op->call_op.func) {
                            findFreeVariablesImpl(op->call_op.func, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            findFreeVariablesImpl(&op->call_op.variables[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::DynamicWind:
                        // Recurse into all three thunks
                        if (op->dynamic_wind_op.before) {
                            findFreeVariablesImpl(op->dynamic_wind_op.before, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->dynamic_wind_op.thunk) {
                            findFreeVariablesImpl(op->dynamic_wind_op.thunk, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->dynamic_wind_op.after) {
                            findFreeVariablesImpl(op->dynamic_wind_op.after, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::CallCc:
                        // Recurse into the procedure
                        if (op->call_cc_op.proc) {
                            findFreeVariablesImpl(op->call_cc_op.proc, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Guard: {
                        // Recurse into body expressions and clause expressions
                        for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                            findFreeVariablesImpl(&op->guard_op.body[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                            findFreeVariablesImpl(&op->guard_op.clauses[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    }
                    case AstRoute::Raise:
                        if (op->raise_op.exception) {
                            findFreeVariablesImpl(op->raise_op.exception, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Values:
                        for (uint64_t i = 0; i < op->values_op.num_values; i++) {
                            findFreeVariablesImpl(&op->values_op.expressions[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::CallWithValues:
                        if (op->call_with_values_op.producer) {
                            findFreeVariablesImpl(op->call_with_values_op.producer, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->call_with_values_op.consumer) {
                            findFreeVariablesImpl(op->call_with_values_op.consumer, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Match: {
                        if (op->match_op.expr) {
                            findFreeVariablesImpl(op->match_op.expr, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        for (uint64_t i = 0; i < op->match_op.num_clauses; ++i) {
                            const auto& clause = op->match_op.clauses[i];
                            PatternScope scope;
                            scope.collect(clause.pattern);
                            for (auto* expr : scope.expressions)
                                findFreeVariablesImpl(expr, current_scope, parameters, num_params, free_vars, bound_vars);
                            scope.names.insert(bound_vars.begin(), bound_vars.end());
                            findFreeVariablesImpl(clause.guard, current_scope, parameters, num_params, free_vars, scope.names);
                            findFreeVariablesImpl(clause.body, current_scope, parameters, num_params, free_vars, scope.names);
                        }
                        break;
                    }
                    case AstRoute::WithRegion:
                        for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                            findFreeVariablesImpl(&op->with_region_op.body[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Borrow:
                        if (op->borrow_op.value) {
                            findFreeVariablesImpl(op->borrow_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        for (uint64_t i = 0; i < op->borrow_op.num_body_exprs; i++) {
                            findFreeVariablesImpl(&op->borrow_op.body[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Owned:
                        if (op->owned_op.value) {
                            findFreeVariablesImpl(op->owned_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Move:
                        if (op->move_op.value) {
                            findFreeVariablesImpl(op->move_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Shared:
                        if (op->shared_op.value) {
                            findFreeVariablesImpl(op->shared_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::WeakRef:
                        if (op->weak_ref_op.value) {
                            findFreeVariablesImpl(op->weak_ref_op.value, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Diff:
                        if (op->diff_op.expression) {
                            findFreeVariablesImpl(op->diff_op.expression, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Jacobian:
                        if (op->jacobian_op.function) {
                            findFreeVariablesImpl(op->jacobian_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->jacobian_op.point) {
                            findFreeVariablesImpl(op->jacobian_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Hessian:
                        if (op->hessian_op.function) {
                            findFreeVariablesImpl(op->hessian_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->hessian_op.point) {
                            findFreeVariablesImpl(op->hessian_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Divergence:
                        if (op->divergence_op.function) {
                            findFreeVariablesImpl(op->divergence_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->divergence_op.point) {
                            findFreeVariablesImpl(op->divergence_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Curl:
                        if (op->curl_op.function) {
                            findFreeVariablesImpl(op->curl_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->curl_op.point) {
                            findFreeVariablesImpl(op->curl_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    case AstRoute::Laplacian:
                        if (op->laplacian_op.function) {
                            findFreeVariablesImpl(op->laplacian_op.function, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        if (op->laplacian_op.point) {
                            findFreeVariablesImpl(op->laplacian_op.point, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;
                    // Logic/consciousness operations use call_op structure
                    case AstRoute::Unify:
                            // call_op (fg-observe! fg var-id state)




















                        // call_op holding the init expr (parse-transformed)

                        if (op->call_op.func) {
                            findFreeVariablesImpl(op->call_op.func, current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            findFreeVariablesImpl(&op->call_op.variables[i], current_scope, parameters, num_params, free_vars, bound_vars);
                        }
                        break;

                    // Tensor literal #(elem ...) — recurse into each element so
                    // captures inside `(let ((x 1)) #(x 2 3))` are seen.
                    case AstRoute::Tensor:
                        for (uint64_t i = 0; i < op->tensor_op.total_elements; i++) {
                            findFreeVariablesImpl(&op->tensor_op.elements[i], current_scope,
                                                  parameters, num_params, free_vars, bound_vars);
                        }
                        break;

                    // Logic-variable reference (?x) — globally interned, no
                    // lexical capture.  Treat as leaf.
                    case AstRoute::LogicVar:
                        break;

                    // (let-values (((vars...) producer) ...) body)
                    // Producers run in the OUTER scope; only the body sees the
                    // newly-bound names.  Save/restore bound_vars around body.
                    case AstRoute::LetValues: {
                        for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                            findFreeVariablesImpl(&op->let_values_op.producers[i],
                                                  current_scope, parameters, num_params,
                                                  free_vars, bound_vars);
                        }
                        std::unordered_set<std::string> saved_bound = bound_vars;
                        for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                            for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++) {
                                if (op->let_values_op.binding_vars[i][j]) {
                                    bound_vars.insert(op->let_values_op.binding_vars[i][j]);
                                }
                            }
                        }
                        if (op->let_values_op.body) {
                            findFreeVariablesImpl(op->let_values_op.body, current_scope,
                                                  parameters, num_params, free_vars, bound_vars);
                        }
                        bound_vars = saved_bound;
                        break;
                    }

                    // (let*-values ...) — like let-values but each producer
                    // can see vars bound by all earlier clauses.
                    case AstRoute::LetStarValues: {
                        std::unordered_set<std::string> saved_bound = bound_vars;
                        for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                            findFreeVariablesImpl(&op->let_values_op.producers[i],
                                                  current_scope, parameters, num_params,
                                                  free_vars, bound_vars);
                            for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++) {
                                if (op->let_values_op.binding_vars[i][j]) {
                                    bound_vars.insert(op->let_values_op.binding_vars[i][j]);
                                }
                            }
                        }
                        if (op->let_values_op.body) {
                            findFreeVariablesImpl(op->let_values_op.body, current_scope,
                                                  parameters, num_params, free_vars, bound_vars);
                        }
                        bound_vars = saved_bound;
                        break;
                    }

                    // case-lambda is normally transformed at parse time into a
                    // variadic dispatch lambda — but the analyser may run on
                    // pre-transform ASTs (type checker, audits).  Recurse into
                    // each clause so we don't silently drop captures.
                    case AstRoute::CaseLambda:
                        for (uint64_t i = 0; i < op->case_lambda_op.num_clauses; i++) {
                            findFreeVariablesImpl(&op->case_lambda_op.clauses[i],
                                                  current_scope, parameters, num_params,
                                                  free_vars, bound_vars);
                        }
                        break;

                    // (parameterize ((p v) ...) body) — also parse-transformed.
                    // Recurse into both sides of every binding plus the body.
                    // Defensive: the AST has separate params/values arrays.
                    case AstRoute::Parameterize:
                        for (uint64_t i = 0; i < op->parameterize_op.num_bindings; i++) {
                            if (op->parameterize_op.params) {
                                findFreeVariablesImpl(&op->parameterize_op.params[i],
                                                      current_scope, parameters, num_params,
                                                      free_vars, bound_vars);
                            }
                            if (op->parameterize_op.values) {
                                findFreeVariablesImpl(&op->parameterize_op.values[i],
                                                      current_scope, parameters, num_params,
                                                      free_vars, bound_vars);
                            }
                        }
                        if (op->parameterize_op.body) {
                            findFreeVariablesImpl(op->parameterize_op.body, current_scope,
                                                  parameters, num_params, free_vars, bound_vars);
                        }
                        break;

                    case AstRoute::OtherOperations:
                        break;
                }
                }
                break;
            }
            case ESHKOL_CONS:
                if (ast->cons_cell.car) {
                    findFreeVariablesImpl(ast->cons_cell.car, current_scope, parameters, num_params, free_vars, bound_vars);
                }
                if (ast->cons_cell.cdr) {
                    findFreeVariablesImpl(ast->cons_cell.cdr, current_scope, parameters, num_params, free_vars, bound_vars);
                }
                break;
            default:
                break;
        }
    }

void EshkolLLVMCodeGen::findFreeVariables(const eshkol_ast_t* ast,
                          const std::unordered_map<std::string, Value*>& current_scope,
                          const eshkol_ast_t* parameters, uint64_t num_params,
                          std::vector<std::string>& free_vars) {
        std::unordered_set<std::string> bound_vars;
        findFreeVariablesImpl(ast, current_scope, parameters, num_params, free_vars, bound_vars);
    }

Value* EshkolLLVMCodeGen::codegenLambda(const eshkol_operations_t* op) {
        // The shared parameter ceiling, refused where the procedure is
        // written rather than where it is called.
        if (!checkProcedureParameterCount(op->lambda_op.num_params, nullptr)) {
            return nullptr;
        }
        // Taken first, so no lambda nested in this one inherits the group.
        std::string tail_self;
        std::vector<std::string> tail_group = binding_
            ? binding_->takeTailSiblings(tail_self)
            : std::vector<std::string>{};
        // Generate anonymous function for lambda expression
        static int lambda_counter = 0;
        // Use module prefix to prevent symbol collisions when linking with stdlib.o
        std::string lambda_name = module_prefix + "_lambda_" + std::to_string(lambda_counter++);
        eshkol_debug("codegenLambda called, creating %s, current_function=%s",
                lambda_name.c_str(), current_function ? current_function->getName().str().c_str() : "null");

        // Find free variables in the lambda body
        std::vector<std::string> free_vars;
        findFreeVariables(op->lambda_op.body, symbol_table, op->lambda_op.parameters, op->lambda_op.num_params, free_vars);

        // VARIADIC FIX: Remove rest_param from free_vars if present (it's a parameter, not free)
        if (op->lambda_op.is_variadic && op->lambda_op.rest_param) {
            std::string rest_param_name = op->lambda_op.rest_param;
            auto it = std::find(free_vars.begin(), free_vars.end(), rest_param_name);
            if (it != free_vars.end()) {
                free_vars.erase(it);
                eshkol_debug("Removed rest param '%s' from free variables", rest_param_name.c_str());
            }
        }

        auto is_lambda_param = [&](const std::string& name) -> bool {
            if (op->lambda_op.parameters) {
                for (uint64_t i = 0; i < op->lambda_op.num_params; i++) {
                    if (op->lambda_op.parameters[i].type == ESHKOL_VAR &&
                        op->lambda_op.parameters[i].variable.id &&
                        name == op->lambda_op.parameters[i].variable.id) {
                        return true;
                    }
                }
            }
            return op->lambda_op.is_variadic && op->lambda_op.rest_param &&
                   name == op->lambda_op.rest_param;
        };

        for (const auto& entry : symbol_table) {
            if (!entry.second || isa<Function>(entry.second) || is_lambda_param(entry.first)) {
                continue;
            }
            AllocaInst* alloca = dyn_cast<AllocaInst>(entry.second);
            if (!alloca) {
                continue;
            }
            std::string storage_name = alloca->getName().str();
            bool is_local_letrec_cell =
                storage_name.find("_letrec") != std::string::npos;
            if (is_local_letrec_cell &&
                astReferencesVar(op->lambda_op.body, entry.first) &&
                std::find(free_vars.begin(), free_vars.end(), entry.first) == free_vars.end()) {
                free_vars.push_back(entry.first);
                eshkol_debug("Lambda %s added referenced local letrec cell capture: %s",
                             lambda_name.c_str(), entry.first.c_str());
            }
        }

        // REPL HOT RELOAD: top-level user-defined functions and variables are
        // NOT captured by closures. They are looked up dynamically through the
        // host-owned slot at every call site (see __repl_fwd_<name> for
        // functions, @<name> external for variables). Capturing them would
        // freeze the value at closure-creation time, which violates R7RS
        // section 4.1.4: "the saved environment is used to determine the
        // values of any free occurrences of variables in the lambda
        // expression" — and that environment is the *current* top-level
        // bindings, not a snapshot.
        filterReplTopLevelCaptures(free_vars);

        eshkol_debug("Lambda %s found %zu free variables", lambda_name.c_str(), free_vars.size());
        for (const std::string& var : free_vars) {
            eshkol_debug("  Free variable: %s", var.c_str());
        }
        
        // ===== PHASE 1: STORE CAPTURED VALUES IN GLOBAL VARIABLES =====
        // ARCHITECTURE: Captures are stored in GlobalVariable at lambda creation time.
        // This allows closures to persist values across function boundaries and avoids
        // cross-function Value* references which cause LLVM verification errors.
        
        // REPL MODE: Store capture names for gradient lookup
        if (eshkol::llvm_codegen_detail::replModeEnabled() && !free_vars.empty()) {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            eshkol::llvm_codegen_detail::replLambdaCaptures()[lambda_name] = free_vars;
        }

        auto capturePointerTagFromCurrentFunction = [&](const std::string& name) -> Value* {
            Function* current_func = builder->GetInsertBlock()
                ? builder->GetInsertBlock()->getParent()
                : nullptr;
            if (!current_func) {
                return nullptr;
            }

            const std::string named_let_capture_name = name + "_cap";
            for (auto& arg : current_func->args()) {
                if (arg.getName() == named_let_capture_name && arg.getType()->isPointerTy()) {
                    Value* ptr_int = builder->CreatePtrToInt(&arg, int64_type);
                    return packInt64ToTaggedValue(ptr_int, true);
                }
            }

            const std::string closure_capture_name = "captured_" + name;
            for (auto& arg : current_func->args()) {
                if (arg.getName() == closure_capture_name && arg.getType()->isPointerTy()) {
                    return builder->CreateLoad(tagged_value_type, &arg, name + "_capture_ptr_tag");
                }
            }

            return nullptr;
        };

        auto staleInstructionCaptureTag = [&](Value* value, const std::string& name) -> Value* {
            Instruction* inst = dyn_cast_or_null<Instruction>(value);
            Function* current_func = builder->GetInsertBlock()
                ? builder->GetInsertBlock()->getParent()
                : nullptr;
            if (!inst || !current_func || inst->getFunction() == current_func) {
                return nullptr;
            }
            Value* capture_tag = capturePointerTagFromCurrentFunction(name);
            if (capture_tag) {
                eshkol_debug("Lambda %s: forwarding stale capture pointer for %s",
                             lambda_name.c_str(), name.c_str());
            }
            return capture_tag;
        };

        for (const std::string& var_name : free_vars) {
            Value* var_value = nullptr;
            Value* captured_val = nullptr;

            // Try local symbol table first, then global symbol table
            auto var_it = symbol_table.find(var_name);
            if (var_it != symbol_table.end() && var_it->second) {
                var_value = var_it->second;
            } else {
                // GLOBAL CAPTURE FIX: Also check global_symbol_table for global variables
                auto global_it = global_symbol_table.find(var_name);
                if (global_it != global_symbol_table.end() && global_it->second) {
                    var_value = global_it->second;
                    eshkol_debug("Capturing global variable: %s", var_name.c_str());
                }
            }

            if (var_value) {
                // Load actual value from storage location
                captured_val = var_value;
                if (Value* stale_tag = staleInstructionCaptureTag(var_value, var_name)) {
                    captured_val = stale_tag;
                } else if (isa<AllocaInst>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<AllocaInst>(var_value)->getAllocatedType(), var_value);
                } else if (isa<GlobalVariable>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<GlobalVariable>(var_value)->getValueType(), var_value);
                } else if (isa<CallInst>(var_value) && var_value->getType()->isPointerTy()) {
                    // ARENA CAPTURE FIX: Handle arena-allocated storage (CallInst from arena_allocate)
                    // When a variable has been moved to arena storage by a previous lambda creation,
                    // symbol_table points to the CallInst result (a pointer). We need to load from it.
                    captured_val = builder->CreateLoad(tagged_value_type, var_value, var_name + "_arena_load");
                    eshkol_debug("Loading capture %s from arena storage", var_name.c_str());
                } else if (isa<Argument>(var_value)) {
                    // NESTED FUNCTION FIX: Check if the Argument belongs to the current function
                    Argument* arg = cast<Argument>(var_value);
                    Function* arg_parent = arg->getParent();
                    Function* current_func = builder->GetInsertBlock()->getParent();

                    if (arg_parent != current_func) {
                        // The Argument is from a different function (e.g., grandparent function)
                        // We need to find it in our function's capture parameters
                        bool found_in_captures = false;
                        for (auto& curr_arg : current_func->args()) {
                            std::string arg_name = curr_arg.getName().str();
                            if (arg_name == "captured_" + var_name) {
                                // Found the capture parameter in current function
                                if (curr_arg.getType()->isPointerTy()) {
                                    captured_val = builder->CreateLoad(tagged_value_type, &curr_arg);
                                } else {
                                    captured_val = &curr_arg;
                                }
                                found_in_captures = true;
                                eshkol_debug("Using current function's capture for %s (instead of outer arg)", var_name.c_str());
                                break;
                            }
                        }
                        if (!found_in_captures) {
                            // Check GlobalVariable captures
                            std::string capture_key = current_func->getName().str() + "_capture_" + var_name;
                            auto cap_it = global_symbol_table.find(capture_key);
                            if (cap_it != global_symbol_table.end() && isa<GlobalVariable>(cap_it->second)) {
                                captured_val = builder->CreateLoad(tagged_value_type, cap_it->second);
                                eshkol_debug("Using GlobalVariable capture for %s", var_name.c_str());
                            } else {
                                eshkol_warn("Cannot capture %s from outer function - not found in current function", var_name.c_str());
                                captured_val = nullptr;
                            }
                        }
                    } else if (var_value->getType()->isPointerTy()) {
                        // This is a pointer to a captured variable
                        captured_val = builder->CreateLoad(tagged_value_type, var_value);
                    } else {
                        // Function parameters are already loaded
                        captured_val = var_value;
                        eshkol_debug("Capturing function parameter: %s", var_name.c_str());
                    }
                }
            }
            // REPL MODE: Check REPL registry for cross-module captures
            else if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());

                // First check if it's a lambda function
                auto func_it = eshkol::llvm_codegen_detail::replFunctionAddresses().find(var_name);
                if (func_it == eshkol::llvm_codegen_detail::replFunctionAddresses().end()) {
                    func_it = eshkol::llvm_codegen_detail::replFunctionAddresses().find(var_name + "_func");
                }

                if (func_it != eshkol::llvm_codegen_detail::replFunctionAddresses().end()) {
                    // Capture is a lambda function - store function pointer as tagged value
                    uint64_t func_addr = func_it->second;
                    captured_val = packInt64ToTaggedValue(
                        ConstantInt::get(int64_type, func_addr), true);
                } else {
                    // Check if it's a regular variable
                    auto sym_it = eshkol::llvm_codegen_detail::replSymbolAddresses().find(var_name);
                    if (sym_it != eshkol::llvm_codegen_detail::replSymbolAddresses().end()) {
                        // Create external declaration for the global
                        std::string storage_name = eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked(var_name);
                        GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                        if (!global_var) {
                            global_var = new GlobalVariable(
                                *module,
                                tagged_value_type,
                                false,
                                GlobalValue::ExternalLinkage,
                                nullptr,  // external - no initializer
                                storage_name
                            );
                        }
                        // Load the captured value
                        captured_val = builder->CreateLoad(tagged_value_type, global_var);
                    }
                }
            }

            if (!captured_val) {
                continue;  // Skip this capture
            }

            // Ensure value is tagged_value
            if (captured_val->getType() != tagged_value_type) {
                if (captured_val->getType()->isIntegerTy(64)) {
                    captured_val = packInt64ToTaggedValue(captured_val, true);
                } else if (captured_val->getType()->isDoubleTy()) {
                    captured_val = packDoubleToTaggedValue(captured_val);
                } else if (isa<Function>(captured_val)) {
                    Value* func_addr = builder->CreatePtrToInt(captured_val, int64_type);
                    captured_val = packInt64ToTaggedValue(func_addr, true);
                } else {
                    TypedValue tv = detectValueType(captured_val);
                    captured_val = typedValueToTaggedValue(tv);
                }
            }

            // CLOSURE FIX: Don't create GlobalVariables for captures in Phase 1.
            // All captures are stored in the closure environment (created in the
            // closure allocation code below). This ensures:
            // 1. Each closure instance has its own captured values
            // 2. Recursive functions work correctly (no value overwriting)
            // 3. Higher-order functions work correctly
            //
            // The lambda body will access captures via capture parameters that
            // point to slots in the closure environment. set! inside the lambda
            // will modify those slots, allowing mutations to persist across calls.
            //
            // Note: This means the outer scope won't see set! mutations made inside
            // the lambda (the outer scope uses its original alloca). This is a
            // trade-off to make recursive functions and higher-order functions work.

        }
        
        // ===== END PHASE 1 =====

        // Create polymorphic function type - all parameters and return type are tagged_value
        // CLOSURE FIX: Include captures as additional parameters after declared params.
        // The body takes one pointer per capture for any count; a closure
        // with more captures than a call passes slot addresses for is entered
        // through closureEntryPoint.
        // VARIADIC FIX: For variadic lambdas, add an extra parameter for the rest list
        std::vector<Type*> param_types;
        for (uint64_t i = 0; i < op->lambda_op.num_params; i++) {
            param_types.push_back(tagged_value_type);
        }
        // For variadic lambdas, add a parameter for the rest list
        bool is_variadic = op->lambda_op.is_variadic && op->lambda_op.rest_param;
        if (is_variadic) {
            param_types.push_back(tagged_value_type);  // rest parameter (list of remaining args)
            eshkol_debug("Lambda %s is variadic with rest param: %s",
                        lambda_name.c_str(), op->lambda_op.rest_param);
        }
        // The body takes one pointer parameter per captured variable, whatever
        // their number, so every capture is an ordinary argument inside it.
        // The closure object's entry point is chosen where the closure is
        // allocated (closureEntryPoint).
        for (size_t i = 0; i < free_vars.size(); i++) {
            param_types.push_back(PointerType::getUnqual(*context));
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type, // return tagged_value
            param_types,
            false // not varargs - we handle variadics by passing a list
        );

        Function* lambda_func = Function::Create(
            func_type,
            Function::ExternalLinkage, // Use external linkage so it can be called
            lambda_name,
            module.get()
        );

        // Set parameter names
        auto arg_it = lambda_func->arg_begin();

        // Set names for declared parameters
        if (op->lambda_op.parameters) {
            for (uint64_t i = 0; i < op->lambda_op.num_params && arg_it != lambda_func->arg_end(); ++i, ++arg_it) {
                if (op->lambda_op.parameters[i].type == ESHKOL_VAR &&
                    op->lambda_op.parameters[i].variable.id) {
                    arg_it->setName(op->lambda_op.parameters[i].variable.id);
                }
            }
        }
        // Set name for rest parameter (variadic)
        if (is_variadic && arg_it != lambda_func->arg_end()) {
            arg_it->setName(op->lambda_op.rest_param);
            ++arg_it;
        }
        // Set names for capture parameters
        for (const std::string& var_name : free_vars) {
            if (arg_it != lambda_func->arg_end()) {
                arg_it->setName("captured_" + var_name);
                ++arg_it;
            }
        }

        // DWARF DEBUG INFO: Attach DISubprogram to lambda for source-level debugging
        if (emit_debug_info_ && di_builder_ && di_file_) {
            SmallVector<Metadata*, 8> di_param_types;
            di_param_types.push_back(nullptr); // Return type
            for (uint64_t i = 0; i < op->lambda_op.num_params; ++i) {
                di_param_types.push_back(nullptr);
            }
            DISubroutineType* di_func_type = di_builder_->createSubroutineType(
                di_builder_->getOrCreateTypeArray(di_param_types));

            unsigned line_no = op->lambda_op.body ? op->lambda_op.body->line : 0;
            if (line_no == 0) line_no = 1;
            DISubprogram* di_sp = di_builder_->createFunction(
                di_file_,
                lambda_name,
                lambda_func->getName(),
                di_file_,
                line_no,
                di_func_type,
                line_no,
                DINode::FlagPrototyped,
                DISubprogram::SPFlagDefinition | DISubprogram::SPFlagLocalToUnit);

            lambda_func->setSubprogram(di_sp);
            eshkol_debug("Attached DISubprogram to lambda %s at line %u", lambda_name.c_str(), line_no);
        }

        // Create basic block for lambda body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", lambda_func);
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        DebugLoc old_debug_loc = builder->getCurrentDebugLocation();

        builder->SetInsertPoint(entry);
        // Anchor into the lambda before any of its entry scaffolding is emitted;
        // otherwise the recursion-depth call below is scoped to the *enclosing*
        // function's subprogram. Restored together with old_point at the end.
        anchorDebugLocationToCurrentFunction();

        // ESH-0101: the frame counter below enforces the documented
        // ESHKOL_MAX_STACK ceiling; this enforces the one the hardware cares
        // about. A lambda whose frames are large can exhaust the native stack
        // long before 100000 of them exist.
        emitStackGuardCheck();

        // STACK OVERFLOW PROTECTION: Check recursion depth at function entry
        {
            Function* check_depth_func = module->getFunction("eshkol_check_recursion_depth");
            if (!check_depth_func) {
                FunctionType* check_type = FunctionType::get(size_type, {}, false);
                check_depth_func = Function::Create(check_type, Function::ExternalLinkage,
                    "eshkol_check_recursion_depth", module.get());
            }
            builder->CreateCall(check_depth_func, {});
        }

        // Set current function and save previous state
        Function* prev_function = current_function;
        current_function = lambda_func;
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;

        // GLOBAL ARENA FIX: No per-lambda arena initialization needed
        // All lambdas share the global arena initialized in main
        
        // Add declared parameters to symbol table
        arg_it = lambda_func->arg_begin();
        if (op->lambda_op.parameters) {
            for (uint64_t i = 0; i < op->lambda_op.num_params && arg_it != lambda_func->arg_end(); ++i, ++arg_it) {
                if (op->lambda_op.parameters[i].type == ESHKOL_VAR &&
                    op->lambda_op.parameters[i].variable.id) {
                    symbol_table[op->lambda_op.parameters[i].variable.id] = &(*arg_it);
                }
            }
        }

        // VARIADIC FIX: Add rest parameter to symbol table
        if (is_variadic && arg_it != lambda_func->arg_end()) {
            symbol_table[op->lambda_op.rest_param] = &(*arg_it);
            eshkol_debug("Lambda uses rest parameter: %s", op->lambda_op.rest_param);
            ++arg_it;
        }

        // MUTABLE CAPTURE FIX: Handle captured variables from closure environment
        // For let-bound variables (allocas), the closure env contains a POINTER to the
        // original alloca (packed as int64). We unpack it and use it directly, so both
        // the lambda and the outer scope access the same storage.
        // For other captures (function params, globals), the closure env contains the
        // VALUE directly, and we use the closure env slot for storage.
        // IMPORTANT: TCO allocas (named *_tco) are function parameters, not let-bound.
        // They get new stack frames on each call, so we can't use pointer-passing for them.
        std::vector<Value*> capture_args;
        capture_args.reserve(free_vars.size());
        for (size_t i = 0; i < free_vars.size() && arg_it != lambda_func->arg_end(); ++i, ++arg_it)
            capture_args.push_back(&(*arg_it));
        for (size_t capture_index = 0; capture_index < free_vars.size(); ++capture_index) {
            const std::string& var_name = free_vars[capture_index];
            if (capture_index < capture_args.size()) {
                Value* capture_arg = capture_args[capture_index];
                // Check if the outer scope had an alloca for this variable
                // We detect this by checking prev_symbols
                auto outer_it = prev_symbols.find(var_name);
                bool was_alloca_capture = false;
                if (outer_it != prev_symbols.end() && outer_it->second) {
                    if (isa<AllocaInst>(outer_it->second)) {
                        // Check if this is a TCO alloca (function parameter) - these should NOT use pointer-passing
                        AllocaInst* alloca = cast<AllocaInst>(outer_it->second);
                        std::string alloca_name = alloca->getName().str();
                        // TCO allocas end with "_tco" - treat them like regular parameters
                        if (alloca_name.length() < 4 || alloca_name.substr(alloca_name.length() - 4) != "_tco") {
                            was_alloca_capture = true;
                        }
                    } else if (isa<IntToPtrInst>(outer_it->second)) {
                        // NESTED MUTABLE CAPTURE: IntToPtrInst means the outer scope is itself
                        // a lambda that captured a mutable variable via pointer-passing.
                        // We need to continue the pointer-passing chain.
                        was_alloca_capture = true;
                        eshkol_debug("Nested mutable capture detected for %s (outer is IntToPtrInst)", var_name.c_str());
                    } else if (isa<CallInst>(outer_it->second) && outer_it->second->getType()->isPointerTy()) {
                        // ARENA CAPTURE FIX: CallInst pointer means the outer scope moved this
                        // variable to arena storage when a previous lambda captured it.
                        // The closure contains a pointer to this arena storage (packed as int64).
                        // We need to unpack and use it to continue the pointer-passing chain.
                        was_alloca_capture = true;
                        eshkol_debug("Arena storage capture detected for %s (outer is CallInst)", var_name.c_str());
                    } else if (isa<GlobalVariable>(outer_it->second)) {
                        // GlobalVariable: closure contains pointer (packed as int64)
                        was_alloca_capture = true;
                        eshkol_debug("GlobalVariable capture detected for %s", var_name.c_str());
                    } else if (shared_named_let_cells_.count(outer_it->second) &&
                               isa<Argument>(outer_it->second) &&
                               outer_it->second->getType()->isPointerTy()) {
                        // CLOSURE-OVER-NAMED-LET-LOOPVAR FIX: outer scope is the
                        // named-let loop function, and this var is the pointer-typed
                        // `<fv>_cap` Argument that codegenNamedLet arena-moved (it is
                        // set!-mutated in the loop body). The capture-creation side
                        // pointer-passes it (ptrtoint into the env slot), so the body
                        // must dereference: unpack the env slot's int64 back to a
                        // pointer and store/load through it, sharing the arena storage.
                        was_alloca_capture = true;
                        eshkol_debug("Named-let loopvar pointer capture detected for %s", var_name.c_str());
                    }
                }

                if (was_alloca_capture) {
                    // The capture argument contains a pointer to the outer scope's alloca
                    // (packed as int64 in tagged_value). Unpack and use directly.
                    // This allows set! to modify the original alloca.
                    Value* tagged_ptr = capture_arg;
                    if (tagged_ptr->getType()->isPointerTy()) {
                        tagged_ptr = builder->CreateLoad(tagged_value_type, tagged_ptr, "load_cap");
                    }
                    Value* ptr_int = unpackInt64FromTaggedValue(tagged_ptr);
                    Value* alloca_ptr = builder->CreateIntToPtr(ptr_int, PointerType::getUnqual(*context), var_name + "_ptr");
                    symbol_table[var_name] = alloca_ptr;
                    eshkol_debug("Lambda using alloca pointer for mutable capture %s", var_name.c_str());
                } else {
                    // Non-alloca capture - use the closure env slot directly
                    symbol_table[var_name] = capture_arg;
                    eshkol_debug("Lambda using closure env pointer for capture %s", var_name.c_str());
                }

                // Preserve the static-callee fact through this capture only
                // when the outer alias was owned by the outer binding's
                // storage. The nested LLVM argument or IntToPtr capture
                // instruction is a new IR value for the same lexical cell;
                // recording that representation keeps scoped AD/map/apply
                // resolution exact while still rejecting sibling shadows.
                auto source_storage = prev_symbols.find(var_name);
                auto captured_storage = symbol_table.find(var_name);
                if (source_storage != prev_symbols.end() &&
                    captured_storage != symbol_table.end()) {
                    eshkol::inheritStaticCalleeCapture(
                        &symbol_table, &global_symbol_table, prev_function,
                        lambda_func, var_name, source_storage->second,
                        captured_storage->second);
                }
            } else {
                eshkol_warn("Missing capture parameter for %s", var_name.c_str());
            }
        }

        // TCO SETUP: Determine whether to use TCO for this lambda
        // Key insight: When letrec sets up TCO for a lambda (in binding_codegen.cpp):
        //   - binding_->getTCOContext().enabled = true
        //   - binding_->getTCOContext().loop_header = nullptr (not yet created)
        // When we're INSIDE a function that has TCO active (generating nested lambdas):
        //   - binding_->getTCOContext().enabled = true
        //   - binding_->getTCOContext().loop_header != nullptr (already created for outer function)
        //
        // So: Use TCO if enabled AND loop_header is null (this is the primary lambda)
        //     Save/clear/restore if loop_header is already set (nested lambda inside TCO function)
        eshkol::BindingCodegen::TailCallContext saved_tco_context;
        bool had_tco_active = binding_ && binding_->getTCOContext().enabled;
        bool is_nested_in_tco_func = had_tco_active && binding_->getTCOContext().loop_header != nullptr;

        // LE-23 OWNERSHIP CLAIM. letrec/letrec* publish the recursive binding's
        // NAME into the TCO context before its lambda exists (the lambda is what
        // codegen is about to create), so the context cannot record the owning
        // LLVM function up front the way codegenNamedLet and the define path do.
        // The binding's own lambda is always the first lambda emitted under that
        // freshly published, still-unclaimed context, so it claims ownership
        // here. Every lambda nested inside the body then finds the context
        // already owned by someone else and leaves it alone -- which is what
        // stops `(for-each (lambda (x) (dfs ...)) lst)` inside `dfs` from
        // compiling `(dfs ...)` into a call to the for-each lambda itself.
        if (binding_ && !is_nested_in_tco_func) {
            auto& claim_ctx = binding_->getTCOContext();
            if (!claim_ctx.func_name.empty() && claim_ctx.owner_function == nullptr) {
                claim_ctx.owner_function = lambda_func;
                eshkol_debug("TCO: lambda %s claims recursive binding '%s'",
                             lambda_name.c_str(), claim_ctx.func_name.c_str());
            }
        }

        if (is_nested_in_tco_func) {
            // Nested lambda inside a TCO function - save/clear/restore to prevent interference
            saved_tco_context = binding_->getTCOContext();
            binding_->getTCOContext().enabled = false;
            binding_->getTCOContext().loop_header = nullptr;
            eshkol_debug("TCO: Saving and clearing TCO context while generating nested lambda %s", lambda_name.c_str());
        }

        // Use TCO if letrec set it up for THIS lambda (enabled=true, loop_header=null)
        bool use_binding_tco = had_tco_active && !is_nested_in_tco_func;
        BasicBlock* tco_loop_bb = nullptr;
        Value* lambda_guard_replay_mark = nullptr;  // SW-58

        if (use_binding_tco) {
            auto& tco_ctx = binding_->getTCOContext();
            eshkol_debug("TCO: Setting up loop structure for lambda (binding func=%s)", tco_ctx.func_name.c_str());

            // Convert parameters from Argument* to AllocaInst* for mutability
            tco_ctx.param_allocas.clear();
            tco_ctx.param_names.clear();

            // Re-iterate through parameters, create allocas, and update symbol table
            arg_it = lambda_func->arg_begin();
            if (op->lambda_op.parameters) {
                for (uint64_t i = 0; i < op->lambda_op.num_params && arg_it != lambda_func->arg_end(); ++i, ++arg_it) {
                    if (op->lambda_op.parameters[i].type == ESHKOL_VAR &&
                        op->lambda_op.parameters[i].variable.id) {
                        std::string param_name = op->lambda_op.parameters[i].variable.id;

                        Value* param_alloca = nullptr;
                        if (astHasEscapingCallCC(op->lambda_op.body)) {
                            param_alloca = builder->CreateCall(
                                getArenaAllocateFunc(), {getArenaPtr(), sizeConst(16)},
                                param_name + "_tco_cell");
                        } else {
                            param_alloca = builder->CreateAlloca(
                                tagged_value_type, nullptr, param_name + "_tco");
                        }

                        // Store initial argument value
                        builder->CreateStore(&(*arg_it), param_alloca);

                        tco_ctx.param_allocas.push_back(param_alloca);
                        tco_ctx.param_names.push_back(param_name);
                        symbol_table[param_name] = param_alloca;  // Override with alloca
                    }
                }
            }

            // SW-58: decide this loop's guard lowering and take the
            // handler-chain mark in the setup block, before the header.
            setupGuardReplayForLoop(tco_ctx, op->lambda_op.body,
                                    tco_ctx.func_name);
            lambda_guard_replay_mark = tco_ctx.guard_replay_mark;

            // Create loop header block for tail calls to jump to
            tco_loop_bb = BasicBlock::Create(*context, "tco_loop", lambda_func);
            tco_ctx.loop_header = tco_loop_bb;

            // Branch from entry to loop body
            builder->CreateBr(tco_loop_bb);
            builder->SetInsertPoint(tco_loop_bb);

            // ESH-0222: see TailCallContext::loop_stack_save /
            // open_guard_handlers (binding_codegen.h). This lambda's own
            // whole-struct save/restore of TailCallContext (above/below)
            // already keeps these fields correctly scoped across nested
            // TCO'd closures.
            {
                Function* stacksave_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::stacksave, {builder->getPtrTy()});
                tco_ctx.loop_stack_save = builder->CreateCall(stacksave_fn, {}, "tco_loop_sp");
            }
            tco_ctx.open_guard_handlers = 0;
        }

        // ASSIGNMENT CONVERSION (ESH-0074): box set!-mutated lambda parameters.
        // Same rationale as codegenFunctionDefinition: a lambda parameter that is
        // set!-mutated needs a mutable cell so set! works and so nested closures
        // capturing it share ONE cell. Skip when TCO already promoted params to
        // *_tco allocas (use_binding_tco re-binds params above).
        if (!use_binding_tco && op->lambda_op.body) {
            auto box_arg_it = lambda_func->arg_begin();
            if (op->lambda_op.parameters) {
                for (uint64_t i = 0; i < op->lambda_op.num_params && box_arg_it != lambda_func->arg_end(); ++i, ++box_arg_it) {
                    if (op->lambda_op.parameters[i].type == ESHKOL_VAR &&
                        op->lambda_op.parameters[i].variable.id) {
                        std::string pname = op->lambda_op.parameters[i].variable.id;
                        if (astSetsVar(op->lambda_op.body, pname)) {
                            Value* box = (astHasEscapingCallCC(op->lambda_op.body) ||
                                           astVarCapturedByNestedClosure(op->lambda_op.body, pname))
                                ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                                    {getArenaPtr(), sizeConst(16)}, pname + "_cell"))
                                : static_cast<Value*>(builder->CreateAlloca(
                                    tagged_value_type, nullptr, pname));
                            builder->CreateStore(&(*box_arg_it), box);
                            symbol_table[pname] = box;
                            eshkol_debug("Assignment conversion: boxed set!-mutated lambda param %s", pname.c_str());
                        }
                    }
                }
            }
            // ESH-0074b: same gap for a variadic LAMBDA's rest parameter. The rest
            // argument sits immediately after the fixed params and before the
            // capture parameters, which is exactly where box_arg_it now points.
            if (is_variadic && box_arg_it != lambda_func->arg_end() &&
                astSetsVar(op->lambda_op.body, op->lambda_op.rest_param)) {
                std::string pname = op->lambda_op.rest_param;
                Value* box = (astHasEscapingCallCC(op->lambda_op.body) ||
                                           astVarCapturedByNestedClosure(op->lambda_op.body, pname))
                    ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                        {getArenaPtr(), sizeConst(16)}, pname + "_rest_cell"))
                    : static_cast<Value*>(builder->CreateAlloca(
                        tagged_value_type, nullptr, pname));
                builder->CreateStore(&(*box_arg_it), box);
                symbol_table[pname] = box;
                eshkol_debug("Assignment conversion: boxed set!-mutated lambda rest param %s", pname.c_str());
            }
        }

        // Sibling calls in tail position become closure tail transfers.
        // The walker is the one the define path uses, so the tail rules
        // (guard, dynamic-wind, parameterize stay ordinary calls) are shared.
        auto prev_closure_tail_sites = std::move(closure_tail_sites_);
        closure_tail_sites_.clear();
        Function* prev_closure_tail_home = closure_tail_home_;
        const bool prev_closure_tail_emitted = closure_tail_emitted_;
        closure_tail_home_ = nullptr;
        closure_tail_emitted_ = false;
        if (!tail_group.empty() && op->lambda_op.body && !freestanding_codegen_) {
            auto saved_mutual_sites = std::move(mutual_tail_call_sites_);
            mutual_tail_call_sites_.clear();
            collectMutualTailCallSites(op->lambda_op.body, op->lambda_op.body, tail_self);
            for (const eshkol_operations_t* site : mutual_tail_call_sites_) {
                const eshkol_ast_t* callee = site->call_op.func;
                if (!callee || callee->type != ESHKOL_VAR || !callee->variable.id) continue;
                const std::string name = callee->variable.id;
                if (name == tail_self) continue;
                if (std::find(tail_group.begin(), tail_group.end(), name) != tail_group.end()) {
                    closure_tail_sites_.insert(site);
                }
            }
            mutual_tail_call_sites_ = std::move(saved_mutual_sites);
            if (!closure_tail_sites_.empty()) closure_tail_home_ = lambda_func;
        }

        // Generate lambda body
        Value* body_result = nullptr;
        if (op->lambda_op.body) {
            body_result = codegenAST(op->lambda_op.body);
        }
        const bool lambda_needs_tail_driver = closure_tail_emitted_;
        closure_tail_sites_ = std::move(prev_closure_tail_sites);
        closure_tail_home_ = prev_closure_tail_home;
        closure_tail_emitted_ = prev_closure_tail_emitted;

        // Helper: get or declare eshkol_decrement_recursion_depth
        auto getDecrDepthFunc = [&]() -> Function* {
            Function* f = module->getFunction("eshkol_decrement_recursion_depth");
            if (!f) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(), {}, false);
                f = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_decrement_recursion_depth", module.get());
            }
            return f;
        };

        // Handle return based on TCO mode
        if (use_binding_tco) {
            // TCO mode: current block might be terminated by a tail call jump
            BasicBlock* current_bb = builder->GetInsertBlock();
            if (!eshkol::llvm_compat::terminatorOrNull(current_bb)) {
                // Retire guard frames left standing by loop back edges.
                emitGuardReplayUnwindAt(lambda_guard_replay_mark);
                // Decrement recursion depth before return
                builder->CreateCall(getDecrDepthFunc(), {});
                // Body didn't end with tail call, needs a return
                if (body_result) {
                    if (body_result->getType() == tagged_value_type) {
                        builder->CreateRet(body_result);
                    } else {
                        TypedValue typed = detectValueType(body_result);
                        Value* tagged = typedValueToTaggedValue(typed);
                        builder->CreateRet(tagged);
                    }
                } else {
                    builder->CreateRet(packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true));
                }
            }
            // Clear TCO context after lambda generation
            binding_->getTCOContext().loop_header = nullptr;
        } else {
            // Non-TCO: normal return handling
            // Check if body already terminated (e.g., raise/error emits unreachable)
            BasicBlock* current_bb = builder->GetInsertBlock();
            if (!eshkol::llvm_compat::terminatorOrNull(current_bb)) {
                // Decrement recursion depth before return
                builder->CreateCall(getDecrDepthFunc(), {});
                if (body_result) {
                    if (body_result->getType() == tagged_value_type) {
                        builder->CreateRet(body_result);
                    } else {
                        TypedValue typed = detectValueType(body_result);
                        Value* tagged = typedValueToTaggedValue(typed);
                        builder->CreateRet(tagged);
                    }
                } else {
                    Value* null_tagged = packInt64ToTaggedValue(
                        ConstantInt::get(int64_type, 0), true);
                    builder->CreateRet(null_tagged);
                }
            }
        }
        
        // A lambda that queued a closure tail transfer gets a driver.
        if (lambda_needs_tail_driver) {
            splitFunctionForTailDriver(lambda_func);
        }

        // Restore previous state
        symbol_table = prev_symbols;
        current_function = prev_function;

        // TCO RESTORE: Restore the saved TCO context if we cleared it (for nested lambdas)
        if (is_nested_in_tco_func) {
            binding_->getTCOContext() = saved_tco_context;
            eshkol_debug("TCO: Restored TCO context after nested lambda %s", lambda_name.c_str());
        }

        // Add lambda function to function table so it can be called
        registerContextFunction(lambda_name, lambda_func);
        
        // CRITICAL FIX: Also add to global_symbol_table immediately for gradient/jacobian resolution
        // This allows autodiff operators to find lambdas WITHOUT changing evaluation order
        global_symbol_table[lambda_name] = lambda_func;
        eshkol_debug("Added lambda %s to global_symbol_table for autodiff resolution", lambda_name.c_str());
        
        // OPTION 3: Store lambda metadata for deferred S-expression generation
        // S-expressions will be generated in createMainWrapper() after all lambdas are compiled
        // This prevents basic block corruption from generating IR during lambda compilation.
        // Skipped for standalone wasm objects (no hosted homoiconic registry, and
        // the ptrtoint registration in main() would pin functions against the
        // wasm dead-strip); the memoization map below is kept unconditionally.
        if (!wasm_codegen_) {
            eshkol::llvm_codegen_detail::pendingLambdaSExprs().push_back({op, lambda_name});
        }
        eshkol::llvm_codegen_detail::lambdaAstToName()[op] = lambda_name;  // MEMOIZATION FIX

        // Track last generated lambda name for codegenList to use
        eshkol::llvm_codegen_detail::lastGeneratedLambdaName() = lambda_name;

        // ESH-0078: record the lambda's source body AST keyed by its LLVM
        // function name, so an AD operator applied to this lambda by name — e.g.
        // (define L (lambda ...)) (gradient L x), whose func_ptr name is the
        // generated lambda name — runs the same source-level tensor-flow
        // analysis inline lambdas get, instead of the coarse IR substring scan
        // that scalar arithmetic's tensor-dispatch helpers falsely trip.
        if (op->lambda_op.body) {
            function_body_ast[lambda_name] = op->lambda_op.body;
        }

        // CLOSURE FIX: Register lambda's captures so we can detect closures later
        if (!free_vars.empty()) {
            nested_function_captures[lambda_name] = free_vars;
            eshkol_debug("Registered %zu captures for lambda %s", free_vars.size(), lambda_name.c_str());
        }

        // VARIADIC FIX: Register variadic function info for call-site handling
        if (is_variadic) {
            variadic_function_info[lambda_name] = std::make_pair(op->lambda_op.num_params, true);
            // REPL MODE: Also register in global REPL context for cross-evaluation calls
            if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                eshkol_repl_register_variadic_function(lambda_name.c_str(), op->lambda_op.num_params, true);
            }
            eshkol_debug("Registered variadic function %s with %llu fixed params",
                        lambda_name.c_str(), (unsigned long long)op->lambda_op.num_params);
        }

        // FUNCTION-AS-VALUE FIX: Record arity for closure wrapping when lambda is used as value
        function_arity_table[lambda_name] = op->lambda_op.num_params;

        // HOMOICONIC FIX: Map lambda function to its S-expression global name
        // This allows codegenList to find the correct S-expression for inline lambdas
        eshkol::llvm_codegen_detail::lambdaSExprMap()[lambda_func] = lambda_name;

        // HOMOICONIC FIX: Create S-expression global variable IMMEDIATELY so detectValueType can find it
        std::string sexpr_key = lambda_name + "_sexpr";
        GlobalVariable* sexpr_global = module->getNamedGlobal(sexpr_key);
        if (!sexpr_global) {
            sexpr_global = new GlobalVariable(
                *module, int64_type, false,
                eshkol::llvm_codegen_detail::sexprGlobalLinkage(library_mode),
                ConstantInt::get(int64_type, 0),
                sexpr_key
            );
            global_symbol_table[sexpr_key] = sexpr_global;
            eshkol_debug("Pre-created S-expression global %s for lambda", sexpr_key.c_str());
        }

        eshkol_debug("Generated lambda function: %s with %llu parameters + %zu captured",
                    lambda_name.c_str(), (unsigned long long)op->lambda_op.num_params, free_vars.size());

        builder->restoreIP(old_point);
        // The insertion point is back in the enclosing function, so the lambda's
        // debug location must go with it -- the caller emits closure-allocation
        // instructions immediately after this point.
        builder->SetCurrentDebugLocation(old_debug_loc);
        anchorDebugLocationToCurrentFunction();

        // NOTE: Inline S-expression generation for lambdas inside functions was disabled
        // because codegenLambdaToSExpr creates branching control flow (via codegenTaggedArenaConsCellFromTaggedValue)
        // which terminates the current basic block and disrupts the outer function's code sequence.
        // S-expressions for nested lambdas will be generated at closure allocation time instead,
        // which happens after restoreIP but the disruption is acceptable at that point since
        // the lambda return value is the closure, not continuation of the outer body.
        eshkol_debug("Lambda function %s created, restored insertion point", lambda_name.c_str());

        // PRE-GENERATION FIX: Don't create closures during pre-generation phase
        // During __lambda_init__, captured variables haven't been initialized yet.
        // The closure will be created when the actual define is processed in main.
        bool is_pregeneration = current_function && current_function->getName() == "__lambda_init__";
        if (is_pregeneration) {
            eshkol_debug("Skipping closure creation during pre-generation for %s", lambda_name.c_str());
            // Return the function directly - closure will be created later
            return lambda_func;
        }

        // CLOSURE FIX: If there are captures, allocate a closure at runtime
        if (!free_vars.empty()) {
            // Get function pointer as intptr_t (i32 on wasm32, i64 on native)
            Function* closure_entry = closureEntryPoint(lambda_func, free_vars.size());
            Value* func_ptr = builder->CreatePtrToInt(closure_entry, intptr_type);

            // HOMOICONICITY FIX: Generate S-expression at closure creation time
            // We're past restoreIP so control flow disruption is acceptable - we'll end up
            // in the merge block and continue from there
            Value* sexpr_ptr = codegenLambdaToSExpr(op);

            // The display registry is keyed by the code address a closure
            // object stores. When that address is the body's entry function
            // rather than the body, the entry is registered under the same
            // source form, so a lookup by either address finds it.
            if (closure_entry != lambda_func && eshkol_lambda_registry_add_func) {
                builder->CreateCall(eshkol_lambda_registry_add_func,
                    {func_ptr, toIntPtr(sexpr_ptr),
                     builder->CreateGlobalString(lambda_name)});
            }

            // Store to global variable so display code can also find it
            std::string closure_sexpr_key = lambda_name + "_sexpr";
            GlobalVariable* closure_sexpr_global = module->getNamedGlobal(closure_sexpr_key);
            if (closure_sexpr_global) {
                builder->CreateStore(sexpr_ptr, closure_sexpr_global);
            }

            // Allocate closure: arena_allocate_closure(arena, func_ptr, packed_info, sexpr_ptr, return_type_info)
            // Pack variadic info into the num_captures field:
            //   - Bits 0-31:  num_captures
            //   - Bits 32-47: fixed_param_count
            //   - Bit 63:     is_variadic flag
            Value* arena_ptr = getArenaPtr();
            uint64_t packed_info = free_vars.size() & UINT64_C(0xFFFFFFFF);
            packed_info |= ((uint64_t)op->lambda_op.num_params & 0xFFFF) << 32;
            if (is_variadic) {
                packed_info |= (1ULL << 63);
            }
            Value* packed_captures = ConstantInt::get(int64_type, packed_info);

            // Compute return type info for closure metadata:
            //   - Bits 0-7:   return_type (CLOSURE_RETURN_*)
            //   - Bits 8-15:  input_arity (num_params)
            //   - Bits 16-47: hott_type_id
            uint8_t return_type_category = CLOSURE_RETURN_UNKNOWN;
            uint32_t hott_type_id = eshkol::hott::BuiltinTypes::Value.id;  // Default to Value (top type)
            if (op->lambda_op.return_type) {
                eshkol::hott::TypeId declared_type = resolveDeclaredHottTypeId(op->lambda_op.return_type);
                return_type_category = closureReturnCategoryForHottType(declared_type);
                hott_type_id = declared_type.id;
            }
            uint64_t return_type_info = ESHKOL_CLOSURE_RETURN_TYPE_INFO(
                return_type_category, op->lambda_op.num_params, hott_type_id);
            Value* return_type_val = intPtrConst(return_type_info);

            eshkol_debug("Closure %s: packed_info=0x%llx (captures=%zu, fixed_params=%llu, variadic=%d), return_type=%d",
                        lambda_name.c_str(), (unsigned long long)packed_info,
                        free_vars.size(), (unsigned long long)op->lambda_op.num_params, is_variadic ? 1 : 0,
                        return_type_category);
            // Use with_header allocator for consolidated CALLABLE type
            // Name is nullptr for anonymous lambdas - named closures get their name
            // set when processed through (define name ...)
            Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
            Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                     {arena_ptr, func_ptr, packed_captures, toIntPtr(sexpr_ptr), return_type_val, closure_name});
            ctx_->emitConstructorAllocationCheck(closure_ptr);

            // Store captured values into closure environment
            // The closure struct is: { uint64_t func_ptr, eshkol_closure_env_t* env }
            // The env struct is: { size_t num_captures, eshkol_tagged_value_t captures[] }

            // Get pointer to env (second field of closure, offset 8 bytes)
            Value* env_ptr_ptr = builder->CreateGEP(
                int8_type, closure_ptr,
                ConstantInt::get(int64_type, 8));
            Value* env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), env_ptr_ptr);

            // Store each captured value into the environment's captures array
            // captures are at offset sizeof(size_t) = 8 bytes from env start
            size_t capture_idx = 0;
            for (const std::string& var_name : free_vars) {
                // Get the captured value from the current scope
                Value* captured_val = nullptr;
                Value* var_value = nullptr;

                // Check prev_symbols (local scope) first, then global_symbol_table
                auto var_it = prev_symbols.find(var_name);
                if (var_it != prev_symbols.end() && var_it->second) {
                    var_value = var_it->second;
                } else {
                    // GLOBAL CAPTURE FIX: Also check global_symbol_table for global variables
                    auto global_it = global_symbol_table.find(var_name);
                    if (global_it != global_symbol_table.end() && global_it->second) {
                        var_value = global_it->second;
                        eshkol_debug("Storing global capture for closure: %s", var_name.c_str());
                    }
                }

                if (var_value) {
                    if (Value* stale_tag = staleInstructionCaptureTag(var_value, var_name)) {
                        captured_val = stale_tag;
                    } else {
                    // MUTABLE CAPTURE FIX: For let-bound variables (allocas), store a POINTER
                    // to the alloca in the closure environment instead of the VALUE.
                    // This ensures both the lambda and the outer scope access the same storage,
                    // making set! mutations visible to both.
                    // For other capture types (Arguments, GlobalVariables), store the value.
                    // IMPORTANT: TCO allocas (named *_tco) are function parameters, not let-bound.
                    // They get new stack frames on each call, so store the value, not pointer.
                    bool is_let_alloca = false;
                    if (isa<AllocaInst>(var_value)) {
                        AllocaInst* alloca = cast<AllocaInst>(var_value);
                        std::string alloca_name = alloca->getName().str();
                        // TCO allocas end with "_tco" - treat them like regular parameters
                        is_let_alloca = alloca_name.length() < 4 || alloca_name.substr(alloca_name.length() - 4) != "_tco";
                    }
                    if (is_let_alloca) {
                        // CLOSURE ESCAPE FIX: The stack alloca will be deallocated when
                        // the outer function returns, but the closure may outlive that.
                        // Solution: Replace the stack alloca in-place with arena (heap)
                        // storage immediately after stack_alloca in stack_alloca->getParent(),
                        // then rewrite all existing uses (initial store, prior loads, and
                        // any prior set! stores in branches/loops) to point at arena_storage
                        // before erasing stack_alloca.
                        //
                        // Inserting immediately after stack_alloca guarantees:
                        //   1. SSA dominance: arena_storage is defined at the exact program
                        //      point of stack_alloca, so it dominates every existing use
                        //      and every future use via symbol_table[var_name].
                        //   2. No lost mutations: every prior StoreInst (including initial
                        //      binding stores and conditional set! stores) and LoadInst now
                        //      operates directly on arena_storage instead of the abandoned
                        //      stack slot.
                        AllocaInst* stack_alloca = cast<AllocaInst>(var_value);
                        // Collect all existing writes to stack_alloca BEFORE mutating IR:
                        // both direct StoreInsts and out-param CallInsts (e.g. guard's
                        // eshkol_get_raised_value(e_alloca)).
                        SmallVector<StoreInst*, 8> prior_stores;
                        SmallVector<CallInst*, 4> prior_calls;
                        for (User* u : stack_alloca->users()) {
                            if (StoreInst* si = dyn_cast<StoreInst>(u)) {
                                if (si->getPointerOperand() == stack_alloca) {
                                    prior_stores.push_back(si);
                                }
                            } else if (CallInst* ci = dyn_cast<CallInst>(u)) {
                                prior_calls.push_back(ci);
                            }
                        }

                        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
                        BasicBlock* alloca_bb = stack_alloca->getParent();
                        Function* alloca_fn = alloca_bb->getParent();
                        bool has_write_in_alloca_bb = false;
                        for (StoreInst* si : prior_stores) {
                            if (si->getParent() == alloca_bb) {
                                has_write_in_alloca_bb = true;
                                break;
                            }
                        }
                        if (!has_write_in_alloca_bb) {
                            for (CallInst* ci : prior_calls) {
                                if (ci->getParent() == alloca_bb) {
                                    has_write_in_alloca_bb = true;
                                    break;
                                }
                            }
                        }
                        // If stack_alloca was hoisted to the function entry block (e.g.
                        // BindingCodegen::let inside a TCO loop) while all writes live in
                        // a later block, anchor arena_storage at the binding's earliest
                        // store (inside the loop body) rather than entry_block so each
                        // TCO iteration gets a fresh arena cell instead of overwriting
                        // closures captured by earlier iterations.
                        StoreInst* hoisted_init_store = nullptr;
                        if (alloca_fn && alloca_bb == &alloca_fn->getEntryBlock() &&
                            !has_write_in_alloca_bb && !prior_stores.empty()) {
                            hoisted_init_store = prior_stores.back();
                        }

                        if (hoisted_init_store) {
                            if (Instruction* next = hoisted_init_store->getNextNode()) {
                                builder->SetInsertPoint(next);
                            } else {
                                builder->SetInsertPoint(hoisted_init_store->getParent());
                            }
                        } else if (Instruction* next = stack_alloca->getNextNode()) {
                            builder->SetInsertPoint(next);
                        } else {
                            builder->SetInsertPoint(alloca_bb);
                        }

                        Value* arena_ptr = getArenaPtr();
                        Value* alloc_size = sizeConst(16);  // sizeof(eshkol_tagged_value_t)
                        Value* arena_storage = builder->CreateCall(
                            getArenaAllocateFunc(), {arena_ptr, alloc_size});

                        // Mirror every prior store and out-param call to stack_alloca into
                        // arena_storage so ALL control-flow paths — including sibling
                        // if/else branches and guard handlers — observe the exact live binding.
                        if (hoisted_init_store) {
                            builder->CreateStore(hoisted_init_store->getValueOperand(), arena_storage);
                        }
                        for (StoreInst* si : prior_stores) {
                            if (si == hoisted_init_store) continue;
                            if (Instruction* next = si->getNextNode()) {
                                builder->SetInsertPoint(next);
                            } else {
                                builder->SetInsertPoint(si->getParent());
                            }
                            builder->CreateStore(si->getValueOperand(), arena_storage);
                        }
                        for (CallInst* ci : prior_calls) {
                            if (Instruction* next = ci->getNextNode()) {
                                builder->SetInsertPoint(next);
                            } else {
                                builder->SetInsertPoint(ci->getParent());
                            }
                            Value* call_val = builder->CreateLoad(
                                tagged_value_type, stack_alloca, var_name + "_call_val");
                            builder->CreateStore(call_val, arena_storage);
                        }

                        builder->restoreIP(saved_ip);

                        symbol_table[var_name] = arena_storage;

                        // Store arena pointer as int64 in closure environment
                        Value* arena_ptr_int = builder->CreatePtrToInt(arena_storage, int64_type);
                        captured_val = packInt64ToTaggedValue(arena_ptr_int, true);

                        eshkol_debug("Closure escape fix: replaced stack alloca %s with arena storage", var_name.c_str());
                    } else if (isa<AllocaInst>(var_value)) {
                        // TCO alloca - load the value and capture it (not pointer)
                        captured_val = builder->CreateLoad(tagged_value_type, var_value, var_name + "_val");
                    } else if (isa<GlobalVariable>(var_value)) {
                        // GlobalVariable: store pointer so set! modifies the original
                        Value* global_ptr_int = builder->CreatePtrToInt(var_value, int64_type);
                        captured_val = packInt64ToTaggedValue(global_ptr_int, true);
                        eshkol_debug("Storing GlobalVariable pointer for capture: %s", var_name.c_str());
                    } else if (isa<CallInst>(var_value) && var_value->getType()->isPointerTy()) {
                        // ARENA CAPTURE FIX: Handle arena-allocated storage (CallInst from arena_allocate)
                        // When a variable has been moved to arena storage by a previous lambda creation,
                        // symbol_table points to the CallInst result (a pointer). Load from it and store
                        // the arena pointer in the closure so mutations are shared.

                        // Store arena pointer (not the value) so set! mutations are visible
                        Value* arena_ptr_int = builder->CreatePtrToInt(var_value, int64_type);
                        captured_val = packInt64ToTaggedValue(arena_ptr_int, true);
                        eshkol_debug("Closure using existing arena storage for %s", var_name.c_str());
                    } else if (isa<Argument>(var_value)) {
                        // MUTABLE CAPTURE FIX: Handle Argument which may be pointer to capture or direct value
                        Argument* arg = cast<Argument>(var_value);
                        Function* arg_parent = arg->getParent();

                        // NESTED FUNCTION FIX: Check if the Argument belongs to the current function
                        // If it's from a different function, we can't use it directly - we need to
                        // get it through the current function's captures instead
                        Function* current_func = builder->GetInsertBlock()->getParent();
                        if (arg_parent != current_func) {
                            // The Argument is from a different function (e.g., grandparent function)
                            // We need to find it in our function's capture parameters
                            // Look for a capture parameter with the same name in current function
                            bool found_in_captures = false;
                            for (auto& curr_arg : current_func->args()) {
                                std::string arg_name = curr_arg.getName().str();
                                if (arg_name == "captured_" + var_name) {
                                    // Found the capture parameter in current function
                                    if (curr_arg.getType()->isPointerTy()) {
                                        captured_val = builder->CreateLoad(tagged_value_type, &curr_arg);
                                    } else {
                                        captured_val = &curr_arg;
                                    }
                                    found_in_captures = true;
                                    eshkol_debug("Using current function's capture for %s (instead of outer arg)", var_name.c_str());
                                    break;
                                }
                            }
                            if (!found_in_captures) {
                                // Couldn't find in captures - check global symbol table for GlobalVariable
                                std::string capture_key = current_func->getName().str() + "_capture_" + var_name;
                                auto cap_it = global_symbol_table.find(capture_key);
                                if (cap_it != global_symbol_table.end() && isa<GlobalVariable>(cap_it->second)) {
                                    captured_val = builder->CreateLoad(tagged_value_type, cap_it->second);
                                    eshkol_debug("Using GlobalVariable capture for %s", var_name.c_str());
                                } else {
                                    eshkol_warn("Cannot capture %s from outer function - not found in current function", var_name.c_str());
                                    captured_val = nullptr;
                                }
                            }
                        } else if (var_value->getType()->isPointerTy()) {
                            // This is a pointer to a captured variable (from mutable capture fix)
                            if (shared_named_let_cells_.count(var_value)) {
                                // CLOSURE-OVER-NAMED-LET-LOOPVAR FIX: this pointer Argument
                                // (`<fv>_cap`) refers to arena storage codegenNamedLet moved
                                // because the var is set!-mutated in the loop body. Pointer-pass
                                // it so the mutation is shared, not by-value snapshot it.
                                captured_val = packInt64ToTaggedValue(
                                    builder->CreatePtrToInt(var_value, int64_type), true);
                            } else {
                                // Load the tagged value from the pointer
                                captured_val = builder->CreateLoad(tagged_value_type, var_value);
                            }
                        } else {
                            // Function parameters are already loaded
                            captured_val = var_value;
                        }
                    } else if (isa<IntToPtrInst>(var_value)) {
                        // NESTED MUTABLE CAPTURE FIX: IntToPtrInst is a pointer from an
                        // outer lambda's mutable capture. This pointer points to the original
                        // let alloca. We need to re-capture this pointer so the inner lambda
                        // can also access the shared mutable storage.
                        // Convert the pointer back to int64 and store it as a tagged value.
                        Value* ptr_as_int = builder->CreatePtrToInt(var_value, int64_type);
                        captured_val = packInt64ToTaggedValue(ptr_as_int, true);
                        eshkol_debug("Re-capturing mutable pointer for nested lambda: %s", var_name.c_str());
                    } else {
                        captured_val = var_value;
                    }
                    }
                }

                if (captured_val) {
                    // Ensure value is tagged
                    if (captured_val->getType() != tagged_value_type) {
                        if (captured_val->getType()->isIntegerTy(64)) {
                            captured_val = packInt64ToTaggedValue(captured_val, true);
                        } else if (captured_val->getType()->isDoubleTy()) {
                            captured_val = packDoubleToTaggedValue(captured_val);
                        } else {
                            TypedValue tv = detectValueType(captured_val);
                            captured_val = typedValueToTaggedValue(tv);
                        }
                    }

                    // Calculate offset: 8 (header) + capture_idx * 16 (sizeof tagged_value)
                    size_t offset = 8 + capture_idx * 16;
                    Value* capture_slot = builder->CreateGEP(
                        int8_type, env_ptr,
                        ConstantInt::get(int64_type, offset));
                    Value* capture_slot_typed = builder->CreateBitCast(
                        capture_slot, PointerType::getUnqual(*context));
                    builder->CreateStore(captured_val, capture_slot_typed);

                    eshkol_debug("Stored capture %zu (%s) at offset %zu", capture_idx, var_name.c_str(), offset);
                }
                capture_idx++;
            }

            // Return closure pointer as CALLABLE tagged value (subtype CLOSURE is in header)
            Value* closure_tagged = packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            return closure_tagged;
        }

        // HOMOICONICITY FIX: Even for lambdas without captures, create a closure
        // so we have a place to store the S-expression for display
        Value* func_ptr = builder->CreatePtrToInt(lambda_func, intptr_type);

        // HOMOICONICITY FIX: Generate S-expression at closure creation time
        // We're past restoreIP so control flow disruption is acceptable
        Value* sexpr_ptr = codegenLambdaToSExpr(op);

        // Store to global variable so display code can also find it
        std::string nocap_sexpr_key = lambda_name + "_sexpr";
        GlobalVariable* nocap_sexpr_global = module->getNamedGlobal(nocap_sexpr_key);
        if (nocap_sexpr_global) {
            builder->CreateStore(sexpr_ptr, nocap_sexpr_global);
        }

        // Allocate closure with 0 captures but with S-expression
        Value* arena_ptr = getArenaPtr();

        // VARIADIC FIX: Pack closure info even for 0 captures
        // Format: bits 0-31 = num_captures, bits 32-47 = fixed_params
        uint64_t packed_info = 0;  // 0 captures
        packed_info |= ((uint64_t)op->lambda_op.num_params & 0xFFFF) << 32;  // Fixed params
        if (is_variadic) {
            packed_info |= (1ULL << 63);
        }
        Value* num_captures = ConstantInt::get(int64_type, packed_info);

        // Compute return type info for closure metadata (same logic as captures path)
        uint8_t return_type_category = CLOSURE_RETURN_UNKNOWN;
        uint32_t hott_type_id = eshkol::hott::BuiltinTypes::Value.id;  // Default to Value (top type)
        if (op->lambda_op.return_type) {
            eshkol::hott::TypeId declared_type = resolveDeclaredHottTypeId(op->lambda_op.return_type);
            return_type_category = closureReturnCategoryForHottType(declared_type);
            hott_type_id = declared_type.id;
        }
        uint64_t return_type_info_val = ESHKOL_CLOSURE_RETURN_TYPE_INFO(
            return_type_category, op->lambda_op.num_params, hott_type_id);
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));

        // Use with_header allocator for consolidated CALLABLE type
        Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                 {arena_ptr, func_ptr, num_captures, toIntPtr(sexpr_ptr), return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);

        // Pack as CALLABLE (subtype CLOSURE is in header)
        Value* closure_tagged = packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
        return closure_tagged;
    }

Function* EshkolLLVMCodeGen::getNamedLetEscapeThunk(const NamedLetEscapeInfo& info) {
        if (!info.loop_func) return nullptr;
        auto cached = named_let_escape_thunks.find(info.loop_func);
        if (cached != named_let_escape_thunks.end()) return cached->second;

        const size_t k = (size_t)info.arity;
        const size_t m = info.captures.size();

        std::vector<Type*> param_types(k, tagged_value_type);
        for (size_t i = 0; i < m; i++) {
            param_types.push_back(PointerType::getUnqual(*context));
        }
        FunctionType* thunk_type = FunctionType::get(tagged_value_type, param_types, false);
        Function* thunk = Function::Create(
            thunk_type, Function::InternalLinkage,
            info.loop_func->getName().str() + "_escape", module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* prev_function = current_function;
        BasicBlock* entry = BasicBlock::Create(*context, "entry", thunk);
        builder->SetInsertPoint(entry);
        current_function = thunk;

        std::vector<Value*> forwarded;
        forwarded.reserve(k + m);
        auto arg_it = thunk->arg_begin();
        for (size_t i = 0; i < k; i++, ++arg_it) {
            arg_it->setName("p" + std::to_string(i));
            forwarded.push_back(&*arg_it);
        }
        for (size_t i = 0; i < m; i++, ++arg_it) {
            arg_it->setName(info.captures[i] + "_slot");
            Value* slot_value = builder->CreateLoad(tagged_value_type, &*arg_it,
                                                    info.captures[i] + ".slot");
            Value* cell_int = unpackInt64FromTaggedValue(slot_value);
            forwarded.push_back(builder->CreateIntToPtr(
                cell_int, PointerType::getUnqual(*context), info.captures[i] + ".cell"));
        }

        Value* result = builder->CreateCall(info.loop_func, forwarded);
        builder->CreateRet(result);

        current_function = prev_function;
        builder->restoreIP(old_point);
        named_let_escape_thunks[info.loop_func] = thunk;
        return thunk;
    }

bool EshkolLLVMCodeGen::isNamedLetLoopFunction(const Function* fn) const {
        return fn && named_let_captures.count(const_cast<Function*>(fn)) > 0;
    }

Value* EshkolLLVMCodeGen::namedLetCaptureCell(const std::string& fv, Function* active_fn,
                                              bool outlives_frame) {
        // The cell is what codegenVariable reads `fv` through in the function
        // being emitted, so a loop entered from here sees the same variable:
        //  - a pointer binding of this function (alloca, global, arena cell,
        //    the `<fv>_cap` / `captured_<fv>` parameter, or the cell a lambda
        //    unpacked from its environment): read with one load, so it is the
        //    cell itself, whichever convention the enclosing closure used;
        //  - a raw SSA value (a parameter held in a register): it can never be
        //    a set! target, so a fresh cell seeded with it is exact. The cell
        //    is arena storage when it must outlive this frame (a closure).
        auto sym_it = symbol_table.find(fv);
        Value* sym = (sym_it != symbol_table.end()) ? sym_it->second : nullptr;
        if (sym && !isa<Function>(sym) && eshkol::valueUsableInFunction(sym, active_fn)) {
            if (sym->getType()->isPointerTy()) return sym;
            if (!active_fn) return nullptr;
            Value* tagged = sym;
            if (tagged->getType() != tagged_value_type) {
                if (tagged->getType()->isDoubleTy()) {
                    tagged = packDoubleToTaggedValue(tagged);
                } else if (tagged->getType()->isIntegerTy(64)) {
                    tagged = packInt64ToTaggedValue(tagged, true);
                } else if (tagged->getType()->isIntegerTy(1)) {
                    tagged = packBoolToTaggedValue(tagged);
                } else {
                    return nullptr;
                }
            }
            Value* cell = nullptr;
            if (outlives_frame) {
                cell = builder->CreateCall(getArenaAllocateFunc(),
                                           {getArenaPtr(), sizeConst(16)});
            } else {
                BasicBlock& entry_bb = active_fn->getEntryBlock();
                IRBuilder<> entry_builder(&entry_bb, entry_bb.getFirstInsertionPt());
                cell = entry_builder.CreateAlloca(
                    tagged_value_type, nullptr, fv + "_named_let_forward_cap");
            }
            builder->CreateStore(tagged, cell);
            return cell;
        }
        // The binding belongs to another function: a loop body reaches the
        // enclosing loop's variable through its own `<fv>_cap` forward.
        if (active_fn) {
            const std::string cap_arg_name = fv + "_cap";
            for (auto& arg : active_fn->args()) {
                if (arg.getName() == cap_arg_name && arg.getType()->isPointerTy()) {
                    return &arg;
                }
            }
        }
        return nullptr;
    }

bool EshkolLLVMCodeGen::appendNamedLetCaptureArguments(Function* callee,
                                                           std::vector<Value*>& args,
                                                           const char* site) {
        auto nlc_it = named_let_captures.find(callee);
        if (nlc_it == named_let_captures.end()) return true;

        BasicBlock* current_bb = builder->GetInsertBlock();
        Function* active_fn = current_bb ? current_bb->getParent() : current_function;
        const char* where = (site && *site) ? site : "call";

        for (const std::string& fv : nlc_it->second) {
            Value* cell = namedLetCaptureCell(fv, active_fn, false);
            if (!cell) {
                eshkol_error("%s: procedure '%s' refers to variable '%s', which is not "
                             "reachable from function '%s'",
                             where, callee->getName().str().c_str(), fv.c_str(),
                             active_fn ? active_fn->getName().str().c_str() : "<none>");
                markFatalCodegenError();
                return false;
            }
            args.push_back(cell);
        }
        return true;
    }

Value* EshkolLLVMCodeGen::codegenNamedLetEscapeClosure(const std::string& loop_name,
                                        const NamedLetEscapeInfo& info) {
        Function* active_function = builder->GetInsertBlock()
            ? builder->GetInsertBlock()->getParent()
            : current_function;
        if (!active_function || !info.loop_func) return nullptr;

        // Resolve every capture cell BEFORE emitting the closure, with the
        // same resolver a direct call into the loop uses.
        std::vector<Value*> cell_ptrs;
        cell_ptrs.reserve(info.captures.size());
        for (const std::string& fv : info.captures) {
            Value* cell = namedLetCaptureCell(fv, active_function, true);
            if (!cell) {
                eshkol_error("procedure '%s' refers to variable '%s', which is not "
                             "reachable from function '%s'",
                             loop_name.c_str(), fv.c_str(),
                             active_function->getName().str().c_str());
                markFatalCodegenError();
                return nullptr;
            }
            cell_ptrs.push_back(cell);
        }

        Function* thunk = getNamedLetEscapeThunk(info);
        if (!thunk) return nullptr;

        Value* func_ptr_int = builder->CreatePtrToInt(
            closureEntryPoint(thunk, info.captures.size()), intptr_type);
        Value* arena_ptr = getArenaPtr();
        uint64_t packed_info = info.captures.size() & UINT64_C(0xFFFFFFFF);
        packed_info |= (info.arity & 0xFFFF) << 32;
        Value* packed_info_val = sizeConst(packed_info);
        Value* sexpr_ptr = intPtrConst(0);
        uint64_t return_type_info_val =
            ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, info.arity, 0);
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
        Value* closure_ptr = builder->CreateCall(
            getArenaAllocateClosureWithHeaderFunc(),
            {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);

        if (!info.captures.empty()) {
            // env layout: { size_t packed_info; eshkol_tagged_value_t captures[] }
            Value* env_ptr_ptr = builder->CreateGEP(int8_type, closure_ptr,
                                                    ConstantInt::get(int64_type, 8));
            Value* env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), env_ptr_ptr);
            Value* captures_base = builder->CreateGEP(int8_type, env_ptr,
                                                      ConstantInt::get(int64_type, 8));
            for (size_t i = 0; i < cell_ptrs.size(); i++) {
                Value* slot = builder->CreateGEP(tagged_value_type, captures_base,
                                                 ConstantInt::get(int64_type, (int64_t)i));
                Value* cell_int = builder->CreatePtrToInt(cell_ptrs[i], int64_type);
                builder->CreateStore(packInt64ToTaggedValue(cell_int, true), slot);
            }
        }

        eshkol_debug("Named let '%s' escaped as a value: closure over %zu capture cell(s)",
                     loop_name.c_str(), info.captures.size());
        return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

Value* EshkolLLVMCodeGen::codegenNamedLet(const eshkol_operations_t* op) {
        std::string loop_name = op->let_op.name;
        eshkol_debug("Processing named let '%s' with %llu bindings",
                    loop_name.c_str(), (unsigned long long)op->let_op.num_bindings);

        // Save current symbol table state
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;

        // Extract parameter names and initial values from bindings
        std::vector<std::string> param_names;
        std::vector<Value*> init_values;

        for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
            const eshkol_ast_t* binding = &op->let_op.bindings[i];

            if (binding->type != ESHKOL_CONS || !binding->cons_cell.car || !binding->cons_cell.cdr) {
                eshkol_error("Invalid named let binding at index %llu", (unsigned long long)i);
                continue;
            }

            // Extract parameter name
            const eshkol_ast_t* var_ast = binding->cons_cell.car;
            if (var_ast->type != ESHKOL_VAR || !var_ast->variable.id) {
                eshkol_error("Named let binding must have variable name");
                continue;
            }
            param_names.push_back(var_ast->variable.id);

            // Evaluate initial value
            Value* init_val = codegenAST(binding->cons_cell.cdr);
            if (!init_val) {
                eshkol_error("Failed to evaluate initial value for named let parameter '%s'",
                            var_ast->variable.id);
                init_val = ConstantInt::get(int64_type, 0);
            }
            init_values.push_back(init_val);
        }

        // NAMED LET CAPTURE FIX: Find free variables in the loop body and create GlobalVariables
        // for non-global captures. This is similar to how letrec handles captures.
        // Variables that are already GlobalVariables can be accessed directly.
        // Variables that are AllocaInst or Argument need to be stored in GlobalVariables.

        // Build set of loop parameter names (these are bound, not free)
        std::set<std::string> bound_names(param_names.begin(), param_names.end());
        bound_names.insert(loop_name);  // The loop name itself is also bound

        // Find free variables in the body
        std::vector<std::string> free_vars;
        findFreeVariables(op->let_op.body, prev_symbols, nullptr, 0, free_vars);

        // Remove loop parameters from free vars
        free_vars.erase(
            std::remove_if(free_vars.begin(), free_vars.end(),
                [&bound_names](const std::string& var) { return bound_names.count(var) > 0; }),
            free_vars.end());

        // PER-CALL CAPTURE POINTERS (#224 architectural fix): For each free
        // var, determine the "outer storage pointer" we'll pass as an extra
        // arg to the loop function. The loop function reads/writes through
        // this pointer; recursive (loop ...) calls forward the same pointer.
        // This is per-call (per stack frame), so concurrent invocations of
        // the enclosing closure on multiple threads each get their own
        // capture storage — no GlobalVariable race.
        //
        // Outer storage cases:
        //   - AllocaInst             → pass alloca pointer directly
        //   - GlobalVariable         → pass global pointer directly
        //   - Pointer-typed Argument → pass directly (already a capture slot)
        //   - IntToPtrInst (etc.)    → pass directly (closure-env unpack)
        //   - Raw-value Argument     → alloca a per-call slot, store value, pass ptr
        //   - Other raw value        → same as raw-value Argument
        static int named_let_counter = 0;
        int current_counter = named_let_counter++;
        // ESCAPED LOOP PROCEDURE: if the body uses `loop_name` as a VALUE (rather
        // than only calling it), the procedure can outlive this frame. A leaked
        // procedure reads its captures THROUGH the cell pointer, so every cell
        // must then live in the arena — a stack cell is dangling the moment the
        // enclosing function returns. Concretely: a read-only captured parameter
        // is otherwise materialised into an entry-block alloca, and reading it
        // from a leaked procedure after the frame was reused produced
        // "Type error in <: expected number, got pair".
        const bool loop_escapes = astUsesNameAsValue(op->let_op.body, loop_name);
        std::vector<Value*> capture_outer_ptrs;
        capture_outer_ptrs.reserve(free_vars.size());
        // CLOSURE-OVER-NAMED-LET-LOOPVAR FIX: fv -> arena storage for set!-mutated
        // captures we arena-moved. Re-applied to symbol_table after the named-let's
        // symbol_table restore so the enclosing scope's later reads of the var hit
        // the shared arena storage (where the loop-body closure's set! landed),
        // not the now-stale stack alloca.
        std::vector<std::pair<std::string, Value*>> arena_moved_captures;
        // Parallel to capture_outer_ptrs: whether the cell passed for each free
        // variable is the variable's own durable storage, which a closure in the
        // loop body must then capture by pointer (shared_named_let_cells_).
        std::vector<bool> capture_shared;
        capture_shared.reserve(free_vars.size());
        for (const std::string& fv : free_vars) {
            Value* outer_val = nullptr;
            const size_t ptrs_before = capture_outer_ptrs.size();
            bool fv_shared = false;
            // Every exit from this iteration records exactly one entry.
            struct SharedRecord {
                std::vector<bool>& flags; std::vector<Value*>& ptrs;
                size_t before; bool& shared;
                ~SharedRecord() { if (ptrs.size() > before) flags.push_back(shared); }
            } shared_record{capture_shared, capture_outer_ptrs, ptrs_before, fv_shared};

            auto it = prev_symbols.find(fv);
            if (it != prev_symbols.end()) {
                outer_val = it->second;
            }

            if (!outer_val) {
                auto git = global_symbol_table.find(fv);
                if (git != global_symbol_table.end()) {
                    outer_val = git->second;
                }
            }

            if (!outer_val) {
                if (GlobalVariable* existing_global = module->getGlobalVariable(fv)) {
                    outer_val = existing_global;
                    global_symbol_table[fv] = existing_global;
                }
            }

            if (!outer_val && eshkol::llvm_codegen_detail::replModeEnabled()) {
                std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                if (eshkol::llvm_codegen_detail::replPrivateSymbols().find(fv) != eshkol::llvm_codegen_detail::replPrivateSymbols().end()) {
                    eshkol_error("Named let '%s': free var '%s' is private (not exported from its module)",
                                 loop_name.c_str(), fv.c_str());
                    markFatalCodegenError();
                } else if (eshkol::llvm_codegen_detail::replSymbolAddresses().find(fv) != eshkol::llvm_codegen_detail::replSymbolAddresses().end()) {
                    std::string storage_name = eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked(fv);
                    GlobalVariable* repl_global = module->getGlobalVariable(storage_name);
                    if (!repl_global) {
                        repl_global = new GlobalVariable(
                            *module,
                            tagged_value_type,
                            false,
                            GlobalValue::ExternalLinkage,
                            nullptr,
                            storage_name
                        );
                    }
                    outer_val = repl_global;
                    global_symbol_table[fv] = repl_global;
                }
            }

            if (!outer_val) {
                capture_outer_ptrs.push_back(
                    ConstantPointerNull::get(PointerType::getUnqual(*context)));
                eshkol_warn("Named let '%s': free var '%s' missing from outer symbol table",
                            loop_name.c_str(), fv.c_str());
                continue;
            }

            // CLOSURE-OVER-NAMED-LET-LOOPVAR FIX: If `fv` is a stack alloca AND it
            // is set!-mutated inside the loop body, passing the stack alloca pointer
            // is unsafe (it dangles if a body closure escapes g) and, worse, a body
            // closure capturing `fv` sees the loop's pointer-typed `_cap` Argument and
            // by-value-loads it — losing the mutation. Arena-move it first, then
            // pointer-pass the arena storage. Record it so codegenLambda's pointer
            // Argument branch pointer-passes instead of by-value loading.
            // The same arena move is required, for a different reason, when the
            // loop procedure escapes: the cell must outlive this frame even if
            // nothing ever set!s it. Rebinding symbol_table (below) keeps the
            // enclosing scope on the shared arena cell in both cases, so a later
            // set! in the enclosing scope is still visible to the leaked
            // procedure and vice versa.
            if (isa<AllocaInst>(outer_val) &&
                (loop_escapes || astSetsVar(op->let_op.body, fv))) {
                AllocaInst* outer_alloca = cast<AllocaInst>(outer_val);
                const auto& tco_params = binding_->getTCOContext().param_allocas;
                std::string aname = outer_alloca->getName().str();
                const bool is_tco_param =
                    std::find(tco_params.begin(), tco_params.end(), outer_val) != tco_params.end() ||
                    (aname.size() >= 4 && aname.substr(aname.size() - 4) == "_tco");

                if (is_tco_param) {
                    // TCO param allocas are updated in-place by the enclosing loop's
                    // tail calls; never rebind symbol_table[fv] away from outer_alloca!
                    // If this inner loop escapes or mutates fv, snapshot into a fresh
                    // per-iteration arena cell at the current insertion point.
                    Value* arena_ptr = getArenaPtr();
                    Value* arena_storage = builder->CreateCall(
                        getArenaAllocateFunc(), {arena_ptr, sizeConst(16)});
                    builder->CreateStore(
                        builder->CreateLoad(tagged_value_type, outer_val), arena_storage);
                    fv_shared = true;
                    capture_outer_ptrs.push_back(arena_storage);
                    continue;
                }

                // Non-TCO let alloca: allocate arena_storage right after outer_alloca
                // in outer_alloca's own basic block (dominating every user of outer_alloca),
                // and mirror every existing store to outer_alloca into arena_storage so
                // ALL control-flow paths observe the exact live binding.
                SmallVector<StoreInst*, 8> prior_stores;
                SmallVector<CallInst*, 4> prior_calls;
                for (User* u : outer_alloca->users()) {
                    if (StoreInst* si = dyn_cast<StoreInst>(u)) {
                        if (si->getPointerOperand() == outer_alloca) {
                            prior_stores.push_back(si);
                        }
                    } else if (CallInst* ci = dyn_cast<CallInst>(u)) {
                        prior_calls.push_back(ci);
                    }
                }
                IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
                BasicBlock* alloca_bb = outer_alloca->getParent();
                Function* alloca_fn = alloca_bb->getParent();
                bool has_write_in_alloca_bb = false;
                for (StoreInst* si : prior_stores) {
                    if (si->getParent() == alloca_bb) {
                        has_write_in_alloca_bb = true;
                        break;
                    }
                }
                if (!has_write_in_alloca_bb) {
                    for (CallInst* ci : prior_calls) {
                        if (ci->getParent() == alloca_bb) {
                            has_write_in_alloca_bb = true;
                            break;
                        }
                    }
                }
                StoreInst* hoisted_init_store = nullptr;
                if (alloca_fn && alloca_bb == &alloca_fn->getEntryBlock() &&
                    !has_write_in_alloca_bb && !prior_stores.empty()) {
                    hoisted_init_store = prior_stores.back();
                }
                if (hoisted_init_store) {
                    if (Instruction* next = hoisted_init_store->getNextNode()) {
                        builder->SetInsertPoint(next);
                    } else {
                        builder->SetInsertPoint(hoisted_init_store->getParent());
                    }
                } else if (Instruction* next = outer_alloca->getNextNode()) {
                    builder->SetInsertPoint(next);
                } else {
                    builder->SetInsertPoint(alloca_bb);
                }
                Value* arena_ptr = getArenaPtr();
                Value* arena_storage = builder->CreateCall(
                    getArenaAllocateFunc(), {arena_ptr, sizeConst(16)});
                if (hoisted_init_store) {
                    builder->CreateStore(hoisted_init_store->getValueOperand(), arena_storage);
                }
                for (StoreInst* si : prior_stores) {
                    if (si == hoisted_init_store) continue;
                    if (Instruction* next = si->getNextNode()) {
                        builder->SetInsertPoint(next);
                    } else {
                        builder->SetInsertPoint(si->getParent());
                    }
                    builder->CreateStore(si->getValueOperand(), arena_storage);
                }
                for (CallInst* ci : prior_calls) {
                    if (Instruction* next = ci->getNextNode()) {
                        builder->SetInsertPoint(next);
                    } else {
                        builder->SetInsertPoint(ci->getParent());
                    }
                    Value* call_val = builder->CreateLoad(
                        tagged_value_type, outer_alloca, fv + "_call_val");
                    builder->CreateStore(call_val, arena_storage);
                }
                builder->restoreIP(saved_ip);
                symbol_table[fv] = arena_storage;
                fv_shared = true;
                arena_moved_captures.push_back({fv, arena_storage});
                capture_outer_ptrs.push_back(arena_storage);
                eshkol_debug("Named let '%s': arena-moved set!-mutated capture '%s'",
                             loop_name.c_str(), fv.c_str());
                continue;
            }

            // ESH-0094: a write can occur outside the loop, after it has
            // returned a reader. Preserve the same durable cells a direct
            // lambda would capture (globals, closure-env IntToPtr, private
            // arena cells not reused as TCO parameters, or an enclosing loop's
            // shared capture parameter).
            if (outer_val->getType()->isPointerTy()) {
                auto* allocation = dyn_cast<CallInst>(outer_val);
                const auto& params = binding_->getTCOContext().param_allocas;
                const bool private_cell = allocation &&
                    allocation->getCalledFunction() == getArenaAllocateFunc() &&
                    std::find(params.begin(), params.end(), outer_val) == params.end();
                fv_shared = isa<GlobalVariable>(outer_val) ||
                            isa<IntToPtrInst>(outer_val) ||
                            private_cell ||
                            shared_named_let_cells_.count(outer_val) != 0 ||
                            astSetsVar(op->let_op.body, fv);
                capture_outer_ptrs.push_back(outer_val);
                continue;
            }

            // Raw value (Argument with tagged_value/int64/double, or some
            // computed Value). Materialise into a per-call cell so we can pass a
            // pointer. set! through this pointer updates only that cell, NOT the
            // original Argument — which matches existing semantics (Arguments are
            // immutable in Eshkol).
            //
            // The cell is a stack alloca normally, and ARENA storage when the loop
            // procedure escapes: a leaked procedure reads its captures through
            // this pointer long after this frame is gone. A read-only captured
            // parameter used to come back as whatever had reused the stack slot
            // ("Type error in <: expected number, got pair").
            if (loop_escapes) {
                Value* esc_arena = getArenaPtr();
                Value* esc_cell = builder->CreateCall(
                    getArenaAllocateFunc(), {esc_arena, sizeConst(16)});
                Value* esc_tagged = outer_val;
                if (esc_tagged->getType() != tagged_value_type) {
                    if (esc_tagged->getType()->isDoubleTy()) {
                        esc_tagged = packDoubleToTaggedValue(esc_tagged);
                    } else if (esc_tagged->getType()->isIntegerTy(64)) {
                        esc_tagged = packInt64ToTaggedValue(esc_tagged, true);
                    } else if (esc_tagged->getType()->isIntegerTy(1)) {
                        esc_tagged = packBoolToTaggedValue(esc_tagged);
                    }
                }
                builder->CreateStore(esc_tagged, esc_cell);
                capture_outer_ptrs.push_back(esc_cell);
                eshkol_debug("Named let '%s': raw capture '%s' -> arena cell (loop escapes)",
                             loop_name.c_str(), fv.c_str());
                continue;
            }

            BasicBlock* save_bb = builder->GetInsertBlock();
            Function* parent_fn = save_bb->getParent();
            BasicBlock& entry_bb = parent_fn->getEntryBlock();
            IRBuilder<> entry_builder(&entry_bb,
                entry_bb.getFirstInsertionPt());
            AllocaInst* slot = entry_builder.CreateAlloca(
                tagged_value_type, nullptr,
                fv + "_named_let_cap_" + std::to_string(current_counter));

            // Coerce outer_val to tagged_value at the current insert point.
            Value* tagged = outer_val;
            if (tagged->getType() != tagged_value_type) {
                if (tagged->getType()->isDoubleTy()) {
                    tagged = packDoubleToTaggedValue(tagged);
                } else if (tagged->getType()->isIntegerTy(64)) {
                    tagged = packInt64ToTaggedValue(tagged, true);
                } else if (tagged->getType()->isIntegerTy(1)) {
                    tagged = packBoolToTaggedValue(tagged);
                }
            }
            builder->CreateStore(tagged, slot);
            capture_outer_ptrs.push_back(slot);
            eshkol_debug("Named let '%s': materialised raw capture '%s' into per-call alloca",
                         loop_name.c_str(), fv.c_str());
        }

        // Create the loop function: (lambda (param1 param2 ... cap1* cap2* ...) body)
        // Function signature: regular params as tagged_value, then one ptr per
        // captured free var (#224 architectural fix); returns tagged_value.
        std::vector<Type*> param_types(param_names.size(), tagged_value_type);
        for (size_t i = 0; i < free_vars.size(); i++) {
            param_types.push_back(PointerType::getUnqual(*context));  // capture ptr
        }
        FunctionType* loop_func_type = FunctionType::get(tagged_value_type, param_types, false);

        std::string func_name = "named_let_" + loop_name + "_" + std::to_string(current_counter);
        Function* loop_func = Function::Create(
            loop_func_type,
            Function::InternalLinkage,  // Internal to avoid symbol collisions across compilation units
            func_name,
            module.get()
        );

        // Propagate freestanding safety constraints from the enclosing function
        // into synthetic named-let loop helpers so `:no-alloc` / `:interrupt`
        // verification covers loop bodies uniformly across kernel and MCU profiles.
        Function* enclosing_fn = builder->GetInsertBlock()
            ? builder->GetInsertBlock()->getParent()
            : current_function;
        if (enclosing_fn) {
            if (no_alloc_functions_.count(enclosing_fn) != 0 ||
                interrupt_functions_.count(enclosing_fn) != 0) {
                no_alloc_functions_.insert(loop_func);
                loop_func->addFnAttr("eshkol.no-alloc", "true");
            }
            if (fpu_safe_functions_.count(enclosing_fn) != 0) {
                fpu_safe_functions_.insert(loop_func);
                loop_func->addFnAttr("eshkol.fpu-safe", "true");
            }
            if (arch_hal_functions_.count(enclosing_fn) != 0) {
                arch_hal_functions_.insert(loop_func);
                loop_func->addFnAttr("eshkol.arch-hal", "true");
            }
        }

        // Register the capture-name list so codegenCall can forward capture
        // pointers when emitting non-tail recursive (loop ...) calls inside
        // the body.  Keyed by Function* (unique within module).
        named_let_captures[loop_func] = free_vars;

        // Set parameter names: regular params first, then capture pointers.
        auto arg_it = loop_func->arg_begin();
        for (size_t i = 0; i < param_names.size(); i++, ++arg_it) {
            arg_it->setName(param_names[i]);
        }
        for (size_t i = 0; i < free_vars.size(); i++, ++arg_it) {
            arg_it->setName(free_vars[i] + "_cap");
            if (i < capture_shared.size() && capture_shared[i]) {
                shared_named_let_cells_.insert(&*arg_it);
                // Direct callers outside this file (the AD operators calling
                // an inline lambda) read the convention from the parameter.
                loop_func->addParamAttr(arg_it->getArgNo(),
                                        Attribute::get(*context, "eshkol.shared-cell"));
            }
        }
        // The loop procedure's arity is its bindings; the trailing parameters
        // are capture cells. Operators that call it directly (gradient,
        // jacobian, hessian) read the split from here.
        function_arity_table[func_name] = param_names.size();
        loop_func->addFnAttr("eshkol.user-arity", std::to_string(param_names.size()));

        // Bug X (Noesis 2026-04-30): save the prior bindings under
        // `loop_name` so we can restore them after the body+call have
        // been emitted.  Without this, sequential named-lets with the
        // same user-visible name (e.g. two `(let loop ...)` forms in
        // the same compilation unit, including stdlib's 1-binding
        // `(let loop ((i 0)) ...)` in `time-it` colliding with a
        // user's 2-binding loop) leave a stale function_table entry
        // visible to whatever runs next, so the next file's call
        // resolves against the wrong loop arity and emits a spurious
        // "Arity mismatch: loop expects N arguments but got M".
        std::string func_key = loop_name + "_func";
        bool had_prev_ft = function_table.count(loop_name) > 0;
        Function* prev_loop_ft = had_prev_ft ? function_table[loop_name] : nullptr;
        bool had_prev_st = symbol_table.count(func_key) > 0;
        Value* prev_loop_st = had_prev_st ? symbol_table[func_key] : nullptr;
        bool had_prev_gst = global_symbol_table.count(func_key) > 0;
        Value* prev_loop_gst = had_prev_gst ? global_symbol_table[func_key] : nullptr;

        // ESCAPED LOOP PROCEDURE: record what a first-class reference to
        // `loop_name` needs (the loop function, its capture list and its
        // user-visible arity) so codegenVariable can build a real closure
        // instead of leaking a bare Function* whose capture parameters the
        // closure dispatcher would fill with garbage.  Saved/restored on the
        // same discipline as the function_table entry above, so nested and
        // sequential loops sharing a name never see each other's metadata.
        bool had_prev_escape = named_let_escapes.count(loop_name) > 0;
        NamedLetEscapeInfo prev_escape =
            had_prev_escape ? named_let_escapes[loop_name] : NamedLetEscapeInfo{};
        {
            NamedLetEscapeInfo escape_info;
            escape_info.loop_func = loop_func;
            escape_info.captures = free_vars;
            escape_info.arity = (uint64_t)param_names.size();
            named_let_escapes[loop_name] = escape_info;
        }

        // Register function so it can be called recursively
        function_table[loop_name] = loop_func;
        symbol_table[func_key] = loop_func;
        global_symbol_table[func_key] = loop_func;

        // Save current context
        Function* prev_function = current_function;
        BasicBlock* prev_block = builder->GetInsertBlock();

        // Create entry block for loop function
        BasicBlock* entry = BasicBlock::Create(*context, "entry", loop_func);
        builder->SetInsertPoint(entry);
        current_function = loop_func;

        // Clear symbol table for function scope
        symbol_table.clear();
        symbol_table[loop_name + "_func"] = loop_func;
        function_table[loop_name] = loop_func;

        // Register capture-pointer args (#224): the body's reads/writes of fv
        // resolve through the corresponding pointer Argument.  codegenVariable
        // and codegenSet already handle pointer-typed Arguments via load/store.
        {
            auto cap_it = loop_func->arg_begin();
            std::advance(cap_it, param_names.size());
            for (size_t i = 0; i < free_vars.size(); i++, ++cap_it) {
                symbol_table[free_vars[i]] = &*cap_it;
            }
        }

        // Add any GlobalVariables from prev_symbols that weren't captured
        // (e.g., stdlib functions, other top-level defines).  Skip names we
        // already bound as capture pointers above.
        for (auto& entry : prev_symbols) {
            if (entry.second && isa<GlobalVariable>(entry.second) &&
                symbol_table.find(entry.first) == symbol_table.end()) {
                symbol_table[entry.first] = entry.second;
            }
        }

        // TCO SETUP: only enable TCO when every self-call to `loop_name` in
        // the body is in tail position. Non-tail self-calls like
        //   (+ 1 (loop (- n 1)))
        // must NOT be routed through the TCO tail-call path — that path
        // emits a `br loop_header` which terminates the current basic
        // block mid-expression; subsequent instructions (the `+` and its
        // packing) then land after a terminator, and LLVM verifier rejects
        // with "Terminator found in middle of basic block" (Noesis Bug J).
        //
        // Fallback: if any self-call is non-tail, leave TCO disabled and
        // emit normal function calls everywhere. The iterative function
        // body is still created; calls to `loop_name` resolve to that
        // function via function_table and use the standard call path.
        bool all_tail = tailcall_ &&
            tailcall_->areAllSelfCallsInTailPosition(op->let_op.body, loop_name);

        eshkol_debug("TCO: named let '%s' — all-tail=%d",
                     loop_name.c_str(), all_tail ? 1 : 0);

        // ESH-0214b: automatic per-iteration arena scope reclamation. Only
        // meaningful when the loop actually compiles to the branch-based TCO
        // form (a non-TCO loop is real recursion; each activation is its own
        // dynamic extent). See the analysis block above codegenTailCall-
        // FromContext for the safety argument.
        bool iter_needs_nursery = false;  // ESH-0214e
        const bool loop_param_shadows_exit =
            std::find(param_names.begin(), param_names.end(), "exit") != param_names.end();
        const bool loop_param_shadows_tensor_dot =
            std::find(param_names.begin(), param_names.end(), "tensor-dot") != param_names.end();
        bool iter_scope_safe = all_tail &&
            loopBodyIterScopeSafe(op->let_op.body, loop_name,
                                  &iter_needs_nursery, loop_param_shadows_exit,
                                  loop_param_shadows_tensor_dot);
        // ESH-0214e: a mutating-but-escape-safe loop uses the nursery-region path
        // (partial reclamation); a non-mutating one keeps the arena-scope path.
        // The two are mutually exclusive.
        bool iter_nursery = iter_scope_safe && iter_needs_nursery;
        bool iter_arena_scope = iter_scope_safe && !iter_needs_nursery;

        // NESTED NAMED LET FIX: Save TCO context to prevent corruption by nested named lets
        // Each named let saves the outer TCO state, does its work, then restores it
        auto& tco_ctx = binding_->getTCOContext();
        std::string saved_tco_func_name = tco_ctx.func_name;
        llvm::Function* saved_tco_owner_function = tco_ctx.owner_function;  // LE-23
        bool saved_tco_enabled = tco_ctx.enabled;
        BasicBlock* saved_tco_loop_header = tco_ctx.loop_header;
        std::vector<Value*> saved_tco_param_allocas = tco_ctx.param_allocas;
        std::vector<std::string> saved_tco_param_names = tco_ctx.param_names;
        bool saved_tco_iter_scope = tco_ctx.iter_scope;
        bool saved_tco_iter_nursery = tco_ctx.iter_nursery;               // ESH-0214e
        llvm::Value* saved_tco_nursery_region = tco_ctx.nursery_region;   // ESH-0214e
        llvm::Value* saved_tco_nursery_saved_arena = tco_ctx.nursery_saved_arena; // ESH-0214e
        unsigned saved_tco_open_guard_handlers = tco_ctx.open_guard_handlers;  // ESH-0222
        llvm::Value* saved_tco_loop_stack_save = tco_ctx.loop_stack_save;      // ESH-0222
        bool saved_tco_guard_replay = tco_ctx.guard_replay;                    // SW-58
        llvm::Value* saved_tco_guard_replay_mark = tco_ctx.guard_replay_mark;  // SW-58
        llvm::Value* saved_tco_guard_replay_slots = tco_ctx.guard_replay_slots;// SW-58
        unsigned saved_tco_open_guard_forbid = tco_ctx.open_guard_forbid;      // SW-58
        std::set<std::string> saved_tco_loop_bound_names = tco_loop_bound_names_;  // SW-58

        // Set up TCO context for this named let only when sound.
        tco_ctx.func_name = loop_name;
        // LE-23: the loop procedure IS `loop_func`. A lambda created inside the
        // loop body (the one handed to for-each/map, say) must not resolve a
        // `(loop ...)` call to itself.
        tco_ctx.owner_function = loop_func;
        tco_ctx.enabled = all_tail;
        tco_ctx.iter_scope = iter_arena_scope;
        tco_ctx.iter_nursery = iter_nursery;               // ESH-0214e
        tco_ctx.nursery_region = nullptr;                  // ESH-0214e (set at open)
        tco_ctx.nursery_saved_arena = nullptr;             // ESH-0214e
        tco_ctx.param_allocas.clear();
        tco_ctx.param_names.clear();

        // Add parameters to symbol table with TCO allocas
        arg_it = loop_func->arg_begin();
        for (size_t i = 0; i < param_names.size(); i++, ++arg_it) {
            // Use an arena cell only when an escaping continuation can restore
            // this loop after its native frame has changed. Otherwise this
            // entry-block alloca is reused by every TCO call, preserving the
            // loop's per-call/thread-local storage behavior.
            const bool param_mutated = astSetsVar(op->let_op.body, param_names[i]);
            const bool param_observed_after_mutation =
                astMayBeObservedAfterMutation(op->let_op.body, param_names[i]);
            const bool param_needs_durable_cell =
                eshkol_mutation_may_be_observed_after_mutation(
                    param_mutated, param_observed_after_mutation,
                    astHasEscapingCallCC(op->let_op.body));
            Value* param_alloca = param_needs_durable_cell
                ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                    {getArenaPtr(), sizeConst(16)}, param_names[i] + "_tco_cell"))
                : static_cast<Value*>(builder->CreateAlloca(tagged_value_type, nullptr,
                    param_names[i] + "_tco"));
            builder->CreateStore(&*arg_it, param_alloca);
            symbol_table[param_names[i]] = param_alloca;

            // Register in TCO context
            tco_ctx.param_allocas.push_back(param_alloca);
            tco_ctx.param_names.push_back(param_names[i]);
        }

        // ESH-0214e: open the loop's nursery region ONCE, in the setup block
        // (before branching into the header), when the body mutates persistent
        // state through a barriered channel. Routes all iteration allocations
        // into the nursery arena; each back edge recycles it. Records the region
        // + displaced-arena token into tco_ctx (SSA values dominating the loop).
        if (iter_nursery) {
            emitIterNurseryOpen(tco_ctx);
        }

        // SW-58: same setup as the define path — decide this loop's guard
        // lowering and take the handler-chain mark in the setup block.
        setupGuardReplayForLoop(tco_ctx, op->let_op.body, loop_name);
        // SW-164: open the LOOP scope for an arena-scope loop (see
        // emitLoopScopeBegin) — once per loop activation, in the setup block.
        if (iter_arena_scope) {
            emitLoopScopeBegin();
        }

        // Create loop header block for TCO
        BasicBlock* tco_loop_bb = BasicBlock::Create(*context, "tco_loop", loop_func);
        tco_ctx.loop_header = tco_loop_bb;

        // Branch to loop header
        builder->CreateBr(tco_loop_bb);
        builder->SetInsertPoint(tco_loop_bb);

        // ESH-0214b: open the per-iteration arena scope. Every path out of
        // the iteration -- each TCO back edge (codegenTailCallFromContext)
        // and the loop's exit return below -- ends it with
        // eshkol_arena_iter_scope_end, so pushes and releases stay strictly
        // balanced (LIFO) across nested loops. (Nursery loops use the region
        // path opened above instead, so this is gated on iter_arena_scope.)
        if (iter_arena_scope) {
            Value* iter_arena_ptr = getArenaPtr();
            if (iter_arena_ptr) {
                builder->CreateCall(getArenaPushScopeFunc(), {iter_arena_ptr});
            }
        }

        // ESH-0222: see TailCallContext::loop_stack_save / open_guard_handlers
        // (binding_codegen.h) for the full rationale. Reset relative to THIS
        // named let's own loop — an enclosing guard opened OUTSIDE the loop
        // (once, for the loop's whole lifetime) is deliberately hidden from
        // this per-iteration bookkeeping; it is saved/restored below
        // alongside the other nested-named-let TCO context fields.
        {
            Function* stacksave_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::stacksave, {builder->getPtrTy()});
            tco_ctx.loop_stack_save = builder->CreateCall(stacksave_fn, {}, "tco_loop_sp");
        }
        tco_ctx.open_guard_handlers = 0;

        // Generate body
        Value* body_result = codegenAST(op->let_op.body);

        // TCO FIX: Check if block is already terminated (tail call path)
        BasicBlock* current_bb = builder->GetInsertBlock();
        if (current_bb && eshkol::llvm_compat::terminatorOrNull(current_bb)) {
            // Block was terminated by a tail call jump - this is expected for TCO
            eshkol_debug("Named let '%s': block already terminated (TCO path)", loop_name.c_str());
        } else {
            // Normal return path - need to add return
            if (!body_result) {
                body_result = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
            }
            // Ensure body result is tagged_value type
            if (body_result->getType() != tagged_value_type) {
                if (body_result->getType()->isDoubleTy()) {
                    body_result = packDoubleToTaggedValue(body_result);
                } else if (body_result->getType()->isIntegerTy(64)) {
                    body_result = packInt64ToTaggedValue(body_result, true);
                }
            }
            // ESH-0214b: the loop exits here -- release the final iteration's
            // arena scope. The result value is the only datum flowing out; the
            // runtime helper pops (reclaims) when it cannot point into the
            // iteration span, and commits (keeps the memory) when it might.
            if (iter_arena_scope && body_result->getType() == tagged_value_type) {
                body_result = emitIterScopeFinish(body_result);
            } else if (iter_nursery && tco_ctx.nursery_region) {
                // ESH-0214e: escape the result out of the nursery, then tear the
                // nursery down (region_pop frees its arena, region_leave restores
                // the displaced allocation arena).
                body_result = emitIterNurseryClose(body_result, tco_ctx.nursery_saved_arena);
            }
            emitGuardReplayUnwindAt(tco_ctx.guard_replay_mark);  // SW-58
            builder->CreateRet(body_result);
        }

        // Restore context
        current_function = prev_function;
        if (prev_block) {
            builder->SetInsertPoint(prev_block);
        }

        // Restore symbol table (but keep loop function registered)
        symbol_table = prev_symbols;
        symbol_table[loop_name + "_func"] = loop_func;
        function_table[loop_name] = loop_func;

        // CLOSURE-OVER-NAMED-LET-LOOPVAR FIX: the restore above reverts the
        // symbol_table to the pre-named-let snapshot, dropping the arena-storage
        // rebindings we installed for set!-mutated captures. Re-apply them so the
        // enclosing scope's later reads of those vars use the shared arena storage
        // (where the loop body's closure set! mutations landed), not the stale
        // stack alloca.
        for (const auto& moved : arena_moved_captures) {
            symbol_table[moved.first] = moved.second;
        }

        // NESTED NAMED LET FIX: Restore outer TCO context after body generation
        // This ensures nested named lets don't corrupt the outer's TCO state
        tco_ctx.func_name = saved_tco_func_name;
        tco_ctx.owner_function = saved_tco_owner_function;  // LE-23
        tco_ctx.enabled = saved_tco_enabled;
        tco_ctx.loop_header = saved_tco_loop_header;
        tco_ctx.param_allocas = saved_tco_param_allocas;
        tco_ctx.param_names = saved_tco_param_names;
        tco_ctx.iter_scope = saved_tco_iter_scope;
        tco_ctx.iter_nursery = saved_tco_iter_nursery;                  // ESH-0214e
        tco_ctx.nursery_region = saved_tco_nursery_region;              // ESH-0214e
        tco_ctx.nursery_saved_arena = saved_tco_nursery_saved_arena;    // ESH-0214e
        tco_ctx.open_guard_handlers = saved_tco_open_guard_handlers;  // ESH-0222
        tco_ctx.loop_stack_save = saved_tco_loop_stack_save;          // ESH-0222
        tco_ctx.guard_replay = saved_tco_guard_replay;                // SW-58
        tco_ctx.guard_replay_mark = saved_tco_guard_replay_mark;      // SW-58
        tco_ctx.guard_replay_slots = saved_tco_guard_replay_slots;    // SW-58
        tco_ctx.open_guard_forbid = saved_tco_open_guard_forbid;      // SW-58
        tco_loop_bound_names_ = saved_tco_loop_bound_names;           // SW-58

        // Call the loop function with initial values + capture pointers (#224)
        std::vector<Value*> call_args;
        for (Value* init_val : init_values) {
            if (init_val->getType() != tagged_value_type) {
                if (init_val->getType()->isDoubleTy()) {
                    init_val = packDoubleToTaggedValue(init_val);
                } else if (init_val->getType()->isIntegerTy(64)) {
                    init_val = packInt64ToTaggedValue(init_val, true);
                } else if (init_val->getType()->isPointerTy()) {
                    // Load the value if it's a pointer
                    init_val = builder->CreateLoad(tagged_value_type, init_val);
                }
            }
            call_args.push_back(init_val);
        }
        // Append capture pointers — order matches free_vars / loop_func params.
        for (Value* cap_ptr : capture_outer_ptrs) {
            call_args.push_back(cap_ptr);
        }

        Value* result = builder->CreateCall(loop_func, call_args);

        // No sync-back needed: the loop body reads/writes captures DIRECTLY
        // through the same pointers passed at this call site, so set! mutations
        // are visible to the outer scope without any extra copying.

        // Bug X (Noesis 2026-04-30): restore the previous bindings
        // under `loop_name` now that the body and outer call have
        // both been emitted.  See the matching save block above.
        // The body's recursive `(loop …)` calls have already been
        // resolved against `loop_func`; the outer caller holds the
        // CallInst directly, so unbinding the user-visible name here
        // does not invalidate any earlier IR.
        if (had_prev_ft) {
            function_table[loop_name] = prev_loop_ft;
        } else {
            function_table.erase(loop_name);
        }
        if (had_prev_st) {
            symbol_table[func_key] = prev_loop_st;
        } else {
            symbol_table.erase(func_key);
        }
        if (had_prev_gst) {
            global_symbol_table[func_key] = prev_loop_gst;
        } else {
            global_symbol_table.erase(func_key);
        }
        if (had_prev_escape) {
            named_let_escapes[loop_name] = prev_escape;
        } else {
            named_let_escapes.erase(loop_name);
        }

        eshkol_debug("Named let '%s' completed", loop_name.c_str());
        return result;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
