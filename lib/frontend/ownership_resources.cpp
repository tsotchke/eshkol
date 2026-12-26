#include "ownership_internal.h"

namespace eshkol {
namespace ownership_detail {

// ── binding initializers ────────────────────────────────────────────
void OwnershipAnalyzer::bindResourceInitializer(VariableInfo& target, const eshkol_ast_t* value,
                                 const std::string& target_name, uint64_t env_scope_id) {
    target.resource_kind = ResourceKind::NONE;
    target.resource_state = ResourceState::NONE;
    target.moved_from_state = ResourceState::NONE;
    target.callable_effect = CallableEffect::NONE;
    target.contract = nullptr;
    target.function_node = nullptr;
    target.function_scope_id = 0;
    target.is_proven_callable = false;
    target.is_exit = false;
    target.unknown_reason.clear();
    if (value && value->type == ESHKOL_VAR) {
        const std::string source_name = getVarName(value);
        VariableInfo* source = lookupVariable(source_name);
        if (source && source->resource_kind == ResourceKind::NONE) {
            target.callable_effect = source->callable_effect;
            target.contract = source->contract;
            target.function_node = source->function_node;
            target.function_scope_id = source->function_scope_id;
            target.frame_id = source->frame_id;
            target.is_proven_callable = source->is_proven_callable;
            target.is_exit = source->is_exit;
            target.unknown_reason = source->unknown_reason;
            if (source->callable_effect != CallableEffect::NONE || source->is_proven_callable)
                alias_value_nodes_.insert(value);
            if (source->callable_effect == CallableEffect::CONTINUATION ||
                source->callable_effect == CallableEffect::LOOP)
                alias_value_nodes_.erase(value);  // aliasing an escape is an escape
            return;
        }
        if (!source) {
            unresolvedCallable(source_name, &target.callable_effect, &target.contract);
            target.is_exit = source_name == "exit";
            if (target.callable_effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
                target.unknown_reason = "builtin '" + source_name +
                    "' has no strict resource effect summary";
            } else {
                target.is_proven_callable = target.callable_effect != CallableEffect::NONE ||
                                            isKnownResourceSafeBuiltin(source_name);
            }
            return;
        }
    } else if (value && value->type == ESHKOL_OP &&
               value->operation.op == ESHKOL_LAMBDA_OP) {
        target.is_proven_callable = true;
        target.callable_effect = CallableEffect::USER_FUNCTION;
        target.function_node = value;
        target.function_scope_id = env_scope_id;
        named_lambda_nodes_.insert(value);
        return;
    }


    ResourceKind produced_kind = factoryKindOfCall(value);
    if (produced_kind != ResourceKind::NONE) {
        accepted_factory_nodes_.insert(value);
        target.resource_kind = produced_kind;
        target.resource_state = initialFactoryState(produced_kind);
        target.resource_alias = target_name;
        return;
    }
    if (value && value->type == ESHKOL_OP && value->operation.op == ESHKOL_CALL_OP) {
        auto result = last_call_result_.find(value);
        if (result != last_call_result_.end() && result->second.first != ResourceKind::NONE) {
            target.resource_kind = result->second.first;
            target.resource_state = result->second.second;
            target.resource_alias = target_name;
            return;
        }
        if (isUserFunctionCall(value)) {
            accepted_factory_nodes_.insert(value);
            return;
        }
        Callee callee = resolveCallee(value->operation.call_op.func);
        if (callee.effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
            target.callable_effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
            target.unknown_reason = "'" + target_name + "' is the result of '" + callee.name +
                "', whose effect is not proved";
        }
    }


    if (value && value->type == ESHKOL_OP && value->operation.op == ESHKOL_MOVE_OP) {
        const std::string source_name = getVarName(value->operation.move_op.value);
        VariableInfo* source = lookupVariable(source_name);
        if (source && source->resource_kind != ResourceKind::NONE) {
            accepted_move_nodes_.insert(value);
            target.resource_kind = source->resource_kind;
            target.resource_state = source->resource_state == ResourceState::MOVED
                ? source->moved_from_state : source->resource_state;
            target.resource_alias = target_name;
            return;
        }
    }


    const std::string source_name = getVarName(value);
    VariableInfo* source = lookupVariable(source_name);
    if (source && source->resource_kind != ResourceKind::NONE) {
        reportResourceError("copy of resource '" + source_name +
            "' into '" + target_name + "' is unsupported; use move or borrow");
    } else if (expressionProducesResourceValue(value)) {
        reportResourceError("resource value escapes through initializer for '" +
            target_name + "'");
    }
    if (value && value->type != ESHKOL_VAR && expressionContainsCallableContract(value) &&
        !(value->type == ESHKOL_OP && value->operation.op == ESHKOL_CALL_OP))
        reportResourceError("resource contract callable escapes through initializer for '" +
            target_name + "'");
}

void OwnershipAnalyzer::acceptDirectFactoryInitializer(const eshkol_ast_t* value) {
    if (!value || value->type != ESHKOL_OP ||
        value->operation.op != ESHKOL_CALL_OP) return;
    if (factoryKindOfCall(value) != ResourceKind::NONE || isUserFunctionCall(value))
        accepted_factory_nodes_.insert(value);
}

// ── closure captures ────────────────────────────────────────────────
void OwnershipAnalyzer::collectCapturedResourceIds(const eshkol_ast_t* node,
                                    std::vector<std::set<std::string>>& lexical,
                                    std::set<uint64_t>& captures,
                                    unsigned depth) {
    if (!node) return;
    if (depth > 256) {
        capture_scan_truncated_ = true;
        return;
    }
    if (node->type == ESHKOL_VAR) {
        const std::string name = getVarName(node);
        for (auto it = lexical.rbegin(); it != lexical.rend(); ++it)
            if (it->count(name)) return;
        VariableInfo* info = lookupVariable(name);
        if (info && (info->resource_kind != ResourceKind::NONE ||
                     info->callable_effect != CallableEffect::NONE))
            captures.insert(info->binding_id);
        if (!info) {
            // An unshadowed builtin with a handle contract (open-input-file,
            // make-event-loop, ...) is captured like a contract binding.
            const sr::Contract* builtin = sr::findBuiltinContract(name.c_str());
            if (builtin && contractHasHandleEffect(builtin)) captured_builtin_contracts_.insert(name);
        }
        return;
    }
    if (node->type == ESHKOL_CONS) {
        collectCapturedResourceIds(node->cons_cell.car, lexical, captures, depth + 1);
        collectCapturedResourceIds(node->cons_cell.cdr, lexical, captures, depth + 1);
        return;
    }
    if (node->type != ESHKOL_OP) return;
    const auto& op = node->operation;
    {
        enum class AstRoute { Lambda, Define, Let, Call, And, Set, Borrow, Move, Owned, Raise, CallCc, DynamicWind, Guard, Do, The, OtherOperations };
        switch (eshkol::routeAstOperation(op.op,
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Call,
                ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_WHEN_OP,
                ESHKOL_UNLESS_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::And,
                ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_SEQUENCE_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
            eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
            eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
            eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
            eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
            eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP,
                ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_SHARED_OP,
                ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_LET_VALUES_OP,
                ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP,
                ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP,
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
                ESHKOL_SDNC_PRED_OP, ESHKOL_HOTT_OP
            >{}
        )) {
            case AstRoute::Lambda: {
            lexical.emplace_back();
            for (uint64_t i = 0; i < op.lambda_op.num_params; ++i)
                lexical.back().insert(getVarName(&op.lambda_op.parameters[i]));
            if (op.lambda_op.rest_param) lexical.back().insert(op.lambda_op.rest_param);
            collectCapturedResourceIds(op.lambda_op.body, lexical, captures, depth + 1);
            lexical.pop_back();
            break;
        }
                        case AstRoute::Define: {
            if (op.define_op.name && !lexical.empty()) lexical.back().insert(op.define_op.name);
            if (op.define_op.is_function) {
                lexical.emplace_back();
                for (uint64_t i = 0; i < op.define_op.num_params; ++i)
                    lexical.back().insert(getVarName(&op.define_op.parameters[i]));
                if (op.define_op.rest_param) lexical.back().insert(op.define_op.rest_param);
                collectCapturedResourceIds(op.define_op.value, lexical, captures, depth + 1);
                lexical.pop_back();
            } else {
                collectCapturedResourceIds(op.define_op.value, lexical, captures, depth + 1);
            }
            break;
        }
                        case AstRoute::Let: {
            lexical.emplace_back();
            if (op.op == ESHKOL_LETREC_OP || op.op == ESHKOL_LETREC_STAR_OP) {
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                    const auto* binding = &op.let_op.bindings[i];
                    if (binding->type == ESHKOL_CONS)
                        lexical.back().insert(getVarName(binding->cons_cell.car));
                }
            }
            for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                const auto* binding = &op.let_op.bindings[i];
                if (binding->type != ESHKOL_CONS) continue;
                collectCapturedResourceIds(binding->cons_cell.cdr, lexical, captures, depth + 1);
                if (op.op == ESHKOL_LET_STAR_OP)
                    lexical.back().insert(getVarName(binding->cons_cell.car));
            }
            if (op.op == ESHKOL_LET_OP) {
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                    const auto* binding = &op.let_op.bindings[i];
                    if (binding->type == ESHKOL_CONS)
                        lexical.back().insert(getVarName(binding->cons_cell.car));
                }
                if (op.let_op.name) lexical.back().insert(op.let_op.name);
            }
            collectCapturedResourceIds(op.let_op.body, lexical, captures, depth + 1);
            lexical.pop_back();
            break;
        }
                        case AstRoute::Call:
            if (op.op == ESHKOL_CALL_OP && op.call_op.func)
                collectCapturedResourceIds(op.call_op.func, lexical, captures, depth + 1);
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
                collectCapturedResourceIds(&op.call_op.variables[i], lexical, captures, depth + 1);
            break;
                        case AstRoute::And:
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                collectCapturedResourceIds(&op.sequence_op.expressions[i], lexical, captures, depth + 1);
            break;
                        case AstRoute::Set:
            if (op.set_op.name) {
                bool local = false;
                for (auto it = lexical.rbegin(); it != lexical.rend() && !local; ++it)
                    local = it->count(op.set_op.name) != 0;
                VariableInfo* info = local ? nullptr : lookupVariable(op.set_op.name);
                if (info) captures.insert(info->binding_id);
            }
            collectCapturedResourceIds(op.set_op.value, lexical, captures, depth + 1);
            break;
                        case AstRoute::Borrow:
            collectCapturedResourceIds(op.borrow_op.value, lexical, captures, depth + 1);
            for (uint64_t i = 0; i < op.borrow_op.num_body_exprs; ++i)
                collectCapturedResourceIds(&op.borrow_op.body[i], lexical, captures, depth + 1);
            break;
                        case AstRoute::Move:
            collectCapturedResourceIds(op.move_op.value, lexical, captures, depth + 1);
            break;
                        case AstRoute::Owned:
            collectCapturedResourceIds(op.owned_op.value, lexical, captures, depth + 1);
            break;
                        case AstRoute::Raise:
            collectCapturedResourceIds(op.raise_op.exception, lexical, captures, depth + 1);
            break;
                        case AstRoute::CallCc:
            collectCapturedResourceIds(op.call_cc_op.proc, lexical, captures, depth + 1);
            break;
                        case AstRoute::DynamicWind:
            collectCapturedResourceIds(op.dynamic_wind_op.before, lexical, captures, depth + 1);
            collectCapturedResourceIds(op.dynamic_wind_op.thunk, lexical, captures, depth + 1);
            collectCapturedResourceIds(op.dynamic_wind_op.after, lexical, captures, depth + 1);
            break;
                        case AstRoute::Guard:
            for (uint64_t i = 0; i < op.guard_op.num_body_exprs; ++i)
                collectCapturedResourceIds(&op.guard_op.body[i], lexical, captures, depth + 1);
            lexical.emplace_back();
            if (op.guard_op.var_name) lexical.back().insert(op.guard_op.var_name);
            for (uint64_t i = 0; i < op.guard_op.num_clauses; ++i)
                collectCapturedResourceIds(&op.guard_op.clauses[i], lexical, captures, depth + 1);
            lexical.pop_back();
            break;
                        case AstRoute::Do: {
            // func = (bindings . (test . results)); variables = body
            std::vector<const eshkol_ast_t*> bindings;
            const eshkol_ast_t* test = nullptr;
            const eshkol_ast_t* results = nullptr;
            decomposeDo(op, &bindings, &test, &results);
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                    binding->cons_cell.cdr->type == ESHKOL_CONS)
                    collectCapturedResourceIds(binding->cons_cell.cdr->cons_cell.car, lexical, captures, depth + 1);
            lexical.emplace_back();
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS)
                    lexical.back().insert(getVarName(binding->cons_cell.car));
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                    binding->cons_cell.cdr->type == ESHKOL_CONS)
                    collectCapturedResourceIds(binding->cons_cell.cdr->cons_cell.cdr, lexical, captures, depth + 1);
            collectCapturedResourceIds(test, lexical, captures, depth + 1);
            collectCapturedResourceIds(results, lexical, captures, depth + 1);
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
                collectCapturedResourceIds(&op.call_op.variables[i], lexical, captures, depth + 1);
            lexical.pop_back();
            break;
        }
                        case AstRoute::The:
            collectCapturedResourceIds(op.the_op.expr, lexical, captures, depth + 1);
            break;
                        case AstRoute::OtherOperations:
            break;


        }
    }
}

void OwnershipAnalyzer::checkLambdaResourceCapture(const eshkol_ast_t* lambda,
                                    bool reject_callable_contract_captures) {
    if (!lambda || lambda->type != ESHKOL_OP ||
        lambda->operation.op != ESHKOL_LAMBDA_OP) return;
    std::vector<std::set<std::string>> lexical(1);
    for (uint64_t i = 0; i < lambda->operation.lambda_op.num_params; ++i)
        lexical.back().insert(getVarName(&lambda->operation.lambda_op.parameters[i]));
    if (lambda->operation.lambda_op.rest_param)
        lexical.back().insert(lambda->operation.lambda_op.rest_param);
    std::set<uint64_t> captures;
    capture_scan_truncated_ = false;
    captured_builtin_contracts_.clear();
    collectCapturedResourceIds(lambda->operation.lambda_op.body, lexical, captures);
    if (capture_scan_truncated_)
        reportResourceError("closure capture analysis exceeded the checked depth; closure effects are unsupported");
    if (reject_callable_contract_captures)
        for (const auto& name : captured_builtin_contracts_)
            reportResourceError("resource contract callable '" + name +
                "' is captured by a closure; closure effects are unsupported");
    for (uint64_t id : captures) {
        std::string name;
        VariableInfo* info = findBindingById(id, &name);
        if (!info) continue;
        if (info->resource_kind != ResourceKind::NONE) {
            reportResourceError(isBorrowed(id) || info->lent
                ? "borrowed resource '" + name + "' escapes through a closure"
                : "resource '" + name + "' is captured by a closure whose calls the checker "
                  "cannot see; closure effects are unsupported (call it directly, bind it to a "
                  "name, or pass it to a borrow scope)");
        } else if (info->callable_effect == CallableEffect::CONTINUATION) {
            if (hasTrackedResourceBinding())
                reportResourceError("continuation '" + name + "' is captured by a closure while "
                    "handles are open; the checker cannot follow a re-entry");
        } else if (info->callable_effect == CallableEffect::LOOP) {
            if (hasTrackedResourceBinding())
                reportResourceError("loop '" + name + "' is captured by a closure while handles "
                    "are open; the checker follows loops only through tail calls");
        } else if (reject_callable_contract_captures &&
                   info->callable_effect != CallableEffect::NONE &&
                   !(info->callable_effect == CallableEffect::USER_FUNCTION &&
                     classifyBinding(*info).cls == FnClass::Pure)) {
            reportResourceError("resource contract callable '" + name +
                "' is captured by a closure; closure effects are unsupported");
        }
    }
}

// ── do-loop and function shapes ─────────────────────────────────────
void OwnershipAnalyzer::collectTailNodes(const eshkol_ast_t* root, std::set<const eshkol_ast_t*>& out,
                          bool calls_only) {
    std::vector<const eshkol_ast_t*> pending{root};
    while (!pending.empty()) {
        const auto* node = pending.back();
        pending.pop_back();
        if (!node) continue;
        if (node->type != ESHKOL_OP) {
            if (!calls_only) out.insert(node);
            continue;
        }
        const auto& op = node->operation;
        if (isIfForm(node)) {
            pending.push_back(&op.call_op.variables[1]);
            if (op.call_op.num_vars == 3) pending.push_back(&op.call_op.variables[2]);
            continue;
        }
        {
            enum class AstRoute { Call, And, Sequence, Let, When, Cond, The, Borrow, OtherOperations };
            switch (eshkol::routeAstOperation(op.op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::And,
                    ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::When,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                    ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP,
                    ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP, ESHKOL_CASE_OP,
                    ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP,
                    ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP,
                    ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                    ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                    ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                    ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                    ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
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
                    ESHKOL_HOTT_OP
                >{}
            )) {
                case AstRoute::Call:
                out.insert(node);
                break;
                                case AstRoute::And:
                if (!calls_only) {
                    for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                        pending.push_back(&op.sequence_op.expressions[i]);
                    break;
                }
                [[fallthrough]];
                                case AstRoute::Sequence:
                if (op.sequence_op.num_expressions)
                    pending.push_back(&op.sequence_op.expressions[op.sequence_op.num_expressions - 1]);
                break;
                                case AstRoute::Let:
                if (op.op != ESHKOL_LET_OP || !op.let_op.name)
                    pending.push_back(op.let_op.body);
                break;
                                case AstRoute::When:
                if (op.call_op.num_vars > 1)
                    pending.push_back(&op.call_op.variables[op.call_op.num_vars - 1]);
                break;
                                case AstRoute::Cond:
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    const auto& clause = op.call_op.variables[i];
                    if (clause.type == ESHKOL_OP && clause.operation.op == ESHKOL_CALL_OP &&
                        clause.operation.call_op.num_vars)
                        pending.push_back(&clause.operation.call_op.variables[clause.operation.call_op.num_vars - 1]);
                }
                break;
                                case AstRoute::The:
                if (!calls_only) pending.push_back(op.the_op.expr);
                break;
                                case AstRoute::Borrow:
                if (!calls_only && op.borrow_op.num_body_exprs)
                    pending.push_back(&op.borrow_op.body[op.borrow_op.num_body_exprs - 1]);
                break;
                                case AstRoute::OtherOperations:
                if (!calls_only) out.insert(node);
                break;


            }
        }
    }
}

// ── function classification (no handle arguments) ───────────────────
OwnershipAnalyzer::FnClassResult OwnershipAnalyzer::classifyBinding(const VariableInfo& fn) {
    FnClassResult result;
    if (fn.callable_effect != CallableEffect::USER_FUNCTION || !fn.function_node) {
        if (fn.callable_effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
            result.cls = FnClass::Unknown;
            result.reason = fn.unknown_reason;
        } else if (fn.callable_effect != CallableEffect::NONE) {
            result.cls = (fn.callable_effect == CallableEffect::CONTRACT &&
                          !contractHasHandleEffect(fn.contract) && fn.contract &&
                          fn.contract->proc_args[0].index < 0)
                ? FnClass::Pure : FnClass::Relevant;
        }
        return result;
    }
    auto memo = classification_memo_.find(fn.function_node);
    if (memo != classification_memo_.end()) return memo->second;
    if (classification_in_progress_.count(fn.function_node)) return result;  // PURE assumption
    classification_in_progress_.insert(fn.function_node);
    int env_depth = findScopeIndexById(fn.function_scope_id);
    if (env_depth < 0) env_depth = 0;
    FunctionShape shape = functionShape(fn.function_node);
    std::vector<std::set<std::string>> lexical(1);
    for (uint64_t i = 0; i < shape.num_params; ++i)
        lexical.back().insert(getVarName(&shape.params[i]));
    if (shape.rest) lexical.back().insert(shape.rest);
    scanFunctionBody(shape.body, lexical, static_cast<size_t>(env_depth), result, false, 0);
    classification_in_progress_.erase(fn.function_node);
    classification_memo_[fn.function_node] = result;
    return result;
}

void OwnershipAnalyzer::classifyName(const std::string& name, bool call_position,
                      const std::vector<std::set<std::string>>& lexical, size_t env_depth,
                      FnClassResult& result) {
    if (result.cls == FnClass::Unknown) return;
    for (auto it = lexical.rbegin(); it != lexical.rend(); ++it)
        if (it->count(name)) return;
    static const std::set<std::string> keywords = {
        "if", "else", "=>", "begin", "quote", "lambda", "define", "set!", "let",
        "let*", "letrec", "cond", "and", "or", "when", "unless", "do", "case"};
    if (keywords.count(name)) return;
    VariableInfo* info = lookupVariableUpTo(name, env_depth);
    if (!info) {
        CallableEffect effect;
        const sr::Contract* contract;
        unresolvedCallable(name, &effect, &contract);
        if (effect == CallableEffect::TERMINAL_CONTROL) {
            // exit/error end the path: the caller's open handles matter.
            result.cls = FnClass::Relevant;
        } else if (effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
            result.cls = FnClass::Unknown;
            result.reason = "builtin '" + name + "' has no strict resource effect summary";
        } else if (effect == CallableEffect::CONTRACT && contractHasHandleEffect(contract)) {
            result.cls = FnClass::Relevant;
        }
        return;
    }
    if (info->is_verified_stdlib_primitive) return;
    if (info->resource_kind != ResourceKind::NONE) {
        result.cls = FnClass::Relevant;
        return;
    }
    switch (info->callable_effect) {
        case CallableEffect::NONE:
            return;
        case CallableEffect::TERMINAL_CONTROL:
            result.cls = FnClass::Relevant;
            return;
        case CallableEffect::CONTRACT:
            if (contractHasHandleEffect(info->contract) || !call_position)
                result.cls = FnClass::Relevant;
            return;
        case CallableEffect::USER_FUNCTION: {
            FnClassResult nested = classifyBinding(*info);
            if (nested.cls == FnClass::Unknown) {
                result = nested;
                if (result.reason.empty()) result.reason = "'" + name + "' has no proved effect";
            } else if (nested.cls == FnClass::Relevant) {
                result.cls = FnClass::Relevant;
            }
            return;
        }
        case CallableEffect::CONTINUATION:
        case CallableEffect::LOOP:
            result.cls = FnClass::Relevant;
            return;
        case CallableEffect::UNKNOWN_RESOURCE_EFFECT:
            if (call_position) {
                result.cls = FnClass::Unknown;
                result.reason = info->unknown_reason.empty()
                    ? "'" + name + "' has no proved resource effect" : info->unknown_reason;
            }
            return;
    }
}

void OwnershipAnalyzer::scanFunctionBody(const eshkol_ast_t* node, std::vector<std::set<std::string>>& lexical,
                          size_t env_depth, FnClassResult& result, bool call_position,
                          unsigned depth) {
    if (!node || result.cls == FnClass::Unknown) return;
    if (depth > 256) {
        result.cls = FnClass::Unknown;
        result.reason = "the function body is nested deeper than the checker follows";
        return;
    }
    auto scan = [&](const eshkol_ast_t* child, bool call = false) {
        scanFunctionBody(child, lexical, env_depth, result, call, depth + 1);
    };
    if (node->type == ESHKOL_VAR) {
        classifyName(getVarName(node), call_position, lexical, env_depth, result);
        return;
    }
    if (node->type == ESHKOL_CONS) {
        scan(node->cons_cell.car);
        scan(node->cons_cell.cdr);
        return;
    }
    if (node->type != ESHKOL_OP) return;
    const auto& op = node->operation;
    {
        enum class AstRoute { Call, If, And, Lambda, Define, Let, Set, Borrow, Move, Owned, Shared, WeakRef, The, WithRegion, Raise, CallCc, DynamicWind, Guard, Do, Quote, OtherOperations };
        switch (eshkol::routeAstOperation(op.op,
            eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
            eshkol::AstRouteGroup<AstRoute::If,
                ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::And,
                ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_SEQUENCE_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
            eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
            eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
            eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
            eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
            eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
            eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
            eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
            eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
            eshkol::AstRouteGroup<AstRoute::Quote,
                ESHKOL_QUOTE_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                ESHKOL_PROVIDE_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_TYPE_ANNOTATION_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                ESHKOL_DERIVATIVE_N_OP, ESHKOL_FORALL_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP,
                ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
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
                ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_HOTT_OP
            >{}
        )) {
            case AstRoute::Call:
            scan(op.call_op.func, true);
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i) scan(&op.call_op.variables[i]);
            return;
                        case AstRoute::If:
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i) scan(&op.call_op.variables[i]);
            return;
                        case AstRoute::And:
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                scan(&op.sequence_op.expressions[i]);
            return;
                        case AstRoute::Lambda:
            lexical.emplace_back();
            for (uint64_t i = 0; i < op.lambda_op.num_params; ++i)
                lexical.back().insert(getVarName(&op.lambda_op.parameters[i]));
            if (op.lambda_op.rest_param) lexical.back().insert(op.lambda_op.rest_param);
            scan(op.lambda_op.body);
            lexical.pop_back();
            return;
                        case AstRoute::Define:
            if (op.define_op.name) lexical.back().insert(op.define_op.name);
            if (op.define_op.is_external) {
                result.cls = FnClass::Unknown;
                result.reason = "it declares an external definition";
                return;
            }
            if (op.define_op.is_function) {
                lexical.emplace_back();
                for (uint64_t i = 0; i < op.define_op.num_params; ++i)
                    lexical.back().insert(getVarName(&op.define_op.parameters[i]));
                if (op.define_op.rest_param) lexical.back().insert(op.define_op.rest_param);
                scan(op.define_op.value);
                lexical.pop_back();
            } else {
                scan(op.define_op.value);
            }
            return;
                        case AstRoute::Let:
            lexical.emplace_back();
            if (op.op != ESHKOL_LET_OP && op.op != ESHKOL_LET_STAR_OP)
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i)
                    if (op.let_op.bindings[i].type == ESHKOL_CONS)
                        lexical.back().insert(getVarName(op.let_op.bindings[i].cons_cell.car));
            for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                const auto& binding = op.let_op.bindings[i];
                if (binding.type != ESHKOL_CONS) continue;
                scan(binding.cons_cell.cdr);
                if (op.op == ESHKOL_LET_STAR_OP)
                    lexical.back().insert(getVarName(binding.cons_cell.car));
            }
            if (op.op == ESHKOL_LET_OP) {
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i)
                    if (op.let_op.bindings[i].type == ESHKOL_CONS)
                        lexical.back().insert(getVarName(op.let_op.bindings[i].cons_cell.car));
                if (op.let_op.name) lexical.back().insert(op.let_op.name);
            }
            scan(op.let_op.body);
            lexical.pop_back();
            return;
                        case AstRoute::Set:
            if (op.set_op.name) {
                bool local = false;
                for (auto it = lexical.rbegin(); it != lexical.rend() && !local; ++it)
                    local = it->count(op.set_op.name) != 0;
                if (!local) {
                    VariableInfo* info = lookupVariableUpTo(op.set_op.name, env_depth);
                    if (info && (info->resource_kind != ResourceKind::NONE ||
                                 info->callable_effect != CallableEffect::NONE ||
                                 info->is_proven_callable))
                        result.cls = FnClass::Relevant;
                }
            }
            scan(op.set_op.value);
            return;
                        case AstRoute::Borrow:
            scan(op.borrow_op.value);
            for (uint64_t i = 0; i < op.borrow_op.num_body_exprs; ++i) scan(&op.borrow_op.body[i]);
            return;
                        case AstRoute::Move: scan(op.move_op.value); return;
                        case AstRoute::Owned: scan(op.owned_op.value); return;
                        case AstRoute::Shared: scan(op.shared_op.value); return;
                        case AstRoute::WeakRef: scan(op.weak_ref_op.value); return;
                        case AstRoute::The: scan(op.the_op.expr); return;
                        case AstRoute::WithRegion:
            for (uint64_t i = 0; i < op.with_region_op.num_body_exprs; ++i)
                scan(&op.with_region_op.body[i]);
            return;
                        case AstRoute::Raise:
            if (result.cls == FnClass::Pure) result.cls = FnClass::Relevant;
            scan(op.raise_op.exception);
            return;
                        case AstRoute::CallCc: scan(op.call_cc_op.proc); return;
                        case AstRoute::DynamicWind:
            scan(op.dynamic_wind_op.before);
            scan(op.dynamic_wind_op.thunk);
            scan(op.dynamic_wind_op.after);
            return;
                        case AstRoute::Guard:
            for (uint64_t i = 0; i < op.guard_op.num_body_exprs; ++i) scan(&op.guard_op.body[i]);
            lexical.emplace_back();
            if (op.guard_op.var_name) lexical.back().insert(op.guard_op.var_name);
            for (uint64_t i = 0; i < op.guard_op.num_clauses; ++i) scan(&op.guard_op.clauses[i]);
            lexical.pop_back();
            return;
                        case AstRoute::Do: {
            std::vector<const eshkol_ast_t*> bindings;
            const eshkol_ast_t* test = nullptr;
            const eshkol_ast_t* results = nullptr;
            decomposeDo(op, &bindings, &test, &results);
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                    binding->cons_cell.cdr->type == ESHKOL_CONS)
                    scan(binding->cons_cell.cdr->cons_cell.car);
            lexical.emplace_back();
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS)
                    lexical.back().insert(getVarName(binding->cons_cell.car));
            for (const auto* binding : bindings)
                if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                    binding->cons_cell.cdr->type == ESHKOL_CONS)
                    scan(binding->cons_cell.cdr->cons_cell.cdr);
            scan(test);
            if (results && results->type == ESHKOL_OP && results->operation.op == ESHKOL_CALL_OP)
                for (uint64_t i = 0; i < results->operation.call_op.num_vars; ++i)
                    scan(&results->operation.call_op.variables[i]);
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i) scan(&op.call_op.variables[i]);
            lexical.pop_back();
            return;
        }
                        case AstRoute::Quote:
            return;
                        case AstRoute::OtherOperations:
            result.cls = FnClass::Unknown;
            result.reason = "operator form " + std::to_string(static_cast<int>(op.op)) +
                " has no strict resource traversal summary";
            return;


        }
    }
}

// ── handle arguments ────────────────────────────────────────────────
OwnershipAnalyzer::ResourceKind OwnershipAnalyzer::useHandleArg(const eshkol_ast_t* argument, const sr::HandleArg& spec,
                              const std::string& operation, bool allow_error_union) {
    const std::string name = getVarName(argument);
    VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
    if (!info || info->resource_kind == ResourceKind::NONE) {
        if (spec.optional) return ResourceKind::NONE;  // a memory or current port
        if (name.empty()) {
            reportResourceError(operation + " requires a direct tracked resource owner variable");
        } else {
            reportResourceError(operation + " received an untracked value '" + name +
                "'; raw or container-derived resource IDs are unsupported");
        }
        return ResourceKind::NONE;
    }
    allowed_resource_use_nodes_.insert(argument);
    if (spec.retired) {
        if (!(spec.accepts & sr::bit(info->resource_kind)) ||
            info->resource_state != ResourceState::CLOSED) {
            reportResourceError(operation + " requires an already-closed socket identity; "
                "recovery cannot grant I/O authority or duplicate a ticket owner");
        }
        return info->resource_kind;
    }
    if (info->resource_state == ResourceState::CLOSED ||
        info->resource_state == ResourceState::CLOSED_OR_ERROR ||
        info->resource_state == ResourceState::MOVED ||
        info->resource_state == ResourceState::MAYBE_LIVE) {
        reportResourceError("use of closed or moved resource '" + name + "' in " + operation +
            " (use after close: the " + kindText(info->resource_kind) + " is " +
            stateText(info->resource_state) + ")");
        return info->resource_kind;
    }
    if (!allow_error_union && info->resource_state == ResourceState::ERROR_ONLY) {
        reportResourceError("resource operation " + operation +
            " is used on a failed acquisition '" + name + "'");
        return info->resource_kind;
    }
    if (!allow_error_union && info->resource_state == ResourceState::ERROR_OR_LIVE) {
        reportResourceError("resource '" + name + "' must be refined with " +
            sr::failureRefiner(sr::failureOf(info->resource_kind)) + " before " + operation);
        return info->resource_kind;
    }
    if (!(spec.accepts & sr::bit(info->resource_kind))) {
        reportResourceError("resource kind mismatch: " + operation + " expects " +
            acceptedText(spec.accepts) + ", got '" + name + "' (" +
            kindText(info->resource_kind) + ")");
    }
    return info->resource_kind;
}

void OwnershipAnalyzer::closeHandle(const eshkol_ast_t* argument, const sr::Contract& contract,
                     const std::string& operation) {
    const std::string name = getVarName(argument);
    VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
    if (!info || info->resource_kind == ResourceKind::NONE) {
        reportResourceError(operation +
            " requires a tracked resource owner; raw or forged integer IDs are unsupported");
        return;
    }
    allowed_resource_use_nodes_.insert(argument);
    if (!(contract.handle_args[0].accepts & sr::bit(info->resource_kind))) {
        reportResourceError("resource kind mismatch: " + operation + " expects " +
            acceptedText(contract.handle_args[0].accepts) + ", got '" + name + "' (" +
            kindText(info->resource_kind) + ")");
        return;
    }
    if (info->lent) {
        reportResourceError("cannot close borrowed resource '" + name +
            "' inside its borrow scope; the borrow scope closes it");
        return;
    }
    if (isBorrowed(info->binding_id)) {
        reportResourceError("cannot consume borrowed resource '" + name +
            "' (close while borrowed)");
        return;
    }
    if (info->resource_state == ResourceState::CLOSED ||
        info->resource_state == ResourceState::CLOSED_OR_ERROR) {
        reportResourceError("duplicate close of resource '" + name + "' (double close of a " +
            kindText(info->resource_kind) + ")");
        return;
    }
    if (info->resource_state == ResourceState::MOVED ||
        info->resource_state == ResourceState::MAYBE_LIVE) {
        reportResourceError("duplicate close or use after close of resource '" + name + "' (it is " +
            stateText(info->resource_state) + ")");
        return;
    }
    if (info->resource_state == ResourceState::ERROR_ONLY)
        return;  // failed acquisition owns no runtime handle
    info->resource_state = info->resource_state == ResourceState::ERROR_OR_LIVE
        ? ResourceState::CLOSED_OR_ERROR : ResourceState::CLOSED;
    info->state = State::MOVED;
}

// ── procedure arguments of higher-order contracts ───────────────────
void OwnershipAnalyzer::setupProcArgs(const eshkol_ast_t* node, const sr::Contract& contract,
                       ResourceKind lend_kind, std::vector<WorkItem>& work) {
    const auto& call = node->operation.call_op;
    for (const auto& spec : contract.proc_args) {
        if (spec.index < 0 || static_cast<uint64_t>(spec.index) >= call.num_vars) continue;
        const eshkol_ast_t* arg = &call.variables[spec.index];
        const bool lends_here = contract.role == sr::Role::LEND &&
                                spec.index == contract.proc_args[0].index;
        proc_arg_nodes_.insert(arg);
        if (arg->type == ESHKOL_OP && arg->operation.op == ESHKOL_LAMBDA_OP) {
            InlineLambda inline_info;
            inline_info.mode = spec.mode;
            inline_info.lend_kind = lends_here ? lend_kind : ResourceKind::NONE;
            inline_info.lender = contract.name;
            inline_lambdas_[arg] = inline_info;
            continue;
        }
        const std::string name = getVarName(arg);
        VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
        if (info && info->callable_effect == CallableEffect::USER_FUNCTION) {
            if (spec.mode == sr::ProcMode::THREAD) {
                if (classifyBinding(*info).cls != FnClass::Pure)
                    reportResourceError("thread body '" + name + "' uses handles or handle "
                        "operations; handles cannot cross a thread boundary in the checked fragment");
                continue;
            }
            PendingCall pending;
            pending.function = *info;
            pending.name = name;
            pending.mode = spec.mode;
            if (lends_here) {
                ArgHandle lent;
                lent.index = 0;
                lent.kind = lend_kind;
                lent.state = ResourceState::LIVE;
                lent.lent = true;
                lent.name = "the handle lent by " + std::string(contract.name);
                pending.handles.push_back(lent);
                pending.lender = &contract;
            }
            const uint64_t id = next_frame_id_++;
            pending_procs_[id] = std::move(pending);
            WorkItem apply = WorkItem::marker(WorkItem::Kind::USER_CALL_APPLY, node, id);
            apply.flag = true;  // a procedure argument, not the call itself
            work.push_back(apply);
            continue;
        }
        if (info && info->callable_effect == CallableEffect::CONTRACT && info->contract) {
            if (info->contract->role == sr::Role::CLOSE && lends_here)
                reportResourceError(std::string(contract.name) + " closes the handle it lends; passing " +
                    name + " would close it twice");
            else if (info->contract->role != sr::Role::SAFE &&
                     info->contract->role != sr::Role::OBSERVE)
                reportResourceError("resource contract callable escapes through '" +
                    std::string(contract.name) + "'");
            continue;
        }
        if (!info && !name.empty()) {
            CallableEffect effect;
            const sr::Contract* builtin;
            unresolvedCallable(name, &effect, &builtin);
            if (effect == CallableEffect::CONTRACT && builtin) {
                if (builtin->role == sr::Role::CLOSE && lends_here)
                    reportResourceError(std::string(contract.name) + " closes the handle it lends; passing " +
                        name + " would close it twice");
                else if (builtin->role != sr::Role::SAFE && builtin->role != sr::Role::OBSERVE)
                    reportResourceError("resource contract callable escapes through '" +
                        std::string(contract.name) + "'");
                continue;
            }
            if (effect == CallableEffect::NONE) continue;
        }
        if (lends_here || hasTrackedResourceBinding()) {
            reportResourceError("the procedure passed to " + std::string(contract.name) +
                " is computed; the checker cannot see its effect on open handles "
                "(pass a lambda or a named function)");
        }
    }
}

// ── user function calls ─────────────────────────────────────────────
void OwnershipAnalyzer::handleUserCall(const eshkol_ast_t* node, const Callee& callee,
                        std::vector<WorkItem>& work) {
    const auto& call = node->operation.call_op;
    PendingCall pending;
    pending.function = *callee.binding;
    pending.name = callee.name;
    std::set<uint64_t> seen;
    for (uint64_t i = 0; i < call.num_vars; ++i) {
        const eshkol_ast_t* arg = &call.variables[i];
        const std::string name = getVarName(arg);
        VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
        if (info && info->resource_kind != ResourceKind::NONE) {
            allowed_resource_use_nodes_.insert(arg);
            if (!seen.insert(info->binding_id).second) {
                reportResourceError("handle '" + name + "' is passed twice to '" + callee.name +
                    "'; two parameters cannot own one handle");
                continue;
            }
            ArgHandle handle;
            handle.index = static_cast<size_t>(i);
            handle.caller_id = info->binding_id;
            handle.name = name;
            pending.handles.push_back(handle);
            continue;
        }
        if (info && info->is_proven_callable && info->callable_effect != CallableEffect::NONE) {
            FnClassResult cls = classifyBinding(*info);
            if (cls.cls != FnClass::Pure) {
                reportResourceError("procedure '" + name + "' is passed as a value to '" + callee.name +
                    "' but uses handles or handle operations; the checker follows handle effects "
                    "only through direct calls and borrow scopes");
            } else {
                pending.pure_callables.insert(static_cast<size_t>(i));
                proc_arg_nodes_.insert(arg);
            }
            continue;
        }
        if (arg->type == ESHKOL_OP && arg->operation.op == ESHKOL_LAMBDA_OP) {
            if (!named_lambda_nodes_.count(arg)) {
                // A closure handed to a user function is a value the callee may keep.
                named_lambda_nodes_.insert(arg);
                checkLambdaResourceCapture(arg);
            }
            continue;
        }
        if (expressionProducesResourceValue(arg) && factoryKindOfCall(arg) == ResourceKind::NONE)
            reportResourceError("resource value escapes through call to '" + callee.name + "'");
    }
    const bool flow = !pending.handles.empty() || classifyBinding(*callee.binding).cls == FnClass::Relevant;
    if (!flow) {
        FnClassResult cls = classifyBinding(*callee.binding);
        if (cls.cls == FnClass::Unknown)
            reportResourceError("call to '" + callee.name + "' is unsupported in strict mode: " +
                (cls.reason.empty() ? "its effect is not proved" : cls.reason));
        if (fn_ && fn_->return_nodes.count(node)) fn_->returned_value = true;
        return;
    }
    const uint64_t id = next_frame_id_++;
    pending_procs_[id] = std::move(pending);
    work.push_back(WorkItem::marker(WorkItem::Kind::USER_CALL_APPLY, node, id));
}

std::string OwnershipAnalyzer::summaryKey(const VariableInfo& fn, int env_depth,
                           const std::vector<ArgHandle>& handles,
                           const std::set<size_t>& pure_callables) const {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(fn.function_node)) + "|" +
                      std::to_string(env_depth) + "|" + std::to_string(callable_epoch_) + "|" +
                      ((handler_depth_ > 0 || hasHandlerFrame()) ? "h" : "-") + "|";
    for (int i = 0; i <= env_depth && i < static_cast<int>(scope_stack_.size()); ++i) {
        for (const auto& entry : scope_stack_[i].variables) {
            const auto& v = entry.second;
            if (v.resource_kind == ResourceKind::NONE) continue;
            auto borrow = borrowed_counts_.find(v.binding_id);
            key += std::to_string(v.binding_id) + ":" +
                   std::to_string(static_cast<int>(v.resource_kind)) + ":" +
                   std::to_string(static_cast<int>(v.resource_state)) + ":" +
                   std::to_string(borrow == borrowed_counts_.end() ? 0 : borrow->second) +
                   (v.lent ? "l" : "") + ",";
        }
    }
    key += "|";
    for (const auto& h : handles)
        key += std::to_string(h.index) + ":" + std::to_string(static_cast<int>(h.kind)) + ":" +
               std::to_string(static_cast<int>(h.state)) + (h.borrowed ? "b" : "") +
               (h.lent ? "l" : "") + ",";
    key += "|";
    for (size_t index : pure_callables) key += std::to_string(index) + ",";
    return key;
}

OwnershipAnalyzer::SavedContext OwnershipAnalyzer::saveContext() const {
    SavedContext saved;
    saved.scopes = scope_stack_;
    saved.borrows = borrowed_counts_;
    saved.dead = dead_;
    saved.frames = frames_;
    saved.handler_depth = handler_depth_;
    saved.fn = fn_;
    saved.effects = active_resource_effects_enabled_;
    saved.markers = body_markers_;
    return saved;
}

void OwnershipAnalyzer::restoreContext(SavedContext& saved) {
    scope_stack_ = std::move(saved.scopes);
    borrowed_counts_ = std::move(saved.borrows);
    dead_ = saved.dead;
    frames_ = std::move(saved.frames);
    handler_depth_ = saved.handler_depth;
    fn_ = saved.fn;
    active_resource_effects_enabled_ = saved.effects;
    body_markers_ = std::move(saved.markers);
}

void OwnershipAnalyzer::checkCallerHandlesAtProgramEnd(const PendingCall& pending, const Summary& summary) {
    if (dead_ || !(summary.may_exit || summary.may_raise_unhandled)) return;
    if (fn_) {
        fn_->may_exit = fn_->may_exit || summary.may_exit;
        fn_->may_raise_unhandled = fn_->may_raise_unhandled || summary.may_raise_unhandled;
    }
    // The callee already checked its parameters and the scopes it closes
    // over; only the caller's own deeper scopes are left.
    std::set<uint64_t> passed;
    for (const auto& handle : pending.handles) passed.insert(handle.caller_id);
    const int env_depth = std::max(0, findScopeIndexById(pending.function.function_scope_id));
    for (size_t i = static_cast<size_t>(env_depth) + 1; i < scope_stack_.size(); ++i)
        for (const auto& entry : scope_stack_[i].variables) {
            const auto& info = entry.second;
            if (info.resource_kind == ResourceKind::NONE || info.lent || passed.count(info.binding_id) ||
                !isLiveResourceState(info.resource_state))
                continue;
            reportResourceError("call to '" + pending.name + "' may " +
                (summary.may_exit ? std::string("end the process") : std::string("raise with no handler")) +
                " while resource '" + entry.first + "' may still be live");
        }
}

void OwnershipAnalyzer::applySummary(const eshkol_ast_t* node, const PendingCall& pending, const Summary& summary) {
    checkCallerHandlesAtProgramEnd(pending, summary);
    for (const auto& entry : summary.env_post) {
        VariableInfo* target = findBindingById(entry.first);
        if (target) copyMutable(*target, entry.second);
    }
    for (const auto& post : summary.param_post) {
        for (const auto& handle : pending.handles) {
            if (handle.index != post.index) continue;
            if (handle.caller_id == 0) {
                if (post.resource_state != ResourceState::LIVE && !summary.dead)
                    reportResourceError("'" + pending.name + "' does not leave " + handle.name +
                        " open; a borrow scope closes its handle itself");
                continue;
            }
            VariableInfo* target = findBindingById(handle.caller_id);
            if (!target) continue;
            target->resource_kind = post.resource_kind;
            target->resource_state = post.resource_state;
            target->moved_from_state = post.moved_from_state;
            target->state = post.state;
        }
    }
    if (pending.mode == sr::ProcMode::MANY) {
        bool changes = false;
        for (const auto& entry : summary.env_post)
            if (entry.second.resource_kind != ResourceKind::NONE) changes = true;
        if (changes)
            reportResourceError("procedure '" + pending.name + "' runs zero or more times but "
                "changes the state of a handle; it must leave every handle as it found it");
    }
    if (!node) {
        if (summary.returns_handle)
            reportResourceError("procedure '" + pending.name + "' returns an owned handle to a "
                "higher-order operation that does not track it");
        if (summary.dead) dead_ = true;
        return;
    }
    if (summary.returns_handle) {
        last_call_result_[node] = {summary.return_kind, summary.return_state};
        auto bind = pending_bind_.find(node);
        if (bind != pending_bind_.end()) {
            VariableInfo* target = findBindingById(bind->second);
            if (target) {
                target->resource_kind = summary.return_kind;
                target->resource_state = summary.return_state;
                target->resource_alias = pending.name;
            }
        }
        if (fn_ && fn_->return_nodes.count(node)) {
            recordReturnedHandle(summary.return_kind, summary.return_state);
        } else if (bind == pending_bind_.end() && !let_init_nodes_.count(node)) {
            reportResourceError("factory result from '" + pending.name +
                "' must be bound directly to one lexical owner");
        }
    } else if (fn_ && fn_->return_nodes.count(node)) {
        fn_->returned_value = true;
    }
    if (summary.dead) dead_ = true;
}

void OwnershipAnalyzer::recordReturnedHandle(ResourceKind kind, ResourceState state) {
    if (!fn_ || dead_) return;
    if (fn_->returned_handle && fn_->return_kind != kind) fn_->return_conflict = true;
    if (fn_->returned_handle)
        fn_->return_state = joinResourceState(fn_->return_state, state);
    else
        fn_->return_state = state;
    fn_->returned_handle = true;
    fn_->return_kind = kind;
}

void OwnershipAnalyzer::applyPendingUserCall(const WorkItem& item) {
    auto it = pending_procs_.find(item.branch_id);
    if (it == pending_procs_.end()) return;
    PendingCall pending = std::move(it->second);
    pending_procs_.erase(it);
    if (dead_) return;
    // Argument handles are read after the arguments were evaluated.
    for (auto& handle : pending.handles) {
        if (handle.caller_id == 0) continue;
        std::string name;
        VariableInfo* info = findBindingById(handle.caller_id, &name);
        if (!info) continue;
        handle.kind = info->resource_kind;
        handle.state = info->resource_state;
        handle.borrowed = isBorrowed(info->binding_id) || info->lent;
        handle.lent = false;
        if (info->resource_state == ResourceState::CLOSED ||
            info->resource_state == ResourceState::CLOSED_OR_ERROR ||
            info->resource_state == ResourceState::MOVED ||
            info->resource_state == ResourceState::MAYBE_LIVE) {
            reportResourceError("use of closed or moved resource '" + name + "' in call to '" +
                pending.name + "' (use after close: the " + kindText(info->resource_kind) +
                " is " + stateText(info->resource_state) + ")");
            return;
        }
    }
    Summary summary = analyzeFunctionCall(pending.function, pending.name, pending.handles,
                                          pending.pure_callables);
    if (item.flag) {
        // a procedure argument of a borrow scope or higher-order builtin
        applySummary(nullptr, pending, summary);
        return;
    }
    applySummary(item.ast, pending, summary);
    recordRaisePoint("an exception raised inside '" + pending.name + "'");
}

// ── contract calls ──────────────────────────────────────────────────
void OwnershipAnalyzer::handleContractCall(const eshkol_ast_t* node, const sr::Contract& contract,
                            const std::string& function_name, std::vector<WorkItem>& work) {
    const auto& call = node->operation.call_op;
    auto arg = [&](int8_t index) -> const eshkol_ast_t* {
        return index >= 0 && static_cast<uint64_t>(index) < call.num_vars
            ? &call.variables[index] : nullptr;
    };
    if (contract.may_raise) recordRaisePoint("an exception raised by " + function_name);
    switch (contract.role) {
        case sr::Role::FACTORY: {
            const bool returned = fn_ && fn_->return_nodes.count(node);
            if (!accepted_factory_nodes_.count(node) && !returned) {
                reportResourceError("factory result from '" + function_name +
                    "' must be bound directly to one lexical owner");
            }
            for (const auto& spec : contract.handle_args)
                if (const eshkol_ast_t* handle = arg(spec.index)) {
                    useHandleArg(handle, spec, function_name);
                    if (spec.consumed) moveHandleOwner(handle, function_name, spec.retired);
                }
            if (contract.proc_args[0].index >= 0)
                setupProcArgs(node, contract, ResourceKind::NONE, work);
            if (returned) recordReturnedHandle(contract.produces, initialFactoryState(contract.produces));
            return;
        }
        case sr::Role::TRANSITION:
            for (const auto& spec : contract.handle_args)
                if (const eshkol_ast_t* handle = arg(spec.index)) {
                    useHandleArg(handle, spec, function_name);
                    VariableInfo* info = lookupVariable(getVarName(handle));
                    if (info && info->resource_state == ResourceState::LIVE &&
                        (spec.accepts & sr::bit(info->resource_kind)))
                        info->resource_kind = contract.produces;
                }
            break;
        case sr::Role::UNSUPPORTED:
            reportResourceError(function_name +
                ": ownership of aggregate cleanup records is unsupported in this profile");
            break;
        case sr::Role::CLOSE:
            if (const eshkol_ast_t* handle = arg(contract.handle_args[0].index))
                closeHandle(handle, contract, function_name);
            break;
        case sr::Role::OBSERVE:
            for (const auto& spec : contract.handle_args)
                if (const eshkol_ast_t* handle = arg(spec.index))
                    useHandleArg(handle, spec, function_name);
            if (contract.proc_args[0].index >= 0)
                setupProcArgs(node, contract, ResourceKind::NONE, work);
            break;
        case sr::Role::ERROR_PREDICATE:
        case sr::Role::ERROR_OBSERVE: {
            const eshkol_ast_t* value = arg(0);
            VariableInfo* info = value ? lookupVariable(getVarName(value)) : nullptr;
            if (info && info->resource_kind != ResourceKind::NONE) {
                allowed_resource_use_nodes_.insert(value);
                if (sr::failureOf(info->resource_kind) != contract.family)
                    reportResourceError(function_name + " cannot refine '" + getVarName(value) +
                        "', a " + kindText(info->resource_kind) + "; its failures are refined by " +
                        sr::failureRefiner(sr::failureOf(info->resource_kind)));
                else if (contract.role == sr::Role::ERROR_OBSERVE &&
                         info->resource_state != ResourceState::ERROR_ONLY)
                    reportResourceError(function_name + " requires the error branch of an acquisition");
            }
            break;
        }
        case sr::Role::LEND: {
            ResourceKind lent = contract.produces;
            // A handle the scope only reads stays with its owner; one the
            // scope takes over moves, because the scope's own close is from
            // then on the single close site for it.
            for (const auto& spec : contract.handle_args) {
                if (contract.consumes_handle && spec.index == contract.handle_args[0].index)
                    continue;
                if (const eshkol_ast_t* handle = arg(spec.index)) {
                    useHandleArg(handle, spec, function_name);
                    if (spec.consumed) moveHandleOwner(handle, function_name, spec.retired);
                }
            }
            if (contract.consumes_handle) {
                const eshkol_ast_t* handle = arg(contract.handle_args[0].index);
                const std::string name = getVarName(handle);
                VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
                lent = handle ? useHandleArg(handle, contract.handle_args[0], function_name)
                              : ResourceKind::NONE;
                if (info && info->resource_kind != ResourceKind::NONE) {
                    if (info->lent || isBorrowed(info->binding_id)) {
                        reportResourceError("cannot pass borrowed resource '" + name + "' to " +
                            function_name + ", which closes it");
                    } else if (info->resource_state == ResourceState::LIVE) {
                        info->moved_from_state = ResourceState::LIVE;
                        info->resource_state = ResourceState::MOVED;
                        info->state = State::MOVED;
                        WorkItem after = WorkItem::marker(WorkItem::Kind::CALL_AFTER, node,
                                                          info->binding_id);
                        after.flag = true;  // close the consumed owner after the loan
                        work.push_back(after);
                    }
                }
            }
            if (contract.proc_args[0].index >= 0)
                setupProcArgs(node, contract, lent, work);
            if (fn_ && fn_->return_nodes.count(node)) fn_->returned_value = true;
            return;
        }
        case sr::Role::SAFE:
            if (contract.proc_args[0].index >= 0)
                setupProcArgs(node, contract, ResourceKind::NONE, work);
            break;
    }
    if (fn_ && fn_->return_nodes.count(node)) fn_->returned_value = true;
}

void OwnershipAnalyzer::checkPlainCallArguments(const eshkol_ast_t* node, const std::string& function_name) {
    const auto& call = node->operation.call_op;
    for (uint64_t i = 0; i < call.num_vars; ++i) {
        const eshkol_ast_t* arg = &call.variables[i];
        // Handle arguments the contract accepted, and procedure
        // arguments it runs inline, are not escapes.
        if (proc_arg_nodes_.count(arg) || allowed_resource_use_nodes_.count(arg)) continue;
        if (expressionProducesResourceValue(arg)) {
            reportResourceError("resource value escapes through unsupported call '" +
                function_name + "'");
            return;
        }
        if (expressionContainsCallableContract(arg)) {
            reportResourceError("resource contract callable escapes through '" +
                function_name + "'");
            return;
        }
    }
}

void OwnershipAnalyzer::handleContinuationCall(const eshkol_ast_t* node, const Callee& callee) {
    Frame* target = findFrame(callee.binding->frame_id);
    if (!target) {
        if (hasTrackedResourceBinding())
            reportResourceError("continuation '" + callee.name + "' is invoked outside the dynamic "
                "extent the checker follows while handles are open");
        dead_ = true;
        return;
    }
    routeEscape(snapshot(), callee.binding->frame_id, "continuation '" + callee.name + "'");
    dead_ = true;
    (void)node;
}

void OwnershipAnalyzer::routeEscape(Snapshot state, uint64_t target_id, const std::string& reason) {
    for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
        if (it->id == target_id) {
            addExit(*it, std::move(state), reason);
            return;
        }
        if (it->kind == FrameKind::WIND) {
            it->escape_targets.insert(target_id);
            addExit(*it, std::move(state), reason);
            return;
        }
    }
}

void OwnershipAnalyzer::handleLoopCall(const eshkol_ast_t* node, const Callee& callee,
                        std::vector<WorkItem>& work) {
    Frame* frame = findFrame(callee.binding->frame_id);
    const bool tail = frame && frame->tail_calls.count(node) && &frames_.back() == frame;
    if (tail) {
        work.push_back(WorkItem::marker(WorkItem::Kind::LOOP_BACKEDGE, node, frame->id));
        return;
    }
    if ((frame && !frame->entry_states.empty()) || hasTrackedResourceBinding())
        reportResourceError("call to loop '" + callee.name + "' is not in tail position; the "
            "checker follows loops through tail calls only while handles are in scope");
}

void OwnershipAnalyzer::checkBackEdge(const Frame& frame, const std::string& what) {
    if (dead_) return;
    for (const auto& entry : frame.entry_states) {
        std::string name;
        VariableInfo* info = findBindingById(entry.first, &name);
        if (!info) continue;
        if (info->resource_kind != frame.entry_kinds.at(entry.first))
            reportResourceError(what + " changes the protocol kind of handle '" + name +
                "' on its back edge; every iteration must leave a handle as it found it");
        if (info->resource_state != entry.second)
            reportResourceError(what + " leaves handle '" + name + "' " +
                stateText(info->resource_state) + " on its back edge, but it was " +
                stateText(entry.second) + " when the loop started; every iteration must leave "
                "a handle as it found it");
    }
    for (size_t i = frame.depth; i < scope_stack_.size(); ++i) {
        for (const auto& entry : scope_stack_[i].variables) {
            const auto& info = entry.second;
            if (frame.entry_states.count(info.binding_id) || info.lent) continue;
            if (info.resource_kind != ResourceKind::NONE && isLiveResourceState(info.resource_state))
                reportResourceError("handle '" + entry.first + "' acquired in an iteration of " +
                    what + " is still open when the next iteration starts");
        }
    }
    if (borrowed_counts_ != frame.entry_borrows)
        reportResourceError(what + " starts its next iteration inside a borrow scope");
}

void OwnershipAnalyzer::processResourceCall(const eshkol_ast_t* node, std::vector<WorkItem>& work) {
    if (!strict_resources_ || !active_resource_effects_enabled_ || !node ||
        node->type != ESHKOL_OP || node->operation.op != ESHKOL_CALL_OP) return;
    const auto& call = node->operation.call_op;
    if (call.func && call.func->type == ESHKOL_VAR) call_position_nodes_.insert(call.func);
    if (call.func && call.func->type == ESHKOL_OP &&
        call.func->operation.op == ESHKOL_LAMBDA_OP) {
        // ((lambda (x ...) body) arg ...): the body runs once, here.
        for (uint64_t i = 0; i < call.num_vars; ++i)
            if (expressionProducesResourceValue(&call.variables[i]))
                reportResourceError("pass a handle to a named procedure or bind it with let; an "
                    "immediately applied lambda does not take handle arguments");
        InlineLambda inline_info;
        inline_info.mode = sr::ProcMode::ONCE;
        inline_lambdas_[call.func] = inline_info;
        return;
    }
    Callee callee = resolveCallee(call.func);
    const std::string& function_name = callee.name;
    if (function_name == "not" && !callee.binding) {
        uint64_t binding_id = 0;
        bool true_is_error = false;
        if (conditionRefinement(node, &binding_id, &true_is_error)) {
            const auto* value = &call.variables[0];
            if (value->type == ESHKOL_VAR) allowed_resource_use_nodes_.insert(value);
            return;
        }
    }
    if (function_name.empty()) {
        if (hasTrackedResourceBinding())
            reportResourceError("call through a computed procedure while handles are open; the "
                "checker cannot see its effect");
        else if (call.func && expressionContainsCallableContract(call.func))
            reportResourceError("call through a computed procedure that may carry a handle contract");
        recordRaisePoint("an exception raised by a computed call");
        return;
    }
    switch (callee.effect) {
        case CallableEffect::CONTRACT:
            if (callee.contract) handleContractCall(node, *callee.contract, function_name, work);
            checkPlainCallArguments(node, function_name);
            break;
        case CallableEffect::USER_FUNCTION:
            recordRaisePoint("an exception raised inside '" + function_name + "'");
            handleUserCall(node, callee, work);
            break;
        case CallableEffect::CONTINUATION:
            checkPlainCallArguments(node, function_name);
            handleContinuationCall(node, callee);
            break;
        case CallableEffect::LOOP:
            handleLoopCall(node, callee, work);
            break;
        case CallableEffect::TERMINAL_CONTROL: {
            WorkItem after = WorkItem::marker(WorkItem::Kind::TERMINAL_AFTER, node, 0);
            after.name = function_name;
            after.flag = callee.binding ? callee.binding->is_exit : function_name == "exit";
            work.push_back(after);
            break;
        }
        case CallableEffect::UNKNOWN_RESOURCE_EFFECT:
            reportResourceError("untrusted FFI or raw resource operation '" + function_name +
                "' is unsupported in strict mode" +
                (callee.binding && !callee.binding->unknown_reason.empty()
                     ? " (" + callee.binding->unknown_reason + ")" : std::string()));
            break;
        case CallableEffect::NONE:
            if (callee.binding && !callee.binding->is_proven_callable &&
                !callee.binding->is_verified_stdlib_primitive) {
                reportResourceError("callable value '" + function_name +
                    "' has no proved resource-effect provenance");
                break;
            }
            if (!callee.binding && isRawResourceBuiltin(function_name)) {
                reportResourceError("untrusted FFI or raw resource operation '" + function_name +
                    "' is unsupported in strict mode");
                break;
            }
            if (!callee.binding && !isKnownResourceSafeBuiltin(function_name)) {
                reportResourceError("builtin '" + function_name +
                    "' has no strict resource effect summary and is unsupported");
                break;
            }
            checkPlainCallArguments(node, function_name);
            recordRaisePoint("an exception raised by " + function_name);
            if (fn_ && fn_->return_nodes.count(node)) fn_->returned_value = true;
            break;
    }
    if (!dead_ && (hasHandlerFrame() || handler_depth_ > 0) &&
        callee.effect == CallableEffect::CONTRACT && callee.contract && callee.contract->may_raise) {
        WorkItem after = WorkItem::marker(WorkItem::Kind::CALL_AFTER, node, 0);
        after.name = function_name;
        work.push_back(after);
    }
}


} // namespace ownership_detail
} // namespace eshkol
