#include "ownership_internal.h"

namespace eshkol {
namespace ownership_detail {

// ── alias and escape checking ───────────────────────────────────────
void OwnershipAnalyzer::prepareAliasTracking(const std::vector<eshkol_ast_t>& asts, const OwnershipBindings* globals) {
    alias_tracking_ = false;
    bool active = false;
    if (globals)
        for (const auto& entry : *globals)
            active = active || entry.second.owner || !entry.second.reaches.empty();
    for (size_t i = 0; !active && i < asts.size(); ++i) active = containsOwnershipForm(&asts[i]);
    if (!globals && (!active || !follow_branches_)) return;
    record_procs_ = true;
    if (globals)
        for (const auto& entry : *globals)
            if (!entry.second.scoped_out) global_names_.insert(entry.first);
    std::map<std::string, int> definitions;
    std::set<std::string> assigned;
    std::vector<const eshkol_ast_t*> pending;
    for (const auto& ast : asts) pending.push_back(&ast);
    while (!pending.empty()) {
        const eshkol_ast_t* form = pending.back();
        pending.pop_back();
        if (!form || form->type != ESHKOL_OP) continue;
        if (form->operation.op == ESHKOL_SEQUENCE_OP) {
            for (uint64_t i = 0; i < form->operation.sequence_op.num_expressions; ++i)
                pending.push_back(&form->operation.sequence_op.expressions[i]);
            continue;
        }
        if (form->operation.op != ESHKOL_DEFINE_OP || !form->operation.define_op.name) continue;
        const auto& define = form->operation.define_op;
        const std::string name = define.name;
        ++definitions[name];
        global_names_.insert(name);
        if (define.is_external) external_names_.insert(name);
        else if (define.is_function) global_procs_[name] = form;
        else if (isLambdaNode(define.value)) global_procs_[name] = define.value;
        if (!currentScope().variables.count(name) && !predeclared_.count(name)) {
            const uint64_t id = next_binding_id_++;
            predeclared_[name] = id;
            predeclared_names_[id] = name;
        }
        auto pre = predeclared_.find(name);
        if (pre != predeclared_.end() && !define.is_function && transfersOwnership(define.value))
            future_owners_.insert(pre->second);
    }
    std::vector<const eshkol_ast_t*> walk;
    for (const auto& ast : asts) walk.push_back(&ast);
    while (!walk.empty()) {
        const eshkol_ast_t* node = walk.back();
        walk.pop_back();
        if (!node) continue;
        if (node->type == ESHKOL_OP && node->operation.op == ESHKOL_SET_OP && node->operation.set_op.name)
            assigned.insert(node->operation.set_op.name);
        forEachChildExpr(node, [&](const eshkol_ast_t* child) { walk.push_back(child); });
    }
    for (const auto& [name, count] : definitions)
        if (count > 1 || assigned.count(name)) global_procs_.erase(name);
    for (const auto& name : assigned)
        if (VariableInfo* session = lookupVariable(name)) session->summary = nullptr;
    alias_tracking_ = active && follow_branches_;
}

bool OwnershipAnalyzer::shadowed(const std::string& name) const {
    for (const auto& names : shadows_)
        if (names.count(name)) return true;
    return false;
}

uint64_t OwnershipAnalyzer::resolveName(const std::string& name) {
    if (name.empty() || shadowed(name)) return 0;
    if (VariableInfo* info = lookupVariable(name)) return info->binding_id;
    auto pre = predeclared_.find(name);
    return pre == predeclared_.end() ? 0 : pre->second;
}

bool OwnershipAnalyzer::isBuiltinName(const std::string& name) {
    if (name.empty() || shadowed(name)) return false;
    if (external_names_.count(name)) return true;
    return !resolveName(name) && !global_names_.count(name);
}

bool OwnershipAnalyzer::viewBinding(uint64_t id, BindingView& view) {
    static const Reach none;
    std::string name;
    if (VariableInfo* info = findBindingById(id, &name)) {
        view = {name, info->state, info->is_owned_binding || future_owners_.count(id) != 0,
                &info->reaches};
        return true;
    }
    auto out = scoped_out_.find(id);
    if (out != scoped_out_.end()) {
        view = {out->second.name, out->second.state, out->second.owner, &out->second.reaches};
        return true;
    }
    auto pre = predeclared_names_.find(id);
    if (pre != predeclared_names_.end()) {
        view = {pre->second, State::UNOWNED, future_owners_.count(id) != 0, &none};
        return true;
    }
    return false;
}

std::vector<OwnershipAnalyzer::BindingView> OwnershipAnalyzer::reachedOwners(const Reach& seeds, uint64_t self) {
    std::vector<BindingView> owners;
    std::set<uint64_t> seen;
    std::vector<uint64_t> pending(seeds.begin(), seeds.end());
    while (!pending.empty()) {
        const uint64_t id = pending.back();
        pending.pop_back();
        if (!seen.insert(id).second) continue;
        BindingView view;
        if (!viewBinding(id, view)) continue;
        if (view.owner && id != self) owners.push_back(view);
        for (uint64_t next : *view.reaches) pending.push_back(next);
    }
    return owners;
}

void OwnershipAnalyzer::allVisibleOwners(Reach& out) const {
    for (const auto& scope : scope_stack_)
        for (const auto& entry : scope.variables)
            if (entry.second.is_owned_binding) out.insert(entry.second.binding_id);
    for (const auto& entry : scoped_out_)
        if (entry.second.owner) out.insert(entry.first);
    out.insert(future_owners_.begin(), future_owners_.end());
}

void OwnershipAnalyzer::reachOf(const eshkol_ast_t* e, Reach& out, unsigned depth) {
    if (!e) return;
    if (depth > 2048) {
        allVisibleOwners(out);
        return;
    }
    if (e->type == ESHKOL_VAR) {
        if (const uint64_t id = resolveName(getVarName(e))) out.insert(id);
        return;
    }
    if (e->type == ESHKOL_OP) {
        const auto& op = e->operation;
        {
            enum class AstRoute { Quote, Lambda, Let, Move, Call, OtherOperations };
            switch (eshkol::routeAstOperation(op.op,
                eshkol::AstRouteGroup<AstRoute::Quote,
                    ESHKOL_QUOTE_OP, ESHKOL_SET_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_DEFINE_OP,
                    ESHKOL_SEQUENCE_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_AND_OP,
                    ESHKOL_OR_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP,
                    ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP,
                    ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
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
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP,
                    ESHKOL_HOTT_OP
                >{}
            )) {
                case AstRoute::Quote:
                return;
                                case AstRoute::Lambda:
                mentionsOf(e, out, depth + 1);
                return;
                                case AstRoute::Let:
                visitBinder(e, [&](const eshkol_ast_t* child) { reachOf(child, out, depth + 1); });
                return;
                                case AstRoute::Move:
                if (op.move_op.value && op.move_op.value->type == ESHKOL_VAR) {
                    const std::string source = getVarName(op.move_op.value);
                    if (VariableInfo* moved = shadowed(source) ? nullptr : lookupVariable(source))
                        out.insert(moved->reaches.begin(), moved->reaches.end());
                    return;
                }
                break;
                                case AstRoute::Call:
                if (!isIfForm(e) && op.call_op.func && op.call_op.func->type == ESHKOL_VAR) {
                    const std::string head = getVarName(op.call_op.func);
                    if (isScalarResultBuiltin(head) && isBuiltinName(head)) return;
                }
                break;
                                case AstRoute::OtherOperations:
                break;


            }
        }
    }
    forEachChildExpr(e, [&](const eshkol_ast_t* child) { reachOf(child, out, depth + 1); });
}

void OwnershipAnalyzer::mentionsOf(const eshkol_ast_t* e, Reach& out, unsigned depth) {
    if (!e) return;
    if (depth > 2048) {
        allVisibleOwners(out);
        return;
    }
    if (e->type == ESHKOL_VAR) {
        if (const uint64_t id = resolveName(getVarName(e))) out.insert(id);
        return;
    }
    if (e->type == ESHKOL_OP && e->operation.op == ESHKOL_QUOTE_OP) return;
    auto visit = [&](const eshkol_ast_t* child) { mentionsOf(child, out, depth + 1); };
    if (visitBinder(e, visit)) return;
    forEachChildExpr(e, visit);
}

bool OwnershipAnalyzer::neverProcedure(const eshkol_ast_t* e) {
    if (!e) return true;
    if (e->type == ESHKOL_VAR) {
        const std::string name = getVarName(e);
        VariableInfo* info = shadowed(name) ? nullptr : lookupVariable(name);
        return info && info->data;
    }
    if (e->type != ESHKOL_OP) return true;
    const auto& op = e->operation;
    {
        enum class AstRoute { Quote, Owned, Move, Shared, The, Call, OtherOperations };
        switch (eshkol::routeAstOperation(op.op,
            eshkol::AstRouteGroup<AstRoute::Quote,
                ESHKOL_QUOTE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP,
                ESHKOL_DIV_OP, ESHKOL_TENSOR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
            eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
            eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_DEFINE_OP,
                ESHKOL_SEQUENCE_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP,
                ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP,
                ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                ESHKOL_WITH_REGION_OP, ESHKOL_BORROW_OP, ESHKOL_WEAK_REF_OP, ESHKOL_DIFF_OP,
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
                ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_HOTT_OP
            >{}
        )) {
            case AstRoute::Quote:
            return true;
                        case AstRoute::Owned:
            return neverProcedure(op.owned_op.value);
                        case AstRoute::Move:
            return neverProcedure(op.move_op.value);
                        case AstRoute::Shared:
            return neverProcedure(op.shared_op.value);
                        case AstRoute::The:
            return neverProcedure(op.the_op.expr);
                        case AstRoute::Call: {
            static const std::set<std::string> constructors = {
                "cons", "list", "vector", "make-vector", "make-string", "string", "list-copy",
                "vector-copy", "append", "reverse", "make-list", "iota", "make-hash-table",
                "make-tensor", "zeros", "ones", "list->vector", "vector->list", "string->list"
            };
            if (isIfForm(e) || !op.call_op.func || op.call_op.func->type != ESHKOL_VAR) return false;
            const std::string head = getVarName(op.call_op.func);
            return isBuiltinName(head) && (isScalarResultBuiltin(head) || constructors.count(head));
        }
                        case AstRoute::OtherOperations:
            return false;


        }
    }
}

void OwnershipAnalyzer::bindValueFacts(VariableInfo& info, const eshkol_ast_t* value) {
    if (!record_procs_) return;
    info.reaches.clear();
    if (alias_tracking_) reachOf(value, info.reaches);
    info.reaches.erase(info.binding_id);
    info.proc_node = isLambdaNode(value) ? value : nullptr;
    info.summary = nullptr;
    info.loop_proc = false;
    info.external = false;
    info.data = neverProcedure(value);
    if (value && value->type == ESHKOL_VAR) {
        if (VariableInfo* source = lookupVariable(getVarName(value))) {
            info.proc_node = source->proc_node;
            info.summary = source->summary;
            info.external = source->external;
        } else if (isBuiltinName(getVarName(value))) {
            info.external = true;
        }
    }
}

void OwnershipAnalyzer::bindFunctionFacts(VariableInfo& info, const eshkol_ast_t* define_node) {
    if (!record_procs_) return;
    const auto& define = define_node->operation.define_op;
    info.reaches.clear();
    if (alias_tracking_) mentionsOf(define_node, info.reaches);
    info.reaches.erase(info.binding_id);
    info.proc_node = define.is_external ? nullptr : define_node;
    info.external = define.is_external != 0;
    info.summary = nullptr;
    info.loop_proc = false;
    info.data = false;
}

void OwnershipAnalyzer::enterBody() {
    if (alias_tracking_ && !scope_stack_.empty()) body_markers_.push_back(scope_stack_.size() - 1);
}

bool OwnershipAnalyzer::boundOutsideCurrentBody(const std::string& name) const {
    if (body_markers_.empty()) return false;
    for (size_t i = scope_stack_.size(); i > 0; --i)
        if (scope_stack_[i - 1].variables.count(name)) return i - 1 < body_markers_.back();
    return predeclared_.count(name) != 0;
}

void OwnershipAnalyzer::checkAliasUse(const std::string& name, const VariableInfo& info) {
    if (!alias_tracking_ || info.reaches.empty()) return;
    for (const auto& owner : reachedOwners(info.reaches, info.binding_id)) {
        if (owner.state == State::MOVED)
            reportError("Use of '" + name + "', which refers to moved value '" + owner.name + "'");
        else if (owner.state == State::MAYBE_MOVED)
            reportError("Use of '" + name + "', which may refer to moved value '" + owner.name + "'");
    }
}

std::string OwnershipAnalyzer::ownerReachedBy(const eshkol_ast_t* e) {
    Reach reach;
    reachOf(e, reach);
    const auto owners = reachedOwners(reach);
    return owners.empty() ? std::string() : owners.front().name;
}

bool OwnershipAnalyzer::touchesOwnership(const eshkol_ast_t* e, std::string& name, unsigned depth) {
    if (!e) return false;
    if (depth > 2048) return true;
    if (e->type == ESHKOL_VAR) {
        const uint64_t id = resolveName(getVarName(e));
        if (!id) return false;
        const auto owners = reachedOwners(Reach{id});
        if (owners.empty()) return false;
        name = owners.front().name;
        return true;
    }
    if (e->type == ESHKOL_OP) {
        const auto op = e->operation.op;
        if (op == ESHKOL_QUOTE_OP) return false;
        if (op == ESHKOL_OWNED_OP || op == ESHKOL_MOVE_OP || op == ESHKOL_BORROW_OP) return true;
    }
    bool found = false;
    forEachChildExpr(e, [&](const eshkol_ast_t* child) {
        if (!found) found = touchesOwnership(child, name, depth + 1);
    });
    return found;
}

const char* OwnershipAnalyzer::unfollowedFormName(eshkol_op_t op) {
    {
        enum class AstRoute { Do, Guard, Raise, CallCc, DynamicWind, Values, CallWithValues, LetValues, Quasiquote, Case, Match, CaseLambda, Parameterize, OtherOperations };
        switch (eshkol::routeAstOperation(op,
            eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
            eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
            eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
            eshkol::AstRouteGroup<AstRoute::LetValues,
                ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Quasiquote,
                ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
            eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_CALL_OP,
                ESHKOL_DEFINE_OP, ESHKOL_SEQUENCE_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_LAMBDA_OP, ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP,
                ESHKOL_LETREC_STAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_COND_OP,
                ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_SET_OP,
                ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP,
                ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP,
                ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP,
                ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP,
                ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP,
                ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP,
                ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                ESHKOL_THE_OP, ESHKOL_HOTT_OP
            >{}
        )) {
            case AstRoute::Do: return "do loops";
                        case AstRoute::Guard: return "guard";
                        case AstRoute::Raise: return "raise";
                        case AstRoute::CallCc: return "call/cc";
                        case AstRoute::DynamicWind: return "dynamic-wind";
                        case AstRoute::Values: return "values";
                        case AstRoute::CallWithValues: return "call-with-values";
                        case AstRoute::LetValues: return "let-values";
                        case AstRoute::Quasiquote: return "quasiquote";
                        case AstRoute::Case: return "case";
                        case AstRoute::Match: return "match";
                        case AstRoute::CaseLambda: return "case-lambda";
                        case AstRoute::Parameterize: return "parameterize";
                        case AstRoute::OtherOperations: return "this operator";


        }
    }
}

void OwnershipAnalyzer::refuseUnfollowed(const eshkol_ast_t* node) {
    if (!alias_tracking_) return;
    std::string name;
    if (!touchesOwnership(node, name)) return;
    const std::string form = unfollowedFormName(node->operation.op);
    if (name.empty())
        reportError("The ownership checker does not follow " + form +
                    " that contains owned, move or borrow; bind the value with let and use if");
    else
        reportError("The ownership checker does not follow " + form + " that refers to owned value '" +
                    name + "'; bind the value with let and use if");
}

// ── procedure summaries ─────────────────────────────────────────────
const ProcSummary& OwnershipAnalyzer::summaryForScan(const eshkol_ast_t* proc, std::vector<const eshkol_ast_t*>& deps) {
    if (!proc_final_.count(proc)) deps.push_back(proc);
    return proc_table_[proc];
}

const ProcSummary& OwnershipAnalyzer::summaryOf(const eshkol_ast_t* proc) {
    if (proc_final_.count(proc)) return proc_table_[proc];
    std::vector<const eshkol_ast_t*> group{proc};
    std::set<const eshkol_ast_t*> members{proc};
    proc_table_[proc];
    bool changed = true;
    for (int round = 0; changed && round < 64; ++round) {
        changed = false;
        for (size_t i = 0; i < group.size(); ++i) {
            std::vector<const eshkol_ast_t*> deps;
            ProcSummary next;
            ProcScan(*this, next, deps).run(group[i]);
            for (const auto* dep : deps)
                if (members.insert(dep).second) {
                    group.push_back(dep);
                    changed = true;
                }
            ProcSummary& current = proc_table_[group[i]];
            ProcSummary merged = current;
            merged.num_params = next.num_params;
            merged.rest = next.rest;
            merged.keeps.insert(next.keeps.begin(), next.keeps.end());
            for (const auto& [slot, sources] : next.passes)
                merged.passes[slot].insert(sources.begin(), sources.end());
            if (!(merged == current) || merged.num_params != current.num_params ||
                merged.rest != current.rest) {
                current = std::move(merged);
                changed = true;
            }
        }
    }
    if (changed)
        for (const auto* member : group) {
            ProcSummary& summary = proc_table_[member];
            for (size_t i = 0; i <= summary.num_params; ++i) summary.keeps.insert(i);
        }
    for (const auto* member : group) proc_final_.insert(member);
    return proc_table_[proc];
}

const ProcSummary* OwnershipAnalyzer::summaryOfBinding(const VariableInfo& info) {
    if (info.summary) return info.summary.get();
    if (info.proc_node) return &summaryOf(info.proc_node);
    return nullptr;
}

const ProcSummary* OwnershipAnalyzer::globalSummaryByName(const std::string& name) {
    auto proc = global_procs_.find(name);
    return proc == global_procs_.end() ? nullptr : &summaryOf(proc->second);
}

// ── calls ───────────────────────────────────────────────────────────
void OwnershipAnalyzer::checkCallFlow(const eshkol_ast_t* node) {
    const auto& call = node->operation.call_op;
    const eshkol_ast_t* head = call.func;
    const size_t n = call.variables ? call.num_vars : 0;
    std::vector<Reach> reach(n);
    std::vector<std::string> owner(n);
    bool any = false;
    for (size_t j = 0; j < n; ++j) {
        reachOf(&call.variables[j], reach[j]);
        const auto owners = reachedOwners(reach[j]);
        if (!owners.empty()) {
            owner[j] = owners.front().name;
            any = true;
        }
    }
    if (isLambdaNode(head)) {
        immediate_lambdas_.insert(head);
        lambda_param_reach_[head].positional = reach;
        return;
    }
    Reach head_reach;
    reachOf(head, head_reach);
    auto others = [&](size_t k) {
        Reach result = head_reach;
        for (size_t j = 0; j < n; ++j)
            if (j != k) result.insert(reach[j].begin(), reach[j].end());
        return result;
    };
    for (size_t k = 0; k < n; ++k)
        if (isLambdaNode(&call.variables[k])) lambda_param_reach_[&call.variables[k]].all = others(k);
    if (!any) return;
    auto refuseKept = [&](const std::string& value, const std::string& callee) {
        reportError("'" + callee + "' may keep a reference to owned value '" + value +
                    "' after the call; transfer it with move");
    };
    auto refuseUnknown = [&](const std::string& value) {
        reportError("Owned value '" + value +
                    "' is passed to a procedure the ownership checker cannot resolve");
    };
    auto receive = [&](size_t k, const std::string& value) {
        const eshkol_ast_t* arg = &call.variables[k];
        if (value.empty() || isLambdaNode(arg)) return;
        if (arg->type != ESHKOL_VAR) {
            if (!neverProcedure(arg)) refuseUnknown(value);
            return;
        }
        const std::string name = getVarName(arg);
        if (isBuiltinName(name)) {
            if (builtinKeeps(name) != Keeps::NONE) refuseKept(value, name);
            return;
        }
        VariableInfo* info = lookupVariable(name);
        if (info && info->data) return;
        if (info && info->external) {
            if (builtinKeeps(name) != Keeps::NONE) refuseKept(value, name);
            return;
        }
        const ProcSummary* summary = info ? summaryOfBinding(*info) : globalSummaryByName(name);
        if (!summary) refuseUnknown(value);
        else if (!summary->keepsNothing()) refuseKept(value, name);
    };
    auto firstOther = [&](size_t k, const std::set<size_t>* sources, const ProcSummary* summary) {
        for (size_t j = 0; j < n; ++j) {
            if (j == k || owner[j].empty()) continue;
            if (!sources || sources->count(summary->slot(j))) return owner[j];
        }
        return std::string();
    };
    if (head && head->type == ESHKOL_VAR) {
        const std::string head_name = getVarName(head);
        VariableInfo* info = lookupVariable(head_name);
        if ((!info && isBuiltinName(head_name)) || (info && info->external)) {
            if (head_name == "eval") {
                reportError("eval may name owned value '" + firstOther(n, nullptr, nullptr) +
                            "' outside the ownership checker");
                return;
            }
            const Keeps keeps = builtinKeeps(head_name);
            for (size_t j = 0; j < n; ++j)
                if (!owner[j].empty() && (keeps == Keeps::ALL || (keeps == Keeps::AFTER_FIRST && j > 0)))
                    refuseKept(owner[j], head_name);
            if (callsProcedureArguments(head_name))
                for (size_t k = 0; k < n; ++k) receive(k, firstOther(k, nullptr, nullptr));
            return;
        }
        if (info && info->loop_proc) return;  // its variables record every argument
        const ProcSummary* summary = info ? summaryOfBinding(*info) : globalSummaryByName(head_name);
        if (summary) {
            for (size_t j = 0; j < n; ++j)
                if (!owner[j].empty() && summary->keeps.count(summary->slot(j)))
                    refuseKept(owner[j], head_name);
            for (const auto& [slot, sources] : summary->passes)
                for (size_t k = 0; k < n; ++k)
                    if (summary->slot(k) == slot) receive(k, firstOther(k, &sources, summary));
            return;
        }
    }
    for (size_t j = 0; j < n; ++j)
        if (!owner[j].empty()) refuseUnknown(owner[j]);
}

void OwnershipAnalyzer::bindLoopFacts(const eshkol_operations_t* op) {
    if (!alias_tracking_ || !op->let_op.name) return;
    const std::string loop = op->let_op.name;
    std::vector<VariableInfo*> vars;
    for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
        const eshkol_ast_t& binding = op->let_op.bindings[i];
        const std::string name = binding.type == ESHKOL_CONS ? getVarName(binding.cons_cell.car) : "";
        auto found = currentScope().variables.find(name);
        vars.push_back(name.empty() || found == currentScope().variables.end() ? nullptr : &found->second);
    }
    auto existing = currentScope().variables.find(loop);
    if (existing == currentScope().variables.end()) {
        VariableInfo info{State::UNOWNED, loop, false, next_binding_id_++};
        info.is_defined = true;
        existing = currentScope().variables.emplace(loop, std::move(info)).first;
    }
    existing->second.loop_proc = true;
    std::vector<const eshkol_ast_t*> walk{op->let_op.body};
    while (!walk.empty()) {
        const eshkol_ast_t* node = walk.back();
        walk.pop_back();
        if (!node) continue;
        if (node->type == ESHKOL_OP && node->operation.op == ESHKOL_CALL_OP &&
            getVarName(node->operation.call_op.func) == loop) {
            const auto& call = node->operation.call_op;
            for (uint64_t i = 0; call.variables && i < call.num_vars && i < vars.size(); ++i)
                if (vars[i]) reachOf(&call.variables[i], vars[i]->reaches);
        }
        forEachChildExpr(node, [&](const eshkol_ast_t* child) { walk.push_back(child); });
    }
    Reach body;
    mentionsOf(op->let_op.body, body);
    body.erase(existing->second.binding_id);
    existing->second.reaches = std::move(body);
    enterBody();
}

// ── interactive sessions ────────────────────────────────────────────
void OwnershipAnalyzer::loadSession(const OwnershipBindings& globals) {
    std::map<std::string, uint64_t> ids;
    for (const auto& entry : globals) ids[entry.first] = next_binding_id_++;
    for (const auto& [name, binding] : globals) {
        Reach reaches;
        for (const auto& target : binding.reaches) {
            auto id = ids.find(target);
            if (id != ids.end()) reaches.insert(id->second);
        }
        if (binding.scoped_out) {
            scoped_out_[ids[name]] = {scopedOutName(name), binding.state, binding.owner, reaches};
            continue;
        }
        VariableInfo info{binding.state, name, binding.owner, ids[name]};
        info.reaches = std::move(reaches);
        info.data = binding.data;
        info.is_defined = true;
        if (binding.procedure) {
            auto summary = std::make_shared<ProcSummary>();
            summary->keeps = binding.keeps;
            summary->passes = binding.passes;
            summary->num_params = binding.num_params;
            summary->rest = binding.rest;
            info.summary = std::move(summary);
        }
        currentScope().variables[name] = std::move(info);
    }
}

void OwnershipAnalyzer::saveSession(OwnershipBindings& globals) {
    OwnershipBindings saved;
    std::map<uint64_t, std::string> keys;
    for (const auto& [name, info] : currentScope().variables) keys[info.binding_id] = name;
    std::vector<uint64_t> pending;
    for (const auto& entry : currentScope().variables)
        pending.insert(pending.end(), entry.second.reaches.begin(), entry.second.reaches.end());
    while (!pending.empty()) {
        const uint64_t id = pending.back();
        pending.pop_back();
        if (keys.count(id)) continue;
        auto out = scoped_out_.find(id);
        if (out == scoped_out_.end()) continue;
        keys[id] = scopedOutKey(out->second.name, id);
        pending.insert(pending.end(), out->second.reaches.begin(), out->second.reaches.end());
    }
    auto names = [&](const Reach& reaches) {
        std::set<std::string> result;
        for (uint64_t id : reaches) {
            auto key = keys.find(id);
            if (key != keys.end()) result.insert(key->second);
        }
        return result;
    };
    for (const auto& [name, info] : currentScope().variables) {
        OwnershipBinding binding;
        binding.state = info.state;
        binding.owner = info.is_owned_binding;
        binding.reaches = names(info.reaches);
        binding.data = info.data;
        if ((info.proc_node || info.summary) && !info.external) {
            const ProcSummary& summary = info.summary ? *info.summary : summaryOf(info.proc_node);
            binding.procedure = true;
            binding.keeps = summary.keeps;
            binding.passes = summary.passes;
            binding.num_params = summary.num_params;
            binding.rest = summary.rest;
        }
        saved[name] = std::move(binding);
    }
    for (const auto& [id, key] : keys) {
        auto out = scoped_out_.find(id);
        if (out == scoped_out_.end() || saved.count(key)) continue;
        OwnershipBinding binding;
        binding.state = out->second.state;
        binding.owner = out->second.owner;
        binding.reaches = names(out->second.reaches);
        binding.scoped_out = true;
        saved[key] = std::move(binding);
    }
    globals.swap(saved);
}

void OwnershipAnalyzer::checkCopy(const eshkol_ast_t* value) {
    if (!value || value->type != ESHKOL_VAR || !value->variable.id) return;
    const auto* source = lookupVariable(value->variable.id);
    if (source && (source->state == State::OWNED || isBorrowed(source->binding_id)))
        reportError("Cannot copy owned or borrowed value '" + std::string(value->variable.id) +
                    "' into another binding; transfer ownership with move");
}

bool OwnershipAnalyzer::isOwnedExpr(const eshkol_ast_t* ast) {
    return ast && ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_OWNED_OP;
}

bool OwnershipAnalyzer::isMoveExpr(const eshkol_ast_t* ast) {
    return ast && ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_MOVE_OP;
}

bool OwnershipAnalyzer::transfersOwnership(const eshkol_ast_t* ast) {
    return isOwnedExpr(ast) || isMoveExpr(ast);
}


} // namespace ownership_detail
} // namespace eshkol
