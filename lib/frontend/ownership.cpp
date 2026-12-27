#include "ownership_internal.h"

namespace eshkol {
namespace ownership_detail {

// ── diagnostics ─────────────────────────────────────────────────────
void OwnershipAnalyzer::reportResourceError(const std::string& message) {
    // Unreachable code cannot misuse a handle: a path that already left
    // through exit, raise, a loop back edge, or a continuation is dead.
    if (dead_) return;
    std::string context;
    if (!call_chain_.empty()) {
        context = "in '" + call_chain_.back() + "'";
        if (call_chain_.size() > 1) context += " (called from '" + call_chain_[call_chain_.size() - 2] + "')";
        context += ": ";
    }
    reportError("Strict resource error: " + context + message);
}

void OwnershipAnalyzer::truncateErrors(size_t mark) {
    while (errors_.size() > mark) {
        reported_.erase(errors_.back());
        errors_.pop_back();
    }
    has_errors_ = !errors_.empty();
}

// ── callee resolution ───────────────────────────────────────────────
void OwnershipAnalyzer::unresolvedCallable(const std::string& name, CallableEffect* effect,
                            const sr::Contract** contract) const {
    *contract = nullptr;
    if (name == "exit" || name == "error") {
        *effect = CallableEffect::TERMINAL_CONTROL;
        return;
    }
    if (const sr::Contract* builtin = sr::findBuiltinContract(name.c_str())) {
        *effect = CallableEffect::CONTRACT;
        *contract = builtin;
        return;
    }
    *effect = isKnownResourceSafeBuiltin(name) ? CallableEffect::NONE
                                               : CallableEffect::UNKNOWN_RESOURCE_EFFECT;
}

OwnershipAnalyzer::CallableEffect OwnershipAnalyzer::callableEffectOf(const eshkol_ast_t* expression) {
    return resolveCallee(expression).effect;
}

const sr::Contract* OwnershipAnalyzer::contractOf(const eshkol_ast_t* expression) {
    Callee callee = resolveCallee(expression);
    return callee.effect == CallableEffect::CONTRACT ? callee.contract : nullptr;
}

OwnershipAnalyzer::ResourceKind OwnershipAnalyzer::factoryKindOfCall(const eshkol_ast_t* call_node) {
    if (!call_node || call_node->type != ESHKOL_OP ||
        call_node->operation.op != ESHKOL_CALL_OP) return ResourceKind::NONE;
    const sr::Contract* contract = contractOf(call_node->operation.call_op.func);
    return contract && contract->role == sr::Role::FACTORY ? contract->produces
                                                            : ResourceKind::NONE;
}

bool OwnershipAnalyzer::isUserFunctionCall(const eshkol_ast_t* call_node) {
    if (!call_node || call_node->type != ESHKOL_OP ||
        call_node->operation.op != ESHKOL_CALL_OP) return false;
    return callableEffectOf(call_node->operation.call_op.func) == CallableEffect::USER_FUNCTION;
}

// ── conditionals ────────────────────────────────────────────────────
bool OwnershipAnalyzer::isIfForm(const eshkol_ast_t* node) const {
    if (!node || node->type != ESHKOL_OP) return false;
    const bool special_if = node->operation.op == ESHKOL_IF_OP;
    if (node->operation.op != ESHKOL_CALL_OP && !special_if) return false;
    const auto& call = node->operation.call_op;
    const bool has_if_callee = call.func && call.func->type == ESHKOL_VAR &&
        call.func->variable.id && std::strcmp(call.func->variable.id, "if") == 0;
    return (call.num_vars == 3 || call.num_vars == 2) && call.variables &&
           (special_if || has_if_callee);
}

bool OwnershipAnalyzer::isLiveResourceState(ResourceState state) const {
    return state == ResourceState::LIVE ||
           state == ResourceState::ERROR_OR_LIVE ||
           state == ResourceState::MAYBE_LIVE;
}

bool OwnershipAnalyzer::hasTrackedResourceBinding() const {
    for (const auto& scope : scope_stack_)
        for (const auto& entry : scope.variables)
            if (entry.second.resource_kind != ResourceKind::NONE &&
                isLiveResourceState(entry.second.resource_state))
                return true;
    return false;
}

void OwnershipAnalyzer::checkResourceScopeExit() {
    if (scope_stack_.empty() || dead_) return;
    const auto& scope = currentScope();
    for (const auto& entry : scope.variables) {
        const auto& name = entry.first;
        const auto& info = entry.second;
        if (info.lent) continue;  // the lending scope closes it
        if (info.resource_kind != ResourceKind::NONE &&
            isLiveResourceState(info.resource_state)) {
            reportResourceError("resource '" + name +
                "' may still be live at scope exit; close it on every successful path (" +
                kindText(info.resource_kind) + " is " + stateText(info.resource_state) + ")");
        }
    }
}

OwnershipAnalyzer::ResourceState OwnershipAnalyzer::joinResourceState(ResourceState left, ResourceState right) const {
    if (left == right) return left;
    if (left == ResourceState::MOVED && right == ResourceState::MOVED)
        return ResourceState::MOVED;
    if (left == ResourceState::MOVED || right == ResourceState::MOVED) {
        const ResourceState other = left == ResourceState::MOVED ? right : left;
        if (other == ResourceState::ERROR_ONLY ||
            other == ResourceState::CLOSED_OR_ERROR)
            return ResourceState::CLOSED_OR_ERROR;
        if (other == ResourceState::CLOSED) return ResourceState::CLOSED;
    }
    if (left == ResourceState::NONE || right == ResourceState::NONE)
        return ResourceState::MAYBE_LIVE;
    const bool left_live = isLiveResourceState(left);
    const bool right_live = isLiveResourceState(right);
    if (left_live || right_live) {
        if ((left == ResourceState::ERROR_OR_LIVE && right == ResourceState::ERROR_ONLY) ||
            (right == ResourceState::ERROR_OR_LIVE && left == ResourceState::ERROR_ONLY))
            return ResourceState::ERROR_OR_LIVE;
        return ResourceState::MAYBE_LIVE;
    }
    if ((left == ResourceState::ERROR_ONLY && right == ResourceState::CLOSED) ||
        (right == ResourceState::ERROR_ONLY && left == ResourceState::CLOSED) ||
        left == ResourceState::CLOSED_OR_ERROR || right == ResourceState::CLOSED_OR_ERROR)
        return ResourceState::CLOSED_OR_ERROR;
    return ResourceState::MAYBE_LIVE;
}

// ── snapshots and joins ─────────────────────────────────────────────
OwnershipAnalyzer::Snapshot OwnershipAnalyzer::snapshot() const { return Snapshot{scope_stack_, borrowed_counts_, dead_}; }

void OwnershipAnalyzer::restore(const Snapshot& state) {
    scope_stack_ = state.scopes;
    borrowed_counts_ = state.borrows;
    dead_ = state.dead;
}

void OwnershipAnalyzer::joinVariable(VariableInfo& joined, const VariableInfo& a, const VariableInfo& b) {
    joined.state = joinOwnershipState(a.state, b.state);
    joined.resource_state = joinResourceState(a.resource_state, b.resource_state);
    const ResourceKind protocol_kind = sr::joinProtocolKind(a.resource_kind, b.resource_kind);
    if (protocol_kind != ResourceKind::NONE) {
        joined.resource_kind = protocol_kind;
    } else if (a.resource_kind != ResourceKind::NONE || b.resource_kind != ResourceKind::NONE) {
        joined.resource_kind = a.resource_kind != ResourceKind::NONE
            ? a.resource_kind : b.resource_kind;
        joined.resource_state = ResourceState::MAYBE_LIVE;
    }
    if (a.resource_state == ResourceState::MOVED && b.resource_state == ResourceState::MOVED)
        joined.moved_from_state = joinResourceState(a.moved_from_state, b.moved_from_state);
    const bool same_callable = a.callable_effect == b.callable_effect &&
        a.contract == b.contract && a.function_node == b.function_node;
    if (!same_callable) {
        joined.callable_effect = (a.callable_effect == CallableEffect::NONE &&
                                  b.callable_effect == CallableEffect::NONE)
            ? CallableEffect::NONE : CallableEffect::UNKNOWN_RESOURCE_EFFECT;
        joined.contract = nullptr;
        joined.function_node = nullptr;
        joined.unknown_reason = "it is bound to different procedures on different paths";
    }
    joined.is_proven_callable = a.is_proven_callable && b.is_proven_callable;
    joined.lent = a.lent && b.lent;
    joined.reaches = a.reaches;
    joined.reaches.insert(b.reaches.begin(), b.reaches.end());
    joined.proc_node = a.proc_node == b.proc_node ? a.proc_node : nullptr;
    joined.summary = a.summary == b.summary ? a.summary : nullptr;
    joined.loop_proc = a.loop_proc && b.loop_proc;
    joined.data = a.data && b.data;
}

OwnershipAnalyzer::Snapshot OwnershipAnalyzer::joinSnapshots(const Snapshot& a, const Snapshot& b) {
    if (a.dead && b.dead) return a;
    if (a.dead) return b;
    if (b.dead) return a;
    if (a.scopes.size() != b.scopes.size()) {
        reportResourceError("branch changes lexical scope shape in the checked fragment");
        return a;
    }
    Snapshot joined = b;
    for (size_t i = 0; i < b.scopes.size(); ++i) {
        const auto& left = a.scopes[i].variables;
        auto& out = joined.scopes[i].variables;
        for (auto& pair : out) {
            auto it = left.find(pair.first);
            if (it == left.end()) {
                if (pair.second.resource_kind != ResourceKind::NONE &&
                    isLiveResourceState(pair.second.resource_state))
                    reportResourceError("resource binding '" + pair.first +
                        "' is created in only one branch; this flow is unsupported");
                continue;
            }
            if (it->second.binding_id != pair.second.binding_id) {
                reportResourceError("binding '" + pair.first +
                    "' is rebound differently across branches in the checked fragment");
                continue;
            }
            VariableInfo merged = pair.second;
            joinVariable(merged, it->second, pair.second);
            pair.second = std::move(merged);
        }
        for (const auto& pair : left) {
            if (out.count(pair.first)) continue;
            if (pair.second.resource_kind != ResourceKind::NONE &&
                isLiveResourceState(pair.second.resource_state))
                reportResourceError("resource binding '" + pair.first +
                    "' is created in only one branch; this flow is unsupported");
        }
    }
    if (a.borrows != b.borrows)
        reportResourceError("borrow state does not balance across both branches");
    return joined;
}

void OwnershipAnalyzer::truncateForExit(Snapshot& state, size_t depth, const std::string& reason) {
    if (state.scopes.size() <= depth) return;
    for (size_t i = depth; i < state.scopes.size(); ++i) {
        for (const auto& entry : state.scopes[i].variables) {
            const auto& info = entry.second;
            if (!state.dead && !info.lent && info.resource_kind != ResourceKind::NONE &&
                isLiveResourceState(info.resource_state)) {
                reportResourceError("handle '" + entry.first + "' (" + kindText(info.resource_kind) +
                    ") is still open when " + reason +
                    " leaves its scope; close it first, or acquire it with a call-with-* "
                    "borrow scope or a dynamic-wind cleanup");
            }
            state.borrows.erase(info.binding_id);
        }
    }
    state.scopes.resize(depth);
}

void OwnershipAnalyzer::addExit(Frame& frame, Snapshot state, const std::string& reason) {
    if (state.dead) return;
    truncateForExit(state, frame.depth, reason);
    if (!frame.any) {
        frame.exits = std::move(state);
        frame.any = true;
    } else {
        frame.exits = joinSnapshots(frame.exits, state);
    }
}

bool OwnershipAnalyzer::hasHandlerFrame() const {
    for (const auto& frame : frames_)
        if (frame.kind == FrameKind::GUARD || frame.kind == FrameKind::WIND) return true;
    return false;
}

void OwnershipAnalyzer::recordRaisePoint(const std::string& reason) {
    if (dead_) return;
    for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
        if (it->kind == FrameKind::GUARD || it->kind == FrameKind::WIND) {
            if (it->kind == FrameKind::WIND) it->raised = true;
            addExit(*it, snapshot(), reason);
            return;
        }
    }
    if (handler_depth_ > 0 && fn_) {
        Snapshot state = snapshot();
        truncateForExit(state, fn_->function_depth + 1, reason);
        checkFunctionLocalsOnExit(reason);
    }
}

void OwnershipAnalyzer::checkFunctionLocalsOnExit(const std::string& reason) {
    if (!fn_ || dead_ || scope_stack_.size() <= fn_->function_depth) return;
    const auto& scope = scope_stack_[fn_->function_depth];
    for (const auto& entry : scope.variables) {
        const auto& info = entry.second;
        if (fn_->param_ids.count(info.binding_id) || info.lent) continue;
        if (info.resource_kind != ResourceKind::NONE && isLiveResourceState(info.resource_state))
            reportResourceError("handle '" + entry.first + "' (" + kindText(info.resource_kind) +
                ") is still open when " + reason + " leaves function '" + fn_->name +
                "'; close it first or use a call-with-* or dynamic-wind cleanup");
    }
}

void OwnershipAnalyzer::explicitRaise(const std::string& what) {
    if (dead_) return;
    if (hasHandlerFrame() || handler_depth_ > 0) {
        recordRaisePoint("the exception raised by " + what);
    } else {
        if (fn_) fn_->may_raise_unhandled = true;
        for (const auto& scope : scope_stack_)
            for (const auto& entry : scope.variables)
                if (entry.second.resource_kind != ResourceKind::NONE &&
                    isLiveResourceState(entry.second.resource_state))
                    reportResourceError("terminal control transfer '" + what +
                        "' occurs while resource '" + entry.first + "' may still be live");
    }
    dead_ = true;
}

// ── refinement of fallible acquisitions ─────────────────────────────
bool OwnershipAnalyzer::conditionRefinement(const eshkol_ast_t* condition,
                             uint64_t* binding_id, bool* true_is_error) {
    if (!condition) return false;
    if (condition->type == ESHKOL_VAR) {
        VariableInfo* info = lookupVariable(getVarName(condition));
        if (!info || info->resource_kind == ResourceKind::NONE ||
            sr::failureOf(info->resource_kind) != sr::Failure::FALSE_VALUE)
            return false;
        *binding_id = info->binding_id;
        *true_is_error = false;  // a #f result is the failure
        return true;
    }
    if (condition->type != ESHKOL_OP) return false;
    const eshkol_operations_t* op = &condition->operation;
    if (op->op == ESHKOL_CALL_OP && op->call_op.num_vars == 1 &&
        op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
        op->call_op.func->variable.id &&
        std::strcmp(op->call_op.func->variable.id, "not") == 0) {
        if (lookupVariable("not")) return false;  // a lexical replacement is not the primitive
        bool nested_true_is_error = false;
        if (conditionRefinement(&op->call_op.variables[0], binding_id,
                                &nested_true_is_error)) {
            *true_is_error = !nested_true_is_error;
            return true;
        }
        return false;
    }
    if (op->op != ESHKOL_CALL_OP || op->call_op.num_vars != 1) return false;
    const sr::Contract* predicate = contractOf(op->call_op.func);
    if (!predicate || predicate->role != sr::Role::ERROR_PREDICATE) return false;
    VariableInfo* info = lookupVariable(getVarName(&op->call_op.variables[0]));
    if (!info || info->resource_kind == ResourceKind::NONE) return false;
    if (sr::failureOf(info->resource_kind) != predicate->family) return false;
    *binding_id = info->binding_id;
    *true_is_error = true;
    return true;
}

void OwnershipAnalyzer::refineBranchCondition(const eshkol_ast_t* condition, bool truth) {
    uint64_t binding_id = 0;
    bool true_is_error = false;
    if (!conditionRefinement(condition, &binding_id, &true_is_error)) return;
    std::string name;
    VariableInfo* info = findBindingById(binding_id, &name);
    if (!info) return;
    const bool error_path = truth == true_is_error;
    if (info->resource_state == ResourceState::ERROR_OR_LIVE)
        info->resource_state = error_path ? ResourceState::ERROR_ONLY : ResourceState::LIVE;
    else if (info->resource_state == ResourceState::MAYBE_LIVE)
        reportResourceError(std::string(sr::failureRefiner(sr::failureOf(info->resource_kind))) +
            " cannot refine resource '" + name +
            "' after incompatible branch states");
}

// ── static data and builtin sets ────────────────────────────────────
bool OwnershipAnalyzer::isStaticDataLiteral(const eshkol_ast_t* value) const {
    if (!value) return false;
    switch (value->type) {
        case ESHKOL_UINT8:
        case ESHKOL_UINT16:
        case ESHKOL_UINT32:
        case ESHKOL_UINT64:
        case ESHKOL_INT8:
        case ESHKOL_INT16:
        case ESHKOL_INT32:
        case ESHKOL_INT64:
        case ESHKOL_DOUBLE:
        case ESHKOL_STRING:
        case ESHKOL_NULL:
        case ESHKOL_CHAR:
        case ESHKOL_BOOL:
        case ESHKOL_BIGNUM_LITERAL:
        case ESHKOL_SYMBOL:
            return true;
        default:
            return false;
    }
}

bool OwnershipAnalyzer::isPureResourceDataBuiltin(const std::string& name) const {
    static const std::set<std::string> names = {
        "+", "-", "*", "/", "=", "<", "<=", ">", ">=", "boolean=?",
        "eq?", "eqv?", "equal?", "not", "integer?", "exact?", "inexact?",
        "number?", "real?", "string?", "symbol?", "vector?", "pair?", "null?",
        "procedure?", "vector-length", "vector-ref", "car", "cdr", "caar", "cadr",
        "caddr", "cadddr", "cddr", "cdddr", "cddddr", "cons", "list", "append",
        "string-length", "string-ref", "substring", "void"
    };
    return names.count(name) != 0;
}

bool OwnershipAnalyzer::isStaticDataExpression(
        const eshkol_ast_t* value,
        const std::map<std::string, PreparedBinding>* known,
        unsigned depth) {
    if (!value || depth > 128) return false;
    if (isStaticDataLiteral(value)) return true;
    if (value->type == ESHKOL_VAR) {
        const std::string name = getVarName(value);
        if (known) {
            auto entry = known->find(name);
            return entry != known->end() && entry->second.effect == CallableEffect::NONE &&
                   !entry->second.proven;
        }
        VariableInfo* info = lookupVariable(name);
        return info && info->resource_kind == ResourceKind::NONE &&
               info->callable_effect == CallableEffect::NONE &&
               !info->is_proven_callable;
    }
    if (value->type == ESHKOL_CONS) {
        const std::string head = getVarName(value->cons_cell.car);
        if (!head.empty()) {
            if (!isPureResourceDataBuiltin(head)) return false;
            return isStaticDataExpression(value->cons_cell.cdr, known, depth + 1);
        }
        return isStaticDataExpression(value->cons_cell.car, known, depth + 1) &&
               isStaticDataExpression(value->cons_cell.cdr, known, depth + 1);
    }
    if (value->type != ESHKOL_OP) return false;
    const auto& op = value->operation;
    if (op.op == ESHKOL_QUOTE_OP) return true;
    if (op.op == ESHKOL_CALL_OP) {
        const std::string head = getVarName(op.call_op.func);
        if (!isPureResourceDataBuiltin(head)) return false;
        if (known ? known->count(head) != 0 : lookupVariable(head) != nullptr) return false;
        for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
            if (!isStaticDataExpression(&op.call_op.variables[i], known, depth + 1)) return false;
        return true;
    }
    if (op.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
            if (!isStaticDataExpression(&op.sequence_op.expressions[i], known, depth + 1)) return false;
        return op.sequence_op.num_expressions > 0;
    }
    return false;
}

bool OwnershipAnalyzer::isKnownResourceSafeBuiltin(const std::string& name) const {
    static const std::set<std::string> names = {
        "+", "-", "*", "/", "=", "<", "<=", ">", ">=", "boolean=?",
        "eq?", "eqv?", "equal?", "not", "and", "or", "integer?", "exact?",
        "inexact?", "number?", "real?", "string?", "symbol?", "vector?",
        "pair?", "null?", "procedure?", "vector-length", "vector-ref", "car",
        "cdr", "caar", "cadr", "caddr", "cadddr", "cddr", "cdddr", "cddddr",
        "cons", "list", "append", "string-length", "string-ref", "substring",
        "display", "write", "newline", "exit", "error", "void",
        "inexact->exact", "make-rational"
    };
    return names.count(name) != 0;
}

bool OwnershipAnalyzer::isRawResourceBuiltin(const std::string& name) const {
    static const std::set<std::string> names = {
        "unix-socket-connect", "socket-send", "socket-recv", "socket-close",
        "websocket-connect", "websocket-send", "websocket-receive",
        "websocket-close", "fd-close"
    };
    return names.count(name) != 0;
}

// ── top-level pre-binding ───────────────────────────────────────────
void OwnershipAnalyzer::prepareStrictBindings(const std::vector<eshkol_ast_t>& asts) {
    if (!strict_resources_) return;
    std::map<std::string, PreparedBinding> prepared;


    for (const auto& ast : asts) {
        if (ast.type != ESHKOL_OP) continue;
        const auto& op = ast.operation;
        if (op.op == ESHKOL_DEFINE_OP && op.define_op.name) {
            const std::string name = op.define_op.name;
            PreparedBinding binding;
            const eshkol_ast_t* value = op.define_op.value;
            if (const sr::Contract* contract = trustedResourceContract(&ast)) {
                binding.effect = CallableEffect::CONTRACT;
                binding.contract = contract;
                binding.proven = true;
            } else if (const sr::Contract* stdlib_contract = verifiedStdlibContract(&ast)) {
                binding.effect = CallableEffect::CONTRACT;
                binding.contract = stdlib_contract;
                binding.proven = true;
            } else if (isVerifiedStdlibScalarPrimitive(&ast)) {
                binding.proven = true;
            } else if (op.define_op.is_external) {
                if (op.define_op.is_function) {
                    binding.effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                    binding.unknown_reason = "'" + name + "' is an external definition";
                    binding.proven = true;
                } else if (!isStaticDataExpression(value, &prepared)) {
                    binding.effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                    binding.unknown_reason = "'" + name + "' has an opaque external initializer";
                }
            } else if (op.define_op.is_function) {
                binding.effect = CallableEffect::USER_FUNCTION;
                binding.function_node = &ast;
                binding.proven = true;
            } else if (value && value->type == ESHKOL_OP &&
                       value->operation.op == ESHKOL_LAMBDA_OP) {
                binding.effect = CallableEffect::USER_FUNCTION;
                binding.function_node = value;
                binding.proven = true;
            } else if (value && value->type == ESHKOL_VAR) {
                binding = prepareFromName(getVarName(value), prepared);
            } else if (value && value->type == ESHKOL_OP &&
                       value->operation.op == ESHKOL_CALL_OP) {
                const std::string callee = getVarName(value->operation.call_op.func);
                PreparedBinding source = prepareFromName(callee, prepared);
                if (source.effect == CallableEffect::CONTRACT && source.contract &&
                    source.contract->role == sr::Role::FACTORY) {
                    binding.future_kind = source.contract->produces;
                } else if (source.effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
                    binding.effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                    binding.unknown_reason = "'" + name + "' is the result of '" + callee +
                        "', whose effect is not proved";
                }
            } else if (!isStaticDataExpression(value, &prepared)) {
                binding.effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                binding.unknown_reason = "'" + name + "' has a computed value";
            }
            prepared[name] = binding;
        } else if (op.op == ESHKOL_EXTERN_OP && op.extern_op.name) {
            PreparedBinding binding;
            if (const sr::Contract* stdlib_contract = verifiedStdlibContract(&ast)) {
                binding.effect = CallableEffect::CONTRACT;
                binding.contract = stdlib_contract;
                binding.proven = true;
            } else if (isVerifiedStdlibScalarPrimitive(&ast)) {
                binding.proven = true;
            } else {
                binding.effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                binding.unknown_reason = "'" + std::string(op.extern_op.name) + "' is a foreign function";
                binding.proven = true;
            }
            prepared[op.extern_op.name] = binding;
        }
    }


    // Give top-level names stable lexical identities before any body is
    // checked. This lets a closure resolve a later global declaration by
    // binding ID, while local shadowing still wins through normal scopes.
    for (const auto& ast : asts) {
        if (ast.type != ESHKOL_OP) continue;
        const auto& op = ast.operation;
        std::string name;
        if (op.op == ESHKOL_DEFINE_OP && op.define_op.name) {
            name = op.define_op.name;
        } else if (op.op == ESHKOL_EXTERN_OP && op.extern_op.name) {
            name = op.extern_op.name;
        }
        if (name.empty() || currentScope().variables.count(name)) continue;
        VariableInfo info{State::UNOWNED, name, false, next_binding_id_++};
        auto it = prepared.find(name);
        if (it != prepared.end()) {
            info.callable_effect = it->second.effect;
            info.contract = it->second.contract;
            info.function_node = it->second.function_node;
            info.function_scope_id = currentScope().id;
            info.is_proven_callable = it->second.proven;
            info.is_exit = it->second.is_exit;
            info.unknown_reason = it->second.unknown_reason;
            if (it->second.future_kind != ResourceKind::NONE) {
                info.resource_kind = it->second.future_kind;
                info.resource_state = initialFactoryState(it->second.future_kind);
            }
        }
        info.is_verified_stdlib_primitive =
            (op.op == ESHKOL_DEFINE_OP || op.op == ESHKOL_EXTERN_OP) &&
            isVerifiedStdlibScalarPrimitive(&ast);
        currentScope().variables.emplace(name, std::move(info));
    }
}

// ── expression scans ────────────────────────────────────────────────
bool OwnershipAnalyzer::expressionContainsResource(const eshkol_ast_t* expression) {
    std::vector<const eshkol_ast_t*> todo;
    if (expression) todo.push_back(expression);
    while (!todo.empty()) {
        const eshkol_ast_t* node = todo.back();
        todo.pop_back();
        if (!node) continue;
        if (node->type == ESHKOL_VAR) {
            VariableInfo* info = lookupVariable(getVarName(node));
            if (info && info->resource_kind != ResourceKind::NONE) return true;
            continue;
        }
        if (node->type == ESHKOL_CONS) {
            todo.push_back(node->cons_cell.car);
            todo.push_back(node->cons_cell.cdr);
            continue;
        }
        if (node->type != ESHKOL_OP) continue;
        const auto& op = node->operation;
        {
            enum class AstRoute { Call, And, Lambda, Let, Set, Borrow, Move, Owned, OtherOperations };
            switch (eshkol::routeAstOperation(op.op,
                eshkol::AstRouteGroup<AstRoute::Call,
                    ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::And,
                    ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_SEQUENCE_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP,
                    ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_SHARED_OP,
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
                    ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP, ESHKOL_HOTT_OP
                >{}
            )) {
                case AstRoute::Call:
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
                    todo.push_back(&op.call_op.variables[i]);
                break;
                                case AstRoute::And:
                for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                    todo.push_back(&op.sequence_op.expressions[i]);
                break;
                                case AstRoute::Lambda:
                if (op.lambda_op.body) todo.push_back(op.lambda_op.body);
                break;
                                case AstRoute::Let:
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i)
                    todo.push_back(&op.let_op.bindings[i]);
                todo.push_back(op.let_op.body);
                break;
                                case AstRoute::Set:
                todo.push_back(op.set_op.value);
                break;
                                case AstRoute::Borrow:
                todo.push_back(op.borrow_op.value);
                for (uint64_t i = 0; i < op.borrow_op.num_body_exprs; ++i)
                    todo.push_back(&op.borrow_op.body[i]);
                break;
                                case AstRoute::Move:
                todo.push_back(op.move_op.value);
                break;
                                case AstRoute::Owned:
                todo.push_back(op.owned_op.value);
                break;
                                case AstRoute::OtherOperations:
                break;


            }
        }
    }
    return false;
}

bool OwnershipAnalyzer::expressionProducesResourceValue(const eshkol_ast_t* expression) {
    if (!expression) return false;
    if (expression->type == ESHKOL_VAR) {
        VariableInfo* info = lookupVariable(getVarName(expression));
        return info && info->resource_kind != ResourceKind::NONE;
    }
    if (expression->type != ESHKOL_OP) return false;
    const auto& op = expression->operation;
    if ((op.op == ESHKOL_IF_OP || isIfForm(expression)) && op.call_op.num_vars >= 2)
        return expressionProducesResourceValue(&op.call_op.variables[1]) ||
               (op.call_op.num_vars == 3 &&
                expressionProducesResourceValue(&op.call_op.variables[2]));
    if (op.op == ESHKOL_CALL_OP) {
        if (factoryKindOfCall(expression) != ResourceKind::NONE) return true;
        auto result = last_call_result_.find(expression);
        return result != last_call_result_.end() && result->second.first != ResourceKind::NONE;
    }
    if (op.op == ESHKOL_MOVE_OP)
        return expressionProducesResourceValue(op.move_op.value);
    if (op.op == ESHKOL_OWNED_OP)
        return expressionProducesResourceValue(op.owned_op.value);
    if (op.op == ESHKOL_SEQUENCE_OP && op.sequence_op.num_expressions)
        return expressionProducesResourceValue(
            &op.sequence_op.expressions[op.sequence_op.num_expressions - 1]);
    return false;
}

bool OwnershipAnalyzer::expressionContainsCallableContract(const eshkol_ast_t* expression) {
    std::vector<const eshkol_ast_t*> todo;
    if (expression) todo.push_back(expression);
    while (!todo.empty()) {
        const eshkol_ast_t* node = todo.back();
        todo.pop_back();
        if (!node) continue;
        if (node->type == ESHKOL_VAR) {
            const std::string name = getVarName(node);
            VariableInfo* info = lookupVariable(name);
            if (info && info->is_proven_callable &&
                info->callable_effect != CallableEffect::NONE)
                return true;
            continue;
        }
        if (node->type == ESHKOL_CONS) {
            todo.push_back(node->cons_cell.car);
            todo.push_back(node->cons_cell.cdr);
            continue;
        }
        if (node->type == ESHKOL_OP && node->operation.op == ESHKOL_LAMBDA_OP)
            return true;
        if (node->type == ESHKOL_OP && node->operation.op == ESHKOL_CALL_OP) {
            const auto& call = node->operation.call_op;
            for (uint64_t i = 0; i < call.num_vars; ++i)
                todo.push_back(&call.variables[i]);
        }
    }
    return false;
}

bool OwnershipAnalyzer::expressionHasResourceTransition(const eshkol_ast_t* expression) {
    std::vector<const eshkol_ast_t*> todo;
    if (expression) todo.push_back(expression);
    while (!todo.empty()) {
        const eshkol_ast_t* node = todo.back();
        todo.pop_back();
        if (!node) continue;
        if (node->type == ESHKOL_CONS) {
            todo.push_back(node->cons_cell.car);
            todo.push_back(node->cons_cell.cdr);
            continue;
        }
        if (node->type != ESHKOL_OP) continue;
        const auto& op = node->operation;
        if (op.op == ESHKOL_CALL_OP) {
            Callee callee = resolveCallee(op.call_op.func);
            if (callee.effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT ||
                callee.effect == CallableEffect::USER_FUNCTION ||
                callee.effect == CallableEffect::CONTINUATION ||
                callee.effect == CallableEffect::LOOP)
                return true;
            if (callee.effect == CallableEffect::CONTRACT && callee.contract &&
                (callee.contract->role == sr::Role::FACTORY ||
                 callee.contract->role == sr::Role::CLOSE ||
                 callee.contract->role == sr::Role::LEND))
                return true;
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
                todo.push_back(&op.call_op.variables[i]);
        } else if (op.op == ESHKOL_IF_OP || op.op == ESHKOL_COND_OP) {
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i)
                todo.push_back(&op.call_op.variables[i]);
        } else if (op.op == ESHKOL_AND_OP || op.op == ESHKOL_OR_OP ||
                   op.op == ESHKOL_SEQUENCE_OP) {
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                todo.push_back(&op.sequence_op.expressions[i]);
        } else if (op.op == ESHKOL_MOVE_OP) {
            if (expressionContainsResource(op.move_op.value)) return true;
        } else if (op.op == ESHKOL_SET_OP) {
            VariableInfo* target = lookupVariable(op.set_op.name ? op.set_op.name : "");
            if (target && (target->resource_kind != ResourceKind::NONE ||
                           target->callable_effect != CallableEffect::NONE)) return true;
        } else if (op.op == ESHKOL_RAISE_OP || op.op == ESHKOL_CALL_CC_OP ||
                   op.op == ESHKOL_DYNAMIC_WIND_OP || op.op == ESHKOL_GUARD_OP) {
            return true;
        }
    }
    return false;
}


} // namespace ownership_detail
using ownership_detail::OwnershipAnalyzer;

static thread_local OwnershipBindings* interactive_bindings = nullptr;
static thread_local bool unit_refused = false;


static std::atomic<bool> strict_verdict_applied{false};


void setStrictVerdictApplied(bool applied) { strict_verdict_applied = applied; }


bool strictVerdictApplied() { return strict_verdict_applied; }


bool takeOwnershipRefusal() {
    const bool refused = unit_refused;
    unit_refused = false;
    return refused;
}


OwnershipTransaction::OwnershipTransaction(OwnershipBindings& session)
    : session_(session), pending_(session), previous_(interactive_bindings) {
    interactive_bindings = &pending_;
}


OwnershipTransaction::~OwnershipTransaction() {
    interactive_bindings = previous_;
}


void OwnershipTransaction::commit() { session_.swap(pending_); }


OwnershipBindings* OwnershipTransaction::current() { return interactive_bindings; }


std::vector<std::string> checkOwnership(const std::vector<eshkol_ast_t>& forms,
                                        const ResourceContracts* strict,
                                        OwnershipBindings* globals) {
    // Most compilation units contain only ordinary bindings. Walk them once
    // without allocating control-flow snapshots. Encountering an ownership
    // form restarts the walk before any provisional globals are published.
    const bool live_ownership = globals && std::any_of(globals->begin(), globals->end(),
        [](const auto& binding) {
            return binding.second.state != OwnershipState::UNOWNED || binding.second.owner ||
                   !binding.second.reaches.empty();
        });
    OwnershipAnalyzer analyzer(strict, strict || live_ownership);
    analyzer.analyze(forms, globals);
    if (!analyzer.needsBranchAnalysis()) {
        unit_refused = unit_refused || !analyzer.getErrors().empty();
        return analyzer.getErrors();
    }
    OwnershipAnalyzer flow(strict, true);
    flow.analyze(forms, globals);
    unit_refused = unit_refused || !flow.getErrors().empty();
    return flow.getErrors();
}


}
