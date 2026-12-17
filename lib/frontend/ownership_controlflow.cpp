#include "ownership_internal.h"

namespace eshkol {
namespace ownership_detail {

// ── scopes and lookup ───────────────────────────────────────────────
void OwnershipAnalyzer::pushScope(const std::string& name) {
    Scope scope;
    scope.name = name;
    scope.id = next_scope_id_++;
    scope_stack_.push_back(std::move(scope));
}

void OwnershipAnalyzer::popScope() {
    if (!scope_stack_.empty()) {
        if (alias_tracking_)
            for (const auto& [name, info] : scope_stack_.back().variables)
                scoped_out_[info.binding_id] = {name, info.state, info.is_owned_binding, info.reaches};
        while (!body_markers_.empty() && body_markers_.back() + 1 >= scope_stack_.size())
            body_markers_.pop_back();
        scope_stack_.pop_back();
    }
}

OwnershipAnalyzer::VariableInfo* OwnershipAnalyzer::lookupVariable(const std::string& name) {
    for (auto it = scope_stack_.rbegin(); it != scope_stack_.rend(); ++it) {
        auto var_it = it->variables.find(name);
        if (var_it != it->variables.end()) {
            return &var_it->second;
        }
    }
    return nullptr;
}

OwnershipAnalyzer::VariableInfo* OwnershipAnalyzer::lookupVariableUpTo(const std::string& name, size_t depth) {
    const size_t top = std::min(depth + 1, scope_stack_.size());
    for (size_t i = top; i > 0; --i) {
        auto var_it = scope_stack_[i - 1].variables.find(name);
        if (var_it != scope_stack_[i - 1].variables.end()) return &var_it->second;
    }
    return nullptr;
}

OwnershipAnalyzer::VariableInfo* OwnershipAnalyzer::findBindingById(uint64_t id, std::string* name) {
    for (auto scope = scope_stack_.rbegin(); scope != scope_stack_.rend(); ++scope)
        for (auto& entry : scope->variables)
            if (entry.second.binding_id == id) {
                if (name) *name = entry.first;
                return &entry.second;
            }
    return nullptr;
}

int OwnershipAnalyzer::findScopeIndexById(uint64_t id) const {
    for (size_t i = scope_stack_.size(); i > 0; --i)
        if (scope_stack_[i - 1].id == id) return static_cast<int>(i - 1);
    return -1;
}

bool OwnershipAnalyzer::isBorrowed(uint64_t binding_id) const {
    auto it = borrowed_counts_.find(binding_id);
    return it != borrowed_counts_.end() && it->second > 0;
}

void OwnershipAnalyzer::reportError(const std::string& msg) {
    auto display = eshkol_syntax_source_text(msg);
    if (!reported_.insert(display).second) return;
    errors_.push_back(std::move(display));
    has_errors_ = true;
}

void OwnershipAnalyzer::checkScopeExit() {
    if (scope_stack_.empty()) return;


    const auto& scope = currentScope();


    // Global scope owned values don't require consumption (they live until program exit)
    if (scope.name == "global") return;


    for (const auto& [name, info] : scope.variables) {
        if ((info.state == State::OWNED || info.state == State::MAYBE_MOVED) &&
            info.is_owned_binding) {
            reportError("Owned value '" + name + "' not consumed before scope exit" +
                       (info.defined_at.empty() ? "" : " (defined at " + info.defined_at + ")"));
        }
    }
}

std::string OwnershipAnalyzer::getVarName(const eshkol_ast_t* ast) const {
    if (ast && ast->type == ESHKOL_VAR && ast->variable.id) {
        return ast->variable.id;
    }
    return "";
}

// ── branching ───────────────────────────────────────────────────────
void OwnershipAnalyzer::startBranch(const eshkol_ast_t* condition, std::vector<WorkItem> true_items,
                     std::vector<WorkItem> false_items, bool effects,
                     std::vector<WorkItem>& work) {
    const uint64_t branch_id = next_branch_id_++;
    BranchFrame frame;
    frame.condition = condition;
    frame.resource_effects_enabled = effects;
    frame.true_items = std::move(true_items);
    frame.false_items = std::move(false_items);
    branch_frames_[branch_id] = std::move(frame);
    uint64_t binding_id = 0;
    bool true_is_error = false;
    if (effects && condition && condition->type == ESHKOL_VAR &&
        conditionRefinement(condition, &binding_id, &true_is_error))
        allowed_resource_use_nodes_.insert(condition);
    work.push_back(WorkItem::branchContinuation(WorkItem::Kind::IF_AFTER_CONDITION, nullptr,
                                                branch_id, effects));
    if (condition) work.push_back(WorkItem::astNode(condition, effects));
}

std::vector<OwnershipAnalyzer::WorkItem> OwnershipAnalyzer::astItems(const eshkol_ast_t* nodes, uint64_t count, bool effects,
                                   uint64_t first) const {
    std::vector<WorkItem> items;
    for (uint64_t i = first; i < count; ++i) items.push_back(WorkItem::astNode(&nodes[i], effects));
    return items;
}

void OwnershipAnalyzer::bindLoopName(const std::string& name, uint64_t frame_id) {
    VariableInfo info{State::UNOWNED, name, false, next_binding_id_++};
    info.callable_effect = CallableEffect::LOOP;
    info.frame_id = frame_id;
    info.is_proven_callable = true;
    info.is_defined = true;
    currentScope().variables[name] = std::move(info);
}

void OwnershipAnalyzer::analyzeAST(const eshkol_ast_t* ast, bool resource_effects_enabled) {
    if (!ast) return;


    // Heap-backed records preserve post-child actions without recursive calls.
    std::vector<WorkItem> work;
    work.push_back(WorkItem::astNode(ast, strict_resources_ && resource_effects_enabled));


    while (!work.empty()) {
        WorkItem item = std::move(work.back());
        work.pop_back();
        active_resource_effects_enabled_ = item.resource_effects_enabled;


        switch (item.kind) {
            case WorkItem::Kind::AST:
                break;
            case WorkItem::Kind::EXIT_SCOPE:
                checkScopeExit();
                if (strict_resources_ && item.resource_effects_enabled)
                    checkResourceScopeExit();
                popScope();
                continue;
            case WorkItem::Kind::UNBORROW: {
                loan_results_.pop_back();
                auto borrow = borrowed_counts_.find(item.binding_id);
                if (borrow != borrowed_counts_.end() && --borrow->second == 0)
                    borrowed_counts_.erase(borrow);
                continue;
            }
            case WorkItem::Kind::IF_AFTER_CONDITION: {
                auto frame_it = branch_frames_.find(item.branch_id);
                if (frame_it == branch_frames_.end()) continue;
                auto& frame = frame_it->second;
                frame.base = snapshot();
                if (item.resource_effects_enabled) refineBranchCondition(frame.condition, true);
                work.push_back(WorkItem::branchContinuation(
                    WorkItem::Kind::IF_AFTER_TRUE, nullptr, item.branch_id,
                    item.resource_effects_enabled));
                pushItems(work, frame.true_items);
                continue;
            }
            case WorkItem::Kind::IF_AFTER_TRUE: {
                auto frame_it = branch_frames_.find(item.branch_id);
                if (frame_it == branch_frames_.end()) continue;
                auto& frame = frame_it->second;
                frame.true_state = snapshot();
                restore(frame.base);
                if (item.resource_effects_enabled) refineBranchCondition(frame.condition, false);
                work.push_back(WorkItem::branchContinuation(
                    WorkItem::Kind::IF_AFTER_FALSE, nullptr, item.branch_id,
                    item.resource_effects_enabled));
                pushItems(work, frame.false_items);
                continue;
            }
            case WorkItem::Kind::IF_AFTER_FALSE: {
                auto frame_it = branch_frames_.find(item.branch_id);
                if (frame_it != branch_frames_.end()) {
                    Snapshot joined = joinSnapshots(frame_it->second.true_state, snapshot());
                    restore(joined);
                    branch_frames_.erase(frame_it);
                }
                continue;
            }
            case WorkItem::Kind::COND_CLAUSE: {
                if (item.index >= item.count) {
                    if (item.flag) {
                        // no guard clause matched: the exception is raised again
                        recordRaisePoint("the exception re-raised by guard");
                        dead_ = true;
                    }
                    continue;
                }
                const eshkol_ast_t* clause = &item.clauses[item.index];
                if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) {
                    reportResourceError("malformed cond clause in the checked fragment");
                    continue;
                }
                const auto& parts = clause->operation.call_op;
                const std::string head = getVarName(parts.func);
                const bool is_else = head == "else" || isTrueLiteral(parts.func);
                if (is_else) {
                    pushItems(work, astItems(parts.variables, parts.num_vars, item.resource_effects_enabled));
                    continue;
                }
                if (parts.num_vars == 2 && getVarName(&parts.variables[0]) == "=>") {
                    reportResourceError("cond => clauses are not followed by the strict resource "
                        "checker; bind the test value with let and use if");
                    continue;
                }
                std::vector<WorkItem> rest;
                rest.push_back(WorkItem::condClause(item.clauses, item.count, item.index + 1,
                                                    item.flag, item.resource_effects_enabled));
                startBranch(parts.func,
                            astItems(parts.variables, parts.num_vars, item.resource_effects_enabled),
                            std::move(rest), item.resource_effects_enabled, work);
                continue;
            }
            case WorkItem::Kind::LOOP_END: {
                if (!frames_.empty() && frames_.back().id == item.branch_id) frames_.pop_back();
                continue;
            }
            case WorkItem::Kind::LOOP_BACKEDGE: {
                Frame* frame = findFrame(item.branch_id);
                if (frame) checkBackEdge(*frame, "loop '" + frame->loop_name + "'");
                dead_ = true;
                continue;
            }
            case WorkItem::Kind::DO_INSTALL: {
                const eshkol_operations_t* op = item.op;
                std::vector<const eshkol_ast_t*> bindings;
                const eshkol_ast_t* test = nullptr;
                const eshkol_ast_t* results = nullptr;
                decomposeDo(*op, &bindings, &test, &results);
                std::vector<VariableInfo> infos;
                for (const auto* binding : bindings) {
                    VariableInfo info{State::UNOWNED, "", false, 0};
                    if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                        binding->cons_cell.cdr->type == ESHKOL_CONS)
                        bindResourceInitializer(info, binding->cons_cell.cdr->cons_cell.car,
                                                getVarName(binding->cons_cell.car), currentScope().id);
                    infos.push_back(info);
                }
                pushScope("do");
                for (size_t i = 0; i < bindings.size(); ++i) {
                    const std::string name = getVarName(bindings[i]->cons_cell.car);
                    if (name.empty()) continue;
                    VariableInfo info = infos[i];
                    info.binding_id = next_binding_id_++;
                    info.is_defined = true;
                    currentScope().variables[name] = std::move(info);
                }
                Frame frame = makeLoopFrame(FrameKind::DO, "do", 0);
                const uint64_t id = frame.id;
                frames_.push_back(std::move(frame));
                work.push_back(WorkItem::marker(WorkItem::Kind::DO_AFTER_TEST, nullptr, id, true));
                work.back().op = op;
                if (test) work.push_back(WorkItem::astNode(test, true));
                continue;
            }
            case WorkItem::Kind::DO_AFTER_TEST: {
                const eshkol_operations_t* op = item.op;
                std::vector<const eshkol_ast_t*> bindings;
                const eshkol_ast_t* test = nullptr;
                const eshkol_ast_t* results = nullptr;
                decomposeDo(*op, &bindings, &test, &results);
                saved_snapshots_[item.branch_id] = snapshot();
                WorkItem iteration = WorkItem::marker(WorkItem::Kind::DO_AFTER_ITERATION, nullptr,
                                                      item.branch_id, true);
                iteration.op = op;
                work.push_back(iteration);
                for (size_t i = bindings.size(); i > 0; --i) {
                    const auto* binding = bindings[i - 1];
                    if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                        binding->cons_cell.cdr->type == ESHKOL_CONS) {
                        const eshkol_ast_t* step = binding->cons_cell.cdr->cons_cell.cdr;
                        if (step && step->type == ESHKOL_VAR &&
                            getVarName(step) == getVarName(binding->cons_cell.car))
                            continue;  // no step
                        VariableInfo* var = lookupVariable(getVarName(binding->cons_cell.car));
                        if (var && expressionProducesResourceValue(step))
                            reportResourceError("do variable '" + getVarName(binding->cons_cell.car) +
                                "' cannot carry a handle between iterations");
                        work.push_back(WorkItem::astNode(step, true));
                    }
                }
                pushItems(work, astItems(op->call_op.variables, op->call_op.num_vars, true));
                continue;
            }
            case WorkItem::Kind::DO_AFTER_ITERATION: {
                Frame* frame = findFrame(item.branch_id);
                if (frame) checkBackEdge(*frame, "do loop");
                restore(saved_snapshots_[item.branch_id]);
                saved_snapshots_.erase(item.branch_id);
                const eshkol_operations_t* op = item.op;
                std::vector<const eshkol_ast_t*> bindings;
                const eshkol_ast_t* test = nullptr;
                const eshkol_ast_t* results = nullptr;
                decomposeDo(*op, &bindings, &test, &results);
                work.push_back(WorkItem::marker(WorkItem::Kind::DO_EXIT, nullptr, item.branch_id, true));
                if (results && results->type == ESHKOL_OP && results->operation.op == ESHKOL_CALL_OP)
                    pushItems(work, astItems(results->operation.call_op.variables,
                                             results->operation.call_op.num_vars, true));
                continue;
            }
            case WorkItem::Kind::DO_EXIT:
                if (!frames_.empty() && frames_.back().id == item.branch_id) frames_.pop_back();
                checkScopeExit();
                checkResourceScopeExit();
                popScope();
                continue;
            case WorkItem::Kind::GUARD_AFTER_BODY: {
                const eshkol_operations_t* op = item.op;
                if (frames_.empty() || frames_.back().id != item.branch_id) continue;
                Frame frame = std::move(frames_.back());
                frames_.pop_back();
                if (!frame.any) continue;  // nothing in the body can raise
                saved_snapshots_[item.branch_id] = snapshot();
                restore(frame.exits);
                pushScope("guard handler");
                if (op->guard_op.var_name)
                    currentScope().variables[op->guard_op.var_name] =
                        VariableInfo{State::UNOWNED, op->guard_op.var_name, false, next_binding_id_++};
                work.push_back(WorkItem::marker(WorkItem::Kind::GUARD_JOIN, nullptr, item.branch_id, true));
                work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op, 0, true));
                work.push_back(WorkItem::condClause(op->guard_op.clauses, op->guard_op.num_clauses,
                                                    0, true, true));
                continue;
            }
            case WorkItem::Kind::GUARD_JOIN: {
                Snapshot normal = saved_snapshots_[item.branch_id];
                saved_snapshots_.erase(item.branch_id);
                restore(joinSnapshots(normal, snapshot()));
                continue;
            }
            case WorkItem::Kind::WIND_ENTER: {
                Frame frame;
                frame.kind = FrameKind::WIND;
                frame.id = item.branch_id;
                frame.depth = scope_stack_.size();
                frames_.push_back(std::move(frame));
                continue;
            }
            case WorkItem::Kind::WIND_AFTER_BODY: {
                if (!frames_.empty() && frames_.back().id == item.branch_id) {
                    closed_frames_[item.branch_id] = std::move(frames_.back());
                    frames_.pop_back();
                }
                continue;
            }
            case WorkItem::Kind::WIND_AFTER_RAISES: {
                auto closed = closed_frames_.find(item.branch_id);
                if (closed == closed_frames_.end() || !closed->second.any) {
                    closed_frames_.erase(item.branch_id);
                    continue;
                }
                // Run the after thunk again from the state of every
                // exception or escape that leaves the body.
                saved_snapshots_[item.branch_id] = snapshot();
                restore(closed->second.exits);
                work.push_back(WorkItem::marker(WorkItem::Kind::WIND_FORWARD, nullptr, item.branch_id, true));
                work.push_back(WorkItem::astNode(item.ast, true));
                continue;
            }
            case WorkItem::Kind::WIND_FORWARD: {
                Frame frame = std::move(closed_frames_[item.branch_id]);
                closed_frames_.erase(item.branch_id);
                Snapshot after_exit = snapshot();
                restore(saved_snapshots_[item.branch_id]);
                saved_snapshots_.erase(item.branch_id);
                if (after_exit.dead) continue;
                if (frame.raised) {
                    Snapshot current = snapshot();
                    restore(after_exit);
                    recordRaisePoint("an exception leaving dynamic-wind");
                    restore(current);
                }
                for (uint64_t target : frame.escape_targets)
                    routeEscape(after_exit, target, "a continuation escape through dynamic-wind");
                continue;
            }
            case WorkItem::Kind::CALLCC_JOIN: {
                if (frames_.empty() || frames_.back().id != item.branch_id) continue;
                Frame frame = std::move(frames_.back());
                frames_.pop_back();
                if (frame.any) restore(joinSnapshots(snapshot(), frame.exits));
                continue;
            }
            case WorkItem::Kind::INLINE_END: {
                auto info_it = inline_lambdas_.find(item.ast);
                const InlineLambda info = info_it == inline_lambdas_.end() ? InlineLambda{} : info_it->second;
                if (item.binding_id) {
                    auto borrow = borrowed_counts_.find(item.binding_id);
                    if (borrow != borrowed_counts_.end() && --borrow->second == 0)
                        borrowed_counts_.erase(borrow);
                }
                if ((info.mode == sr::ProcMode::MANY || info.mode == sr::ProcMode::THREAD) &&
                    !inline_pre_states_.empty()) {
                    const auto before = inline_pre_states_.back();
                    inline_pre_states_.pop_back();
                    for (const auto& entry : before) {
                        std::string name;
                        VariableInfo* current = findBindingById(entry.first, &name);
                        if (current && current->resource_state != entry.second)
                            reportResourceError("a procedure passed to " + info.lender +
                                " runs zero or more times but changes handle '" + name + "' from " +
                                stateText(entry.second) + " to " + stateText(current->resource_state) +
                                "; it must leave every handle as it found it");
                    }
                }
                checkScopeExit();
                checkResourceScopeExit();
                popScope();
                continue;
            }
            case WorkItem::Kind::CALL_AFTER: {
                if (item.flag) {
                    VariableInfo* owner = findBindingById(item.branch_id);
                    if (owner) {
                        owner->resource_state = ResourceState::CLOSED;
                        owner->state = State::MOVED;
                    }
                } else {
                    recordRaisePoint("an exception raised by " + item.name);
                }
                continue;
            }
            case WorkItem::Kind::USER_CALL_APPLY:
                applyPendingUserCall(item);
                continue;
            case WorkItem::Kind::TERMINAL_AFTER:
                if (item.flag) {
                    if (fn_ && !dead_) fn_->may_exit = true;
                    if (!dead_)
                        for (const auto& scope : scope_stack_)
                            for (const auto& entry : scope.variables)
                                if (entry.second.resource_kind != ResourceKind::NONE &&
                                    isLiveResourceState(entry.second.resource_state))
                                    reportResourceError("terminal control transfer '" + item.name +
                                        "' occurs while resource '" + entry.first + "' may still be live");
                    dead_ = true;
                } else {
                    explicitRaise("'" + item.name + "'");
                }
                continue;
            case WorkItem::Kind::RAISE_AFTER:
                explicitRaise("raise");
                continue;
            case WorkItem::Kind::POP_FRAME:
                if (!frames_.empty() && frames_.back().id == item.branch_id) frames_.pop_back();
                continue;
            case WorkItem::Kind::LET_PARALLEL_INIT: {
                if (item.index == item.op->let_op.num_bindings) {
                    work.push_back(WorkItem::continuation(WorkItem::Kind::LET_PARALLEL_INSTALL, item.op, 0, item.resource_effects_enabled));
                    continue;
                }
                const eshkol_ast_t* binding = &item.op->let_op.bindings[item.index];
                work.push_back(WorkItem::continuation(WorkItem::Kind::LET_PARALLEL_INIT, item.op, item.index + 1, item.resource_effects_enabled));
                if (binding->type == ESHKOL_CONS) {
                    checkCopy(binding->cons_cell.cdr);
                    if (strict_resources_ && item.resource_effects_enabled) {
                        acceptDirectFactoryInitializer(binding->cons_cell.cdr);
                        let_init_nodes_.insert(binding->cons_cell.cdr);
                        std::string name = getVarName(binding->cons_cell.car);
                        VariableInfo inferred{State::UNOWNED, "", false, 0};
                        const uint64_t env_scope = scope_stack_.size() > 1
                            ? scope_stack_[scope_stack_.size() - 2].id : currentScope().id;
                        bindResourceInitializer(inferred, binding->cons_cell.cdr, name, env_scope);
                        parallel_binding_info_[binding] = std::move(inferred);
                    }
                    work.push_back(astChild(binding->cons_cell.cdr));
                }
                continue;
            }
            case WorkItem::Kind::LET_SEQUENTIAL_INSTALL: {
                const eshkol_ast_t* binding = &item.op->let_op.bindings[item.index];
                if (binding->type == ESHKOL_CONS) {
                    std::string var_name = getVarName(binding->cons_cell.car);
                    if (!var_name.empty()) {
                        bool is_owned = transfersOwnership(binding->cons_cell.cdr);
                        VariableInfo info{is_owned ? State::OWNED : State::UNOWNED,
                                          "", is_owned, next_binding_id_++};
                        if (strict_resources_ && item.resource_effects_enabled)
                            bindResourceInitializer(info, binding->cons_cell.cdr, var_name,
                                                    currentScope().id);
                        bindValueFacts(info, binding->cons_cell.cdr);
                        info.is_defined = true;
                        currentScope().variables[var_name] = std::move(info);
                    }
                }
                continue;
            }
            case WorkItem::Kind::LET_PARALLEL_INSTALL: {
                for (uint64_t i = 0; i < item.op->let_op.num_bindings; ++i) {
                    const eshkol_ast_t* binding = &item.op->let_op.bindings[i];
                    if (binding->type != ESHKOL_CONS) continue;
                    std::string var_name = getVarName(binding->cons_cell.car);
                    if (var_name.empty()) continue;
                    bool is_owned = transfersOwnership(binding->cons_cell.cdr);
                    VariableInfo info{is_owned ? State::OWNED : State::UNOWNED,
                                      "", is_owned, next_binding_id_++};
                    if (strict_resources_ && item.resource_effects_enabled) {
                        auto cached = parallel_binding_info_.find(binding);
                        if (cached != parallel_binding_info_.end()) {
                            const uint64_t binding_id = info.binding_id;
                            info = cached->second;
                            info.binding_id = binding_id;
                            info.state = is_owned ? State::OWNED : State::UNOWNED;
                            info.is_owned_binding = is_owned;
                            parallel_binding_info_.erase(cached);
                        }
                        auto result = last_call_result_.find(binding->cons_cell.cdr);
                        if (result != last_call_result_.end() && result->second.first != ResourceKind::NONE) {
                            info.resource_kind = result->second.first;
                            info.resource_state = result->second.second;
                            info.resource_alias = var_name;
                        }
                    }
                    bindValueFacts(info, binding->cons_cell.cdr);
                    info.is_defined = true;
                    currentScope().variables[var_name] = std::move(info);
                }
                work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, item.op, 0, item.resource_effects_enabled));
                if (strict_resources_ && item.resource_effects_enabled && item.op->let_op.name) {
                    // Named let: the loop name is bound inside the body
                    // and tail calls to it are back edges.
                    Frame frame = makeLoopFrame(FrameKind::LOOP, item.op->let_op.name, 0);
                    collectTailNodes(item.op->let_op.body, frame.tail_calls, true);
                    bindLoopName(item.op->let_op.name, frame.id);
                    frame.loop_binding_id = currentScope().variables[item.op->let_op.name].binding_id;
                    const uint64_t id = frame.id;
                    frames_.push_back(std::move(frame));
                    work.push_back(WorkItem::marker(WorkItem::Kind::LOOP_END, nullptr, id, true));
                }
                bindLoopFacts(item.op);
                work.push_back(astChild(item.op->let_op.body));
                continue;
            }
            case WorkItem::Kind::LET_BINDING: {
                if (item.index == item.op->let_op.num_bindings) {
                    work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, item.op, 0, item.resource_effects_enabled));
                    work.push_back(astChild(item.op->let_op.body));
                    continue;
                }
                const eshkol_ast_t* binding = &item.op->let_op.bindings[item.index];
                work.push_back(WorkItem::continuation(
                    WorkItem::Kind::LET_BINDING, item.op, item.index + 1, item.resource_effects_enabled));
                if (binding->type == ESHKOL_CONS) {
                    checkCopy(binding->cons_cell.cdr);
                    if (strict_resources_ && item.resource_effects_enabled) {
                        acceptDirectFactoryInitializer(binding->cons_cell.cdr);
                        let_init_nodes_.insert(binding->cons_cell.cdr);
                    }
                    work.push_back(WorkItem::continuation(
                        WorkItem::Kind::LET_SEQUENTIAL_INSTALL, item.op, item.index, item.resource_effects_enabled));
                    work.push_back(astChild(binding->cons_cell.cdr));
                }
                continue;
            }
        }


        if (!item.ast) continue;
        const eshkol_ast_t* node = item.ast;
        const bool checked = strict_resources_ && item.resource_effects_enabled;
        if (checked && fn_ && fn_->return_nodes.count(node) && !dead_ &&
            node->type != ESHKOL_VAR &&
            !(node->type == ESHKOL_OP && node->operation.op == ESHKOL_CALL_OP))
            fn_->returned_value = true;
        if (!follow_branches_ && node->type == ESHKOL_OP &&
            (node->operation.op == ESHKOL_OWNED_OP || node->operation.op == ESHKOL_MOVE_OP ||
             node->operation.op == ESHKOL_BORROW_OP)) {
            needs_branch_analysis_ = true;
            return;
        }
        if (follow_branches_ && isIfForm(node)) {
            const auto& call = node->operation.call_op;
            std::vector<WorkItem> false_items;
            if (call.num_vars == 3) false_items.push_back(astChild(&call.variables[2]));
            startBranch(&call.variables[0], {astChild(&call.variables[1])},
                        std::move(false_items), item.resource_effects_enabled, work);
            continue;
        }
        if (checked)
            processResourceCall(node, work);
        switch (node->type) {
            case ESHKOL_VAR: {
                std::string name = getVarName(node);
                if (!name.empty()) {
                    VariableInfo* info = lookupVariable(name);
                    if (info && (info->state == State::MOVED ||
                                 info->state == State::MAYBE_MOVED) &&
                        !(strict_resources_ && allowed_resource_use_nodes_.count(node)) &&
                        !(checked && info->resource_kind != ResourceKind::NONE)) {
                        reportError("Use of moved value '" + name + "'");
                    }
                    if (info) {
                        for (const auto& loan : loan_results_) {
                            if (loan.owner == info->binding_id && loan.expressions.count(node))
                                reportError("Borrowed value '" + name + "' escapes its borrow scope");
                        }
                        checkAliasUse(name, *info);
                    }
                    if (checked && info) checkVariableUse(node, name, *info);
                }
                break;
            }


            case ESHKOL_CONS:
                work.push_back(astChild(node->cons_cell.cdr));
                work.push_back(astChild(node->cons_cell.car));
                break;


            case ESHKOL_OP:
                analyzeOperation(node, item, work);
                break;


            default:
                break;
        }
    }
}

void OwnershipAnalyzer::checkVariableUse(const eshkol_ast_t* node, const std::string& name, VariableInfo& info) {
    if (info.resource_kind != ResourceKind::NONE) {
        if (allowed_resource_use_nodes_.count(node)) return;
        if (fn_ && fn_->return_nodes.count(node)) {
            if (fn_->param_ids.count(info.binding_id)) {
                reportResourceError("function '" + fn_->name + "' returns its handle parameter '" +
                    name + "'; return a handle the function acquires, or close it");
            } else if (info.lent || isBorrowed(info.binding_id)) {
                reportResourceError("borrowed resource '" + name + "' escapes its borrow scope "
                    "through a return value");
            } else if (info.resource_state == ResourceState::CLOSED ||
                       info.resource_state == ResourceState::CLOSED_OR_ERROR ||
                       info.resource_state == ResourceState::MOVED ||
                       info.resource_state == ResourceState::MAYBE_LIVE) {
                reportResourceError("function '" + fn_->name + "' returns resource '" + name +
                    "', which is " + stateText(info.resource_state));
            } else {
                recordReturnedHandle(info.resource_kind, info.resource_state);
                info.moved_from_state = info.resource_state;
                info.resource_state = ResourceState::MOVED;
            }
            return;
        }
        if (info.lent || isBorrowed(info.binding_id)) {
            reportResourceError("borrowed resource '" + name + "' escapes its borrow scope; a "
                "borrowed handle may only be passed to operations that use it");
            return;
        }
        reportResourceError("resource value '" + name +
            "' is used outside a recognized owner, observer, close, move, or borrow operation");
        return;
    }
    if (fn_ && fn_->return_nodes.count(node) && !dead_) fn_->returned_value = true;
    const bool called = call_position_nodes_.count(node) != 0;
    if (called || proc_arg_nodes_.count(node) || alias_value_nodes_.count(node)) return;
    if (info.callable_effect == CallableEffect::CONTINUATION) {
        if (hasTrackedResourceBinding())
            reportResourceError("continuation '" + name + "' escapes as a value while handles are "
                "open; the checker cannot follow a re-entry into their scope");
    } else if (info.callable_effect == CallableEffect::LOOP) {
        if (hasTrackedResourceBinding())
            reportResourceError("loop '" + name + "' escapes as a value while handles are open; "
                "the checker follows loops only through tail calls");
    } else if (info.callable_effect == CallableEffect::USER_FUNCTION && info.function_node) {
        FnClassResult cls = classifyBinding(info);
        if (cls.cls == FnClass::Relevant)
            reportResourceError("function '" + name + "' uses handles or handle operations and "
                "escapes as a value; the checker cannot see where it is called");
    }
}

void OwnershipAnalyzer::defineFunctionInfo(VariableInfo& info, const eshkol_ast_t* node, const std::string& name) {
    if (const sr::Contract* contract = trustedResourceContract(node)) {
        info.callable_effect = CallableEffect::CONTRACT;
        info.contract = contract;
        info.is_proven_callable = true;
        return;
    }
    (void)name;
    info.callable_effect = CallableEffect::USER_FUNCTION;
    info.function_node = node;
    info.function_scope_id = currentScope().id;
    info.is_proven_callable = true;
}

void OwnershipAnalyzer::startInlineLambda(const eshkol_ast_t* node, const InlineLambda& info,
                           std::vector<WorkItem>& work) {
    const auto& lambda = node->operation.lambda_op;
    if (info.mode == sr::ProcMode::THREAD) {
        std::vector<std::set<std::string>> lexical(1);
        for (uint64_t i = 0; i < lambda.num_params; ++i)
            lexical.back().insert(getVarName(&lambda.parameters[i]));
        std::set<uint64_t> captures;
        collectCapturedResourceIds(lambda.body, lexical, captures);
        for (uint64_t id : captures) {
            std::string name;
            VariableInfo* captured = findBindingById(id, &name);
            if (captured && captured->resource_kind != ResourceKind::NONE)
                reportResourceError("handle '" + name + "' is captured by a thread body; handles "
                    "cannot cross a thread boundary in the checked fragment");
        }
    }
    std::map<uint64_t, ResourceState> before;
    if (info.mode == sr::ProcMode::MANY || info.mode == sr::ProcMode::THREAD) {
        for (const auto& scope : scope_stack_)
            for (const auto& entry : scope.variables)
                if (entry.second.resource_kind != ResourceKind::NONE)
                    before[entry.second.binding_id] = entry.second.resource_state;
        inline_pre_states_.push_back(std::move(before));
    }
    pushScope("inline lambda");
    uint64_t lent_id = 0;
    for (uint64_t i = 0; i < lambda.num_params; ++i) {
        const std::string param = getVarName(&lambda.parameters[i]);
        if (param.empty()) continue;
        VariableInfo var{State::UNOWNED, param, false, next_binding_id_++};
        var.is_defined = true;
        if (i == 0 && info.lend_kind != ResourceKind::NONE) {
            var.resource_kind = info.lend_kind;
            var.resource_state = ResourceState::LIVE;
            var.resource_alias = param;
            var.lent = true;
            lent_id = var.binding_id;
            ++borrowed_counts_[lent_id];
        }
        currentScope().variables[param] = std::move(var);
    }
    if (lambda.rest_param)
        currentScope().variables[lambda.rest_param] =
            VariableInfo{State::UNOWNED, lambda.rest_param, false, next_binding_id_++};
    WorkItem end = WorkItem::marker(WorkItem::Kind::INLINE_END, node, 0, true);
    end.binding_id = lent_id;
    work.push_back(end);
    work.push_back(WorkItem::astNode(lambda.body, true));
}

void OwnershipAnalyzer::analyzeOperation(const eshkol_ast_t* node, const WorkItem& item,
                          std::vector<WorkItem>& work) {
    const eshkol_operations_t* op = &node->operation;
    const bool checked = strict_resources_ && item.resource_effects_enabled;
    {
        enum class AstRoute { Define, Owned, Move, Borrow, Let, Letrec, Lambda, And, Cond, When, Call, Add, Sequence, WithRegion, Shared, WeakRef, The, Set, Extern, ExternVar, Do, Guard, Raise, CallCc, DynamicWind, Values, Quasiquote, Case, DefineType, OtherOperations };
        switch (eshkol::routeAstOperation(op->op,
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
            eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Letrec,
                ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::And,
                ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
            eshkol::AstRouteGroup<AstRoute::When,
                ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
            eshkol::AstRouteGroup<AstRoute::Add,
                ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP,
                ESHKOL_IF_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
            eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
            eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
            eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
            eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
            eshkol::AstRouteGroup<AstRoute::Extern, ESHKOL_EXTERN_OP>{},
            eshkol::AstRouteGroup<AstRoute::ExternVar, ESHKOL_EXTERN_VAR_OP>{},
            eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
            eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
            eshkol::AstRouteGroup<AstRoute::Values,
                ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Quasiquote,
                ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Case,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::DefineType,
                ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_QUOTE_OP, ESHKOL_TYPE_ANNOTATION_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP,
                ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP,
                ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP,
                ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_FORALL_OP, ESHKOL_LET_VALUES_OP,
                ESHKOL_LET_STAR_VALUES_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP,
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
            case AstRoute::Define: {
            std::string name = op->define_op.name ? op->define_op.name : "";
            if (name.empty()) break;
            if (!op->define_op.is_function) checkCopy(op->define_op.value);
            bool is_owned = !op->define_op.is_function && transfersOwnership(op->define_op.value);
            VariableInfo info{is_owned ? State::OWNED : State::UNOWNED,
                              name, is_owned, next_binding_id_++};
            auto existing = currentScope().variables.find(name);
            VariableInfo previous;
            bool had_previous = false;
            if (existing != currentScope().variables.end()) {
                if (checked && existing->second.is_defined &&
                    existing->second.resource_kind != ResourceKind::NONE &&
                    isLiveResourceState(existing->second.resource_state)) {
                    reportResourceError("resource '" + name +
                        "' is overwritten before it is closed");
                }
                info.binding_id = existing->second.binding_id;
                previous = existing->second;
                had_previous = true;
            } else if (scope_stack_.size() == 1) {
                auto predeclared = predeclared_.find(name);
                if (predeclared != predeclared_.end()) info.binding_id = predeclared->second;
            }
            if (op->define_op.is_function) bindFunctionFacts(info, node);
            else bindValueFacts(info, op->define_op.value);
            if (checked) {
                info.is_defined = true;
                if (const sr::Contract* stdlib_contract = verifiedStdlibContract(node)) {
                    info.callable_effect = CallableEffect::CONTRACT;
                    info.contract = stdlib_contract;
                    info.is_proven_callable = true;
                } else if (op->define_op.is_external) {
                    if (isVerifiedStdlibScalarPrimitive(node)) {
                        info.is_proven_callable = true;
                        info.is_verified_stdlib_primitive = true;
                    } else if (op->define_op.is_function) {
                        info.callable_effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                        info.unknown_reason = "'" + name + "' is an external definition";
                        info.is_proven_callable = true;
                    } else if (!isStaticDataExpression(op->define_op.value)) {
                        info.callable_effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                        reportResourceError("opaque external initializer for '" +
                            name + "' is unsupported in strict mode");
                    }
                } else if (op->define_op.is_function) {
                    defineFunctionInfo(info, node, name);
                } else {
                    bindResourceInitializer(info, op->define_op.value, name, currentScope().id);
                    if (op->define_op.value && op->define_op.value->type == ESHKOL_OP &&
                        op->define_op.value->operation.op == ESHKOL_CALL_OP &&
                        isUserFunctionCall(op->define_op.value))
                        pending_bind_[op->define_op.value] = info.binding_id;
                }
                if (had_previous && (previous.callable_effect != info.callable_effect ||
                                     previous.contract != info.contract ||
                                     previous.function_node != info.function_node))
                    ++callable_epoch_;
            }
            currentScope().variables[name] = std::move(info);
            if (checked)
                acceptDirectFactoryInitializer(op->define_op.value);
            if (op->define_op.is_function) {
                // The body is checked at each call site with the caller's
                // handle states; here only the ownership forms are walked.
                pushScope("function");
                enterBody();
                for (uint64_t i = 0; i < op->define_op.num_params; ++i) {
                    const std::string param_name = getVarName(&op->define_op.parameters[i]);
                    if (!param_name.empty()) {
                        currentScope().variables[param_name] = {
                            State::UNOWNED, param_name, false, next_binding_id_++
                        };
                    }
                }
                if (alias_tracking_ && op->define_op.rest_param)
                    currentScope().variables[op->define_op.rest_param] = {
                        State::UNOWNED, op->define_op.rest_param, false, next_binding_id_++};
                work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op, 0, false));
                work.push_back(WorkItem::astNode(op->define_op.value, false));
            } else {
                work.push_back(astChild(op->define_op.value));
            }
            break;
        }


                        case AstRoute::Owned:
            work.push_back(astChild(op->owned_op.value));
            break;


                        case AstRoute::Move: {
            std::string var_name = getVarName(op->move_op.value);
            if (alias_tracking_ && boundOutsideCurrentBody(var_name))
                reportError("Cannot move '" + var_name + "' inside a procedure or loop body that may run "
                            "more than once; it is bound outside that body");
            if (!var_name.empty()) {
                VariableInfo* info = lookupVariable(var_name);
                if (info) {
                    auto issue = hott::BorrowChecker::moveViolation(borrowState(*info),
                                                                    isBorrowed(info->binding_id));
                    if (!issue) {
                        info->state = State::MOVED;
                    } else if (*issue == hott::BorrowChecker::BorrowError::Kind::MoveWhileBorrowed) {
                        reportError("Cannot move '" + var_name + "' while it is borrowed");
                    } else if (info->state == State::MAYBE_MOVED) {
                        reportError("Move of maybe-moved value '" + var_name + "'");
                    } else if (!(checked && info->resource_kind != ResourceKind::NONE)) {
                        reportError("Double move of '" + var_name + "' - value already moved");
                    }
                    if (checked && info->resource_kind != ResourceKind::NONE) {
                        if (!accepted_move_nodes_.count(node)) {
                            reportResourceError("resource move from '" + var_name +
                                "' must initialize a new tracked owner");
                        } else if (info->resource_state == ResourceState::CLOSED ||
                            info->resource_state == ResourceState::CLOSED_OR_ERROR ||
                            info->resource_state == ResourceState::MOVED) {
                            reportResourceError("cannot move closed or already moved resource '" + var_name + "'");
                        } else if (isBorrowed(info->binding_id) || info->lent) {
                            reportResourceError("cannot move borrowed resource '" + var_name + "'");
                        } else {
                            info->moved_from_state = info->resource_state;
                            info->resource_state = ResourceState::MOVED;
                            allowed_resource_use_nodes_.insert(op->move_op.value);
                        }
                    }
                }
            } else {
                work.push_back(astChild(op->move_op.value));
            }
            break;
        }


                        case AstRoute::Borrow: {
            std::string var_name = getVarName(op->borrow_op.value);
            uint64_t borrowed_binding_id = 0;
            if (!var_name.empty()) {
                VariableInfo* info = lookupVariable(var_name);
                if (info && hott::BorrowChecker::sharedBorrowViolation(borrowState(*info), false) &&
                    !(checked && info->resource_kind != ResourceKind::NONE)) {
                    reportError("Cannot borrow moved value '" + var_name + "'");
                } else if (info) {
                    if (checked && info->resource_kind != ResourceKind::NONE) {
                        if (info->resource_state != ResourceState::LIVE)
                            reportResourceError("resource '" + var_name +
                                "' must be on a successful acquisition path before borrow (it is " +
                                stateText(info->resource_state) + ")");
                        allowed_resource_use_nodes_.insert(op->borrow_op.value);
                    }
                    borrowed_binding_id = info->binding_id;
                    ++borrowed_counts_[borrowed_binding_id];
                }
            }
            if (borrowed_binding_id) {
                work.push_back(WorkItem::unborrow(borrowed_binding_id));
                loan_results_.push_back({borrowed_binding_id, {}});
                if (op->borrow_op.num_body_exprs)
                    collectTailNodes(&op->borrow_op.body[op->borrow_op.num_body_exprs - 1],
                                     loan_results_.back().expressions, false);
            }
            for (uint64_t i = op->borrow_op.num_body_exprs; i > 0; --i)
                work.push_back(astChild(&op->borrow_op.body[i - 1]));
            if (var_name.empty()) work.push_back(astChild(op->borrow_op.value));
            break;
        }


                        case AstRoute::Let:
            pushScope("let");
            work.push_back(WorkItem::continuation(
                op->op == ESHKOL_LET_OP ? WorkItem::Kind::LET_PARALLEL_INIT
                                       : WorkItem::Kind::LET_BINDING, op, 0, item.resource_effects_enabled));
            break;


                        case AstRoute::Letrec: {
            pushScope("letrec");
            for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
                const eshkol_ast_t* binding = &op->let_op.bindings[i];
                if (binding->type == ESHKOL_CONS) {
                    std::string var_name = getVarName(binding->cons_cell.car);
                    bool is_owned = transfersOwnership(binding->cons_cell.cdr);
                    if (!var_name.empty()) {
                        currentScope().variables[var_name] = {
                            is_owned ? State::OWNED : State::UNOWNED, "", is_owned, next_binding_id_++
                        };
                        currentScope().variables[var_name].is_defined = true;
                    }
                }
            }
            for (uint64_t i = 0; record_procs_ && i < op->let_op.num_bindings; ++i) {
                const eshkol_ast_t* binding = &op->let_op.bindings[i];
                if (binding->type != ESHKOL_CONS) continue;
                auto bound = currentScope().variables.find(getVarName(binding->cons_cell.car));
                if (bound != currentScope().variables.end())
                    bindValueFacts(bound->second, binding->cons_cell.cdr);
            }
            if (checked) {
                for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
                    const eshkol_ast_t* binding = &op->let_op.bindings[i];
                    if (binding->type != ESHKOL_CONS) continue;
                    const std::string var_name = getVarName(binding->cons_cell.car);
                    VariableInfo* info = lookupVariable(var_name);
                    if (!info) continue;
                    bindResourceInitializer(*info, binding->cons_cell.cdr, var_name, currentScope().id);
                    acceptDirectFactoryInitializer(binding->cons_cell.cdr);
                    if (isUserFunctionCall(binding->cons_cell.cdr))
                        pending_bind_[binding->cons_cell.cdr] = info->binding_id;
                }
            }
            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op, 0, item.resource_effects_enabled));
            work.push_back(astChild(op->let_op.body));
            for (uint64_t i = op->let_op.num_bindings; i > 0; --i) {
                const eshkol_ast_t* binding = &op->let_op.bindings[i - 1];
                if (binding->type == ESHKOL_CONS) {
                    work.push_back(astChild(binding->cons_cell.cdr));
                }
            }
            break;
        }


                        case AstRoute::Lambda: {
            auto inline_it = checked ? inline_lambdas_.find(node) : inline_lambdas_.end();
            if (inline_it != inline_lambdas_.end()) {
                startInlineLambda(node, inline_it->second, work);
                break;
            }
            if (checked && !named_lambda_nodes_.count(node))
                checkLambdaResourceCapture(node);
            if (checked && fn_ && fn_->return_nodes.count(node) && !dead_)
                fn_->returned_value = true;
            if (alias_tracking_) {
                for (const auto& loan : loan_results_) {
                    if (!loan.expressions.count(node)) continue;
                    Reach captured;
                    mentionsOf(node, captured);
                    std::string borrowed;
                    if (captured.count(loan.owner) && findBindingById(loan.owner, &borrowed))
                        reportError("Borrowed value '" + borrowed + "' escapes its borrow scope");
                }
            }
            pushScope("lambda");
            ParamReach params;
            if (alias_tracking_) {
                auto known = lambda_param_reach_.find(node);
                if (known != lambda_param_reach_.end()) params = known->second;
                if (!immediate_lambdas_.count(node)) enterBody();
            }
            for (uint64_t i = 0; i < op->lambda_op.num_params; ++i) {
                std::string param_name = getVarName(&op->lambda_op.parameters[i]);
                if (!param_name.empty()) {
                    VariableInfo param{State::UNOWNED, "", false, next_binding_id_++};
                    param.reaches = i < params.positional.size() ? params.positional[i] : params.all;
                    currentScope().variables[param_name] = std::move(param);
                }
            }
            if (alias_tracking_ && op->lambda_op.rest_param) {
                VariableInfo rest{State::UNOWNED, "", false, next_binding_id_++};
                rest.reaches = params.all;
                for (size_t i = op->lambda_op.num_params; i < params.positional.size(); ++i)
                    rest.reaches.insert(params.positional[i].begin(), params.positional[i].end());
                currentScope().variables[op->lambda_op.rest_param] = std::move(rest);
            }
            work.push_back(WorkItem::continuation(
                WorkItem::Kind::EXIT_SCOPE, op, 0,
                strict_resources_ ? false : item.resource_effects_enabled));
            work.push_back(WorkItem::astNode(op->lambda_op.body,
                strict_resources_ ? false : item.resource_effects_enabled));
            break;
        }


                        case AstRoute::And:
            if (checked && expressionHasResourceTransition(node))
                reportResourceError("resource transitions under and/or are unsupported in the checked fragment");
            for (uint64_t i = op->sequence_op.num_expressions; i > 0; --i)
                work.push_back(astChild(&op->sequence_op.expressions[i - 1]));
            break;


                        case AstRoute::Cond:
            if (checked) {
                work.push_back(WorkItem::condClause(op->call_op.variables, op->call_op.num_vars,
                                                    0, false, true));
                break;
            }
            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                clause_nodes_.insert(&op->call_op.variables[i - 1]);
                work.push_back(astChild(&op->call_op.variables[i - 1]));
            }
            break;


                        case AstRoute::When:
            if (!follow_branches_) {
                pushItems(work, astItems(op->call_op.variables, op->call_op.num_vars, false));
            } else if (op->call_op.num_vars >= 1) {
                auto body = astItems(op->call_op.variables, op->call_op.num_vars, checked, 1);
                if (op->op == ESHKOL_WHEN_OP)
                    startBranch(&op->call_op.variables[0], std::move(body), {}, checked, work);
                else
                    startBranch(&op->call_op.variables[0], {}, std::move(body), checked, work);
                break;
            }
            break;


                        case AstRoute::Call: {
            if (alias_tracking_ && !clause_nodes_.count(node)) checkCallFlow(node);
            const bool inline_callee = checked && op->call_op.func &&
                inline_lambdas_.count(op->call_op.func) != 0;
            if (inline_callee) {
                // Arguments are evaluated before the body runs.
                work.push_back(astChild(op->call_op.func));
                for (uint64_t i = op->call_op.num_vars; i > 0; --i)
                    work.push_back(astChild(&op->call_op.variables[i - 1]));
                break;
            }
            // A builtin whose resource contract closes or takes an owned
            // handle consumes its owner once the arguments are evaluated.
            if (!checked) {
                const std::string head = getVarName(op->call_op.func);
                const sr::Contract* contract =
                    head.empty() || lookupVariable(head) ? nullptr : sr::findBuiltinContract(head.c_str());
                for (int slot = 0; contract && slot < 2; ++slot) {
                    const sr::HandleArg& handle = contract->handle_args[slot];
                    const bool consumed = handle.consumed || (slot == 0 &&
                        (contract->role == sr::Role::CLOSE || contract->consumes_handle));
                    if (!consumed || handle.index < 0 ||
                        static_cast<uint64_t>(handle.index) >= op->call_op.num_vars)
                        continue;
                    VariableInfo* owner = lookupVariable(getVarName(&op->call_op.variables[handle.index]));
                    if (!owner || !owner->is_owned_binding) continue;
                    WorkItem after = WorkItem::marker(WorkItem::Kind::CALL_AFTER, nullptr,
                                                      owner->binding_id, false);
                    after.flag = true;
                    work.push_back(after);
                }
            }
            // An applied lambda runs after its arguments are evaluated.
            if (isLambdaNode(op->call_op.func)) work.push_back(astChild(op->call_op.func));
            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                work.push_back(astChild(&op->call_op.variables[i - 1]));
            }
            if (!isLambdaNode(op->call_op.func)) work.push_back(astChild(op->call_op.func));
            break;
        }


                        case AstRoute::Add:
            for (uint64_t i = op->call_op.num_vars; i > 0; --i)
                work.push_back(astChild(&op->call_op.variables[i - 1]));
            break;


                        case AstRoute::Sequence:
            for (uint64_t i = op->sequence_op.num_expressions; i > 0; --i) {
                work.push_back(astChild(&op->sequence_op.expressions[i - 1]));
            }
            break;


                        case AstRoute::WithRegion:
            pushScope("region");
            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op, 0, item.resource_effects_enabled));
            for (uint64_t i = op->with_region_op.num_body_exprs; i > 0; --i) {
                work.push_back(astChild(&op->with_region_op.body[i - 1]));
            }
            break;


                        case AstRoute::Shared:
            work.push_back(astChild(op->shared_op.value));
            break;


                        case AstRoute::WeakRef:
            work.push_back(astChild(op->weak_ref_op.value));
            break;


                        case AstRoute::The:
            work.push_back(astChild(op->the_op.expr));
            break;


                        case AstRoute::Set:
            checkCopy(op->set_op.value);
            if (alias_tracking_ && op->set_op.name) {
                Reach assigned;
                reachOf(op->set_op.value, assigned);
                const auto owners = reachedOwners(assigned);
                if (!owners.empty())
                    reportError("Assignment to '" + std::string(op->set_op.name) +
                                "' would keep a reference to owned value '" + owners.front().name +
                                "'; transfer it with move");
                if (VariableInfo* target = lookupVariable(op->set_op.name)) {
                    target->reaches.insert(assigned.begin(), assigned.end());
                    target->proc_node = nullptr;
                    target->summary = nullptr;
                    target->loop_proc = false;
                    target->external = false;
                    target->data = target->data && neverProcedure(op->set_op.value);
                }
            }
            if (op->set_op.name) {
                auto* binding = lookupVariable(op->set_op.name);
                if (binding && isBorrowed(binding->binding_id))
                    reportError("Cannot assign to borrowed value '" + std::string(op->set_op.name) + "'");
            }
            if (checked && op->set_op.name) {
                VariableInfo* target = lookupVariable(op->set_op.name);
                if (target) {
                    if (target->resource_kind != ResourceKind::NONE) {
                        reportResourceError("set! cannot overwrite resource owner '" +
                            std::string(op->set_op.name) + "'");
                        target->resource_state = ResourceState::MAYBE_LIVE;
                    }
                    if (target->callable_effect != CallableEffect::NONE ||
                        target->is_proven_callable ||
                        callableEffectOf(op->set_op.value) != CallableEffect::NONE) {
                        target->callable_effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                        target->contract = nullptr;
                        target->function_node = nullptr;
                        target->is_proven_callable = false;
                        target->unknown_reason = "'" + std::string(op->set_op.name) +
                            "' is reassigned with set!";
                        ++callable_epoch_;
                    }
                }
                if (expressionProducesResourceValue(op->set_op.value))
                    reportResourceError("resource value escapes through set! of '" +
                        std::string(op->set_op.name) + "'");
            }
            work.push_back(astChild(op->set_op.value));
            break;


                        case AstRoute::Extern: {
            const std::string name = op->extern_op.name ? op->extern_op.name : "";
            if (!name.empty()) {
                VariableInfo info{State::UNOWNED, name, false, next_binding_id_++};
                auto existing = currentScope().variables.find(name);
                if (existing != currentScope().variables.end())
                    info.binding_id = existing->second.binding_id;
                if (const sr::Contract* stdlib_contract = verifiedStdlibContract(node)) {
                    info.callable_effect = CallableEffect::CONTRACT;
                    info.contract = stdlib_contract;
                    info.is_proven_callable = true;
                } else if (isVerifiedStdlibScalarPrimitive(node)) {
                    info.is_proven_callable = true;
                    info.is_verified_stdlib_primitive = true;
                } else {
                    info.callable_effect = CallableEffect::UNKNOWN_RESOURCE_EFFECT;
                    info.unknown_reason = "'" + name + "' is a foreign function";
                    info.is_proven_callable = true;
                }
                info.is_defined = true;
                currentScope().variables[name] = std::move(info);
            }
            break;
        }


                        case AstRoute::ExternVar:
            if (checked)
                reportResourceError("untrusted extern variable is unsupported in the checked fragment");
            break;


                        case AstRoute::Do: {
            if (!checked) {
                refuseUnfollowed(node);
                break;
            }
            std::vector<const eshkol_ast_t*> bindings;
            const eshkol_ast_t* test = nullptr;
            const eshkol_ast_t* results = nullptr;
            decomposeDo(*op, &bindings, &test, &results);
            work.push_back(WorkItem::continuation(WorkItem::Kind::DO_INSTALL, op, 0, true));
            for (size_t i = bindings.size(); i > 0; --i) {
                const auto* binding = bindings[i - 1];
                if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr &&
                    binding->cons_cell.cdr->type == ESHKOL_CONS) {
                    acceptDirectFactoryInitializer(binding->cons_cell.cdr->cons_cell.car);
                    work.push_back(WorkItem::astNode(binding->cons_cell.cdr->cons_cell.car, true));
                }
            }
            break;
        }


                        case AstRoute::Guard: {
            if (!checked) {
                refuseUnfollowed(node);
                break;
            }
            Frame frame;
            frame.kind = FrameKind::GUARD;
            frame.id = next_frame_id_++;
            frame.depth = scope_stack_.size();
            const uint64_t id = frame.id;
            frames_.push_back(std::move(frame));
            WorkItem after = WorkItem::continuation(WorkItem::Kind::GUARD_AFTER_BODY, op, 0, true);
            after.branch_id = id;
            work.push_back(after);
            pushItems(work, astItems(op->guard_op.body, op->guard_op.num_body_exprs, true));
            break;
        }


                        case AstRoute::Raise:
            if (!checked) {
                refuseUnfollowed(node);
                break;
            }
            if (alias_tracking_) {
                const std::string raised = ownerReachedBy(op->raise_op.exception);
                if (!raised.empty())
                    reportError("Raised value refers to owned value '" + raised +
                                "'; a handler the checker cannot see may keep it");
            }
            work.push_back(WorkItem::marker(WorkItem::Kind::RAISE_AFTER, node, 0, true));
            work.push_back(astChild(op->raise_op.exception));
            break;


                        case AstRoute::CallCc: {
            const eshkol_ast_t* proc = op->call_cc_op.proc;
            if (!checked) {
                refuseUnfollowed(node);
                break;
            }
            if (!proc || proc->type != ESHKOL_OP || proc->operation.op != ESHKOL_LAMBDA_OP ||
                proc->operation.lambda_op.num_params < 1) {
                if (hasTrackedResourceBinding())
                    reportResourceError("call/cc with a computed procedure while handles are open; "
                        "the checker cannot see where the continuation goes");
                work.push_back(astChild(proc));
                break;
            }
            Frame frame;
            frame.kind = FrameKind::CALLCC;
            frame.id = next_frame_id_++;
            frame.depth = scope_stack_.size();
            const uint64_t id = frame.id;
            frames_.push_back(std::move(frame));
            work.push_back(WorkItem::marker(WorkItem::Kind::CALLCC_JOIN, nullptr, id, true));
            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op, 0, true));
            pushScope("call/cc");
            const auto& lambda = proc->operation.lambda_op;
            const std::string k = getVarName(&lambda.parameters[0]);
            VariableInfo continuation{State::UNOWNED, k, false, next_binding_id_++};
            continuation.callable_effect = CallableEffect::CONTINUATION;
            continuation.frame_id = id;
            continuation.is_proven_callable = true;
            continuation.is_defined = true;
            if (!k.empty()) currentScope().variables[k] = std::move(continuation);
            work.push_back(WorkItem::astNode(lambda.body, true));
            break;
        }


                        case AstRoute::DynamicWind: {
            if (!checked) {
                refuseUnfollowed(node);
                break;
            }
            const auto& wind = op->dynamic_wind_op;
            auto thunk = [](const eshkol_ast_t* p) {
                return p && p->type == ESHKOL_OP && p->operation.op == ESHKOL_LAMBDA_OP &&
                       p->operation.lambda_op.num_params == 0;
            };
            if (!thunk(wind.before) || !thunk(wind.thunk) || !thunk(wind.after)) {
                if (hasTrackedResourceBinding())
                    reportResourceError("dynamic-wind with computed thunks while handles are open; "
                        "the checker cannot see the cleanup");
                work.push_back(astChild(wind.after));
                work.push_back(astChild(wind.thunk));
                work.push_back(astChild(wind.before));
                break;
            }
            InlineLambda once;
            once.mode = sr::ProcMode::ONCE;
            inline_lambdas_[wind.before] = once;
            inline_lambdas_[wind.thunk] = once;
            inline_lambdas_[wind.after] = once;
            const uint64_t id = next_frame_id_++;
            work.push_back(WorkItem::marker(WorkItem::Kind::WIND_AFTER_RAISES, wind.after, id, true));
            work.push_back(WorkItem::astNode(wind.after, true));
            work.push_back(WorkItem::marker(WorkItem::Kind::WIND_AFTER_BODY, nullptr, id, true));
            work.push_back(WorkItem::astNode(wind.thunk, true));
            work.push_back(WorkItem::marker(WorkItem::Kind::WIND_ENTER, nullptr, id, true));
            work.push_back(WorkItem::astNode(wind.before, true));
            break;
        }


                        case AstRoute::Values:
            refuseUnfollowed(node);
            if (checked)
                reportResourceError("multiple-value resource flow is unsupported in the checked fragment");
            break;


                        case AstRoute::Quasiquote:
            refuseUnfollowed(node);
            if (checked)
                reportResourceError("quasiquote/unquote evaluation is unsupported in the checked fragment");
            break;


                        case AstRoute::Case:
            refuseUnfollowed(node);
            if (checked)
                reportResourceError("case and match are not followed by the strict resource checker; "
                    "use cond or if for resource flow");
            break;


                        case AstRoute::DefineType:
            break;
                        case AstRoute::OtherOperations:
            refuseUnfollowed(node);
            if (checked)
                reportResourceError("operator form " +
                    std::to_string(static_cast<int>(op->op)) +
                    " has no strict resource traversal summary");
            break;


        }
    }
}


} // namespace ownership_detail
} // namespace eshkol
