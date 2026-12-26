/*
 * escape_analyzer.h — Compile-time escape analysis for stack/region/shared
 * allocation decisions, extracted from exe/eshkol-run.cpp for shared use
 * across eshkol-run, eshkol-repl, eshkol-lsp, and Typed HIR.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_FRONTEND_ESCAPE_ANALYZER_H
#define ESHKOL_FRONTEND_ESCAPE_ANALYZER_H

#include <eshkol/eshkol.h>
#include <eshkol/logger.h>
#include <map>
#include <set>
#include <string>
#include <vector>

class EscapeAnalyzer {
public:
    // Escape classification - determines allocation strategy
    enum class EscapeKind {
        NO_ESCAPE,      // Value stays in scope → Stack allocation
        RETURN_ESCAPE,  // Value returned from function → Caller's region
        CLOSURE_ESCAPE, // Value captured by closure → Shared (ref-counted)
        GLOBAL_ESCAPE   // Value stored in global/mutable → Shared (ref-counted)
    };

    // Allocation strategy based on escape analysis
    enum class AllocationStrategy {
        STACK,          // Fast bump-pointer, freed on scope exit
        REGION,         // Arena allocation, freed with region
        SHARED          // Reference-counted, freed when count hits zero
    };

    // Node in the escape graph representing a value
    struct EscapeNode {
        std::string name;           // Variable/value name (for debugging)
        EscapeKind escape_kind;     // Current escape classification
        AllocationStrategy strategy;// Determined allocation strategy
        std::set<std::string> flows_to;  // Values this flows into
        std::set<std::string> flows_from;// Values that flow into this
        bool is_return_value;       // Is this a return value?
        bool is_closure_captured;   // Captured by a closure?
        bool is_globally_stored;    // Stored in global/mutable location?
        int scope_depth;            // Lexical scope depth
    };

    // Scope for tracking values
    struct EscapeScope {
        std::string name;
        int depth;
        std::set<std::string> local_values;  // Values defined in this scope
        std::string return_target;           // What variable receives our return?
    };

    EscapeAnalyzer() : current_depth_(0), in_lambda_(false) {}

    // Run escape analysis on all ASTs
    bool analyze(const std::vector<eshkol_ast_t>& asts) {
        escape_graph_.clear();
        scope_stack_.clear();
        current_depth_ = 0;
        in_lambda_ = false;

        // Push global scope
        pushScope("global");

        for (const auto& ast : asts) {
            analyzeAST(&ast);
        }

        popScope();

        // Compute final escape classifications
        computeEscapeKinds();

        // Determine allocation strategies
        determineAllocationStrategies();

        return true;  // Escape analysis is informational, doesn't fail
    }

    // Print escape analysis results (for debugging)
    void printAnalysis() const {
        eshkol_debug("=== Escape Analysis Results ===");
        for (const auto& [name, node] : escape_graph_) {
            const char* escape_str = "unknown";
            switch (node.escape_kind) {
                case EscapeKind::NO_ESCAPE: escape_str = "no-escape"; break;
                case EscapeKind::RETURN_ESCAPE: escape_str = "return"; break;
                case EscapeKind::CLOSURE_ESCAPE: escape_str = "closure"; break;
                case EscapeKind::GLOBAL_ESCAPE: escape_str = "global"; break;
            }
            const char* alloc_str = "unknown";
            switch (node.strategy) {
                case AllocationStrategy::STACK: alloc_str = "stack"; break;
                case AllocationStrategy::REGION: alloc_str = "region"; break;
                case AllocationStrategy::SHARED: alloc_str = "shared"; break;
            }
            eshkol_debug("  %s: escape=%s, alloc=%s",
                        name.c_str(), escape_str, alloc_str);
        }
    }

private:
    std::map<std::string, EscapeNode> escape_graph_;
    std::vector<EscapeScope> scope_stack_;
    int current_depth_;
    bool in_lambda_;
    std::set<std::string> captured_by_current_lambda_;

    void pushScope(const std::string& name) {
        scope_stack_.push_back({name, current_depth_, {}, ""});
        current_depth_++;
    }

    void popScope() {
        if (!scope_stack_.empty()) {
            scope_stack_.pop_back();
            current_depth_--;
        }
    }

    EscapeScope& currentScope() {
        return scope_stack_.back();
    }

    // Register a new value in the escape graph
    void registerValue(const std::string& name, bool is_return = false) {
        if (escape_graph_.find(name) == escape_graph_.end()) {
            EscapeNode node;
            node.name = name;
            node.escape_kind = EscapeKind::NO_ESCAPE;
            node.strategy = AllocationStrategy::STACK;
            node.is_return_value = is_return;
            node.is_closure_captured = false;
            node.is_globally_stored = false;
            node.scope_depth = current_depth_;
            escape_graph_[name] = node;
        }
        currentScope().local_values.insert(name);
    }

    // Record that value 'from' flows into value 'to'
    void recordFlow(const std::string& from, const std::string& to) {
        if (escape_graph_.find(from) != escape_graph_.end()) {
            escape_graph_[from].flows_to.insert(to);
        }
        if (escape_graph_.find(to) != escape_graph_.end()) {
            escape_graph_[to].flows_from.insert(from);
        }
    }

    // Mark a value as captured by a closure
    void markClosureCaptured(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_closure_captured = true;
        }
    }

    // Mark a value as stored globally
    void markGloballyStored(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_globally_stored = true;
        }
    }

    // Mark a value as being returned
    void markAsReturn(const std::string& name) {
        auto it = escape_graph_.find(name);
        if (it != escape_graph_.end()) {
            it->second.is_return_value = true;
        }
    }

    // Get variable name from AST
    std::string getVarName(const eshkol_ast_t* ast) {
        if (ast && ast->type == ESHKOL_VAR && ast->variable.id) {
            return ast->variable.id;
        }
        return "";
    }

    // Generate unique name for anonymous values
    int anon_counter_ = 0;

    struct WorkItem {
        enum class Kind { AST, LET_BINDING, EXIT_SCOPE, LET_EXIT, LAMBDA_EXIT };
        Kind kind = Kind::AST;
        const eshkol_ast_t* ast = nullptr;
        const eshkol_operations_t* op = nullptr;
        uint64_t index = 0;
        bool previous_in_lambda = false;
        std::set<std::string> previous_captured;

        static WorkItem astNode(const eshkol_ast_t* node) {
            WorkItem item;
            item.ast = node;
            return item;
        }
        static WorkItem continuation(Kind kind, const eshkol_operations_t* op,
                                     uint64_t index = 0) {
            WorkItem item;
            item.kind = kind;
            item.op = op;
            item.index = index;
            return item;
        }
        static WorkItem lambdaExit(const eshkol_operations_t* op, bool was_in_lambda,
                                   std::set<std::string> previous_captured) {
            WorkItem item;
            item.kind = Kind::LAMBDA_EXIT;
            item.op = op;
            item.previous_in_lambda = was_in_lambda;
            item.previous_captured = std::move(previous_captured);
            return item;
        }
    };

    void analyzeAST(const eshkol_ast_t* ast) {
        if (!ast) return;

        // Heap-backed records preserve scope and lambda cleanup without recursion.
        std::vector<WorkItem> work;
        work.push_back(WorkItem::astNode(ast));

        while (!work.empty()) {
            WorkItem item = std::move(work.back());
            work.pop_back();

            if (item.kind == WorkItem::Kind::EXIT_SCOPE) {
                popScope();
                continue;
            }
            if (item.kind == WorkItem::Kind::LET_EXIT) {
                std::string body_name = getVarName(item.ast);
                if (!body_name.empty() && currentScope().local_values.count(body_name) > 0) {
                    markAsReturn(body_name);
                }
                popScope();
                continue;
            }
            if (item.kind == WorkItem::Kind::LAMBDA_EXIT) {
                std::string body_name = getVarName(item.op->lambda_op.body);
                if (!body_name.empty() && currentScope().local_values.count(body_name) > 0) {
                    markAsReturn(body_name);
                }
                popScope();
                captured_by_current_lambda_ = std::move(item.previous_captured);
                in_lambda_ = item.previous_in_lambda;
                continue;
            }
            if (item.kind == WorkItem::Kind::LET_BINDING) {
                if (item.index == item.op->let_op.num_bindings) {
                    work.push_back(WorkItem::continuation(WorkItem::Kind::LET_EXIT, item.op));
                    work.back().ast = item.op->let_op.body;
                    work.push_back(WorkItem::astNode(item.op->let_op.body));
                    continue;
                }
                const eshkol_ast_t* binding = &item.op->let_op.bindings[item.index];
                work.push_back(WorkItem::continuation(
                    WorkItem::Kind::LET_BINDING, item.op, item.index + 1));
                if (binding->type == ESHKOL_CONS) {
                    std::string var_name = getVarName(binding->cons_cell.car);
                    if (!var_name.empty()) {
                        registerValue(var_name);
                        std::string value_name = getVarName(binding->cons_cell.cdr);
                        if (!value_name.empty()) {
                            recordFlow(value_name, var_name);
                        }
                    }
                    work.push_back(WorkItem::astNode(binding->cons_cell.cdr));
                }
                continue;
            }

            if (!item.ast) continue;
            const eshkol_ast_t* node = item.ast;
            switch (node->type) {
                case ESHKOL_VAR: {
                    std::string name = getVarName(node);
                    if (in_lambda_ && !name.empty()) {
                        for (int i = static_cast<int>(scope_stack_.size()) - 2; i >= 0; --i) {
                            if (scope_stack_[i].local_values.count(name) > 0) {
                                markClosureCaptured(name);
                                captured_by_current_lambda_.insert(name);
                                break;
                            }
                        }
                    }
                    break;
                }

                case ESHKOL_CONS:
                    work.push_back(WorkItem::astNode(node->cons_cell.cdr));
                    work.push_back(WorkItem::astNode(node->cons_cell.car));
                    break;

                case ESHKOL_OP: {
                    const eshkol_operations_t* op = &node->operation;
                    switch (op->op) {
                        case ESHKOL_DEFINE_OP: {
                            std::string name = op->define_op.name ? op->define_op.name : "";
                            if (!name.empty()) {
                                registerValue(name);
                                if (current_depth_ == 1) {
                                    markGloballyStored(name);
                                }
                                std::string value_name = getVarName(op->define_op.value);
                                if (!value_name.empty()) {
                                    recordFlow(value_name, name);
                                }
                                work.push_back(WorkItem::astNode(op->define_op.value));
                            }
                            break;
                        }

                        case ESHKOL_LET_OP:
                        case ESHKOL_LET_STAR_OP:
                            pushScope("let");
                            work.push_back(WorkItem::continuation(WorkItem::Kind::LET_BINDING, op));
                            break;

                        case ESHKOL_LETREC_OP: {
                            pushScope("letrec");
                            for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
                                const eshkol_ast_t* binding = &op->let_op.bindings[i];
                                if (binding->type == ESHKOL_CONS) {
                                    std::string var_name = getVarName(binding->cons_cell.car);
                                    if (!var_name.empty()) registerValue(var_name);
                                }
                            }
                            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op));
                            work.push_back(WorkItem::astNode(op->let_op.body));
                            for (uint64_t i = op->let_op.num_bindings; i > 0; --i) {
                                const eshkol_ast_t* binding = &op->let_op.bindings[i - 1];
                                if (binding->type == ESHKOL_CONS) {
                                    work.push_back(WorkItem::astNode(binding->cons_cell.cdr));
                                }
                            }
                            break;
                        }

                        case ESHKOL_LAMBDA_OP: {
                            bool was_in_lambda = in_lambda_;
                            std::set<std::string> previous_captured =
                                std::move(captured_by_current_lambda_);
                            captured_by_current_lambda_.clear();
                            in_lambda_ = true;

                            pushScope("lambda");
                            for (uint64_t i = 0; i < op->lambda_op.num_params; ++i) {
                                std::string param_name = getVarName(&op->lambda_op.parameters[i]);
                                if (!param_name.empty()) registerValue(param_name);
                            }

                            work.push_back(WorkItem::lambdaExit(
                                op, was_in_lambda, std::move(previous_captured)));
                            work.push_back(WorkItem::astNode(op->lambda_op.body));
                            break;
                        }

                        case ESHKOL_CALL_OP:
                            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->call_op.variables[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->call_op.func));
                            break;

                        case ESHKOL_SET_OP: {
                            std::string target = op->set_op.name ? op->set_op.name : "";
                            if (!target.empty()) {
                                bool in_outer_scope = false;
                                for (int i = static_cast<int>(scope_stack_.size()) - 2; i >= 0; --i) {
                                    if (scope_stack_[i].local_values.count(target) > 0) {
                                        in_outer_scope = true;
                                        break;
                                    }
                                }
                                if (in_outer_scope || current_depth_ == 1) {
                                    std::string value_name = getVarName(op->set_op.value);
                                    if (!value_name.empty()) markGloballyStored(value_name);
                                }
                                std::string value_name = getVarName(op->set_op.value);
                                if (!value_name.empty()) recordFlow(value_name, target);
                            }
                            work.push_back(WorkItem::astNode(op->set_op.value));
                            break;
                        }

                        case ESHKOL_SEQUENCE_OP:
                            for (uint64_t i = op->sequence_op.num_expressions; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->sequence_op.expressions[i - 1]));
                            }
                            break;

                        case ESHKOL_IF_OP:
                        case ESHKOL_COND_OP:
                        case ESHKOL_AND_OP:
                        case ESHKOL_OR_OP:
                            for (uint64_t i = op->call_op.num_vars; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->call_op.variables[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->call_op.func));
                            break;

                        case ESHKOL_WITH_REGION_OP:
                            pushScope("region");
                            work.push_back(WorkItem::continuation(WorkItem::Kind::EXIT_SCOPE, op));
                            for (uint64_t i = op->with_region_op.num_body_exprs; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->with_region_op.body[i - 1]));
                            }
                            break;

                        case ESHKOL_OWNED_OP:
                            work.push_back(WorkItem::astNode(op->owned_op.value));
                            break;

                        case ESHKOL_MOVE_OP:
                            work.push_back(WorkItem::astNode(op->move_op.value));
                            break;

                        case ESHKOL_BORROW_OP:
                            for (uint64_t i = op->borrow_op.num_body_exprs; i > 0; --i) {
                                work.push_back(WorkItem::astNode(&op->borrow_op.body[i - 1]));
                            }
                            work.push_back(WorkItem::astNode(op->borrow_op.value));
                            break;

                        case ESHKOL_SHARED_OP: {
                            std::string value_name = getVarName(op->shared_op.value);
                            if (!value_name.empty()) markGloballyStored(value_name);
                            work.push_back(WorkItem::astNode(op->shared_op.value));
                            break;
                        }

                        case ESHKOL_WEAK_REF_OP:
                            work.push_back(WorkItem::astNode(op->weak_ref_op.value));
                            break;

                        default:
                            break;
                    }
                    break;
                }

                default:
                    break;
            }
        }
    }

    // Propagate escape information through the flow graph
    void computeEscapeKinds() {
        // Fixed-point iteration until no changes
        bool changed = true;
        int iterations = 0;
        const int max_iterations = 100;  // Safety limit

        while (changed && iterations < max_iterations) {
            changed = false;
            iterations++;

            for (auto& [name, node] : escape_graph_) {
                EscapeKind new_kind = node.escape_kind;

                // Check direct escape markers
                if (node.is_globally_stored) {
                    new_kind = EscapeKind::GLOBAL_ESCAPE;
                } else if (node.is_closure_captured) {
                    new_kind = std::max(new_kind, EscapeKind::CLOSURE_ESCAPE);
                } else if (node.is_return_value) {
                    new_kind = std::max(new_kind, EscapeKind::RETURN_ESCAPE);
                }

                // Propagate from flows_to (if we flow into an escaping value, we escape)
                for (const auto& target : node.flows_to) {
                    auto it = escape_graph_.find(target);
                    if (it != escape_graph_.end()) {
                        new_kind = std::max(new_kind, it->second.escape_kind);
                    }
                }

                if (new_kind != node.escape_kind) {
                    node.escape_kind = new_kind;
                    changed = true;
                }
            }
        }
    }

    // Determine allocation strategy based on escape kind
    void determineAllocationStrategies() {
        for (auto& [name, node] : escape_graph_) {
            switch (node.escape_kind) {
                case EscapeKind::NO_ESCAPE:
                    node.strategy = AllocationStrategy::STACK;
                    break;
                case EscapeKind::RETURN_ESCAPE:
                    node.strategy = AllocationStrategy::REGION;
                    break;
                case EscapeKind::CLOSURE_ESCAPE:
                case EscapeKind::GLOBAL_ESCAPE:
                    node.strategy = AllocationStrategy::SHARED;
                    break;
            }
        }
    }
};

// Global escape analyzer

#endif /* ESHKOL_FRONTEND_ESCAPE_ANALYZER_H */
