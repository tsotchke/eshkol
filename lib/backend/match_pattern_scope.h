/*
 * match_pattern_scope.h — Shared match-pattern scope collector used across
 * LLVM codegen translation units (control flow, AST scanning, closure analysis).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_BACKEND_MATCH_PATTERN_SCOPE_H
#define ESHKOL_BACKEND_MATCH_PATTERN_SCOPE_H

#include <eshkol/eshkol.h>

#include <string>
#include <unordered_set>
#include <vector>

// Pattern expressions see the enclosing environment. Bindings introduced
// by the pattern enter scope together for the guard and clause body.
struct PatternScope {
    std::unordered_set<std::string> names;
    std::vector<const eshkol_ast_t*> expressions;

    void collect(const eshkol_pattern_t* root) {
        if (!root) return;
        std::vector<const eshkol_pattern_t*> work{root};
        while (!work.empty()) {
            const eshkol_pattern_t* p = work.back();
            work.pop_back();
            if (!p) continue;
            switch (p->type) {
                case PATTERN_LITERAL:
                    expressions.push_back(p->literal.value);
                    break;
                case PATTERN_VARIABLE:
                    names.insert(p->variable.name);
                    break;
                case PATTERN_PREDICATE:
                    expressions.push_back(p->predicate.predicate);
                    if (p->predicate.binding_name) names.insert(p->predicate.binding_name);
                    break;
                case PATTERN_CONS:
                    if (p->cons.cdr_pattern) work.push_back(p->cons.cdr_pattern);
                    if (p->cons.car_pattern) work.push_back(p->cons.car_pattern);
                    break;
                case PATTERN_LIST:
                case PATTERN_VECTOR:
                    for (uint64_t i = p->list.num_patterns; i-- > 0;)
                        if (p->list.patterns[i]) work.push_back(p->list.patterns[i]);
                    break;
                case PATTERN_OR:
                    for (uint64_t i = p->or_pat.num_patterns; i-- > 0;)
                        if (p->or_pat.patterns[i]) work.push_back(p->or_pat.patterns[i]);
                    break;
                default:
                    break;
            }
        }
    }
};

template <class Scan>
inline bool matchUsesOuterName(const eshkol_operations_t* op, const std::string& name, Scan scan) {
    if (scan(op->match_op.expr)) return true;
    for (uint64_t i = 0; i < op->match_op.num_clauses; ++i) {
        const auto& clause = op->match_op.clauses[i];
        PatternScope scope;
        scope.collect(clause.pattern);
        for (auto* expr : scope.expressions)
            if (scan(expr)) return true;
        if (!scope.names.count(name) && (scan(clause.guard) || scan(clause.body))) return true;
    }
    return false;
}

#endif  // ESHKOL_BACKEND_MATCH_PATTERN_SCOPE_H
