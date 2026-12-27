/*
 * post_cubical.cpp — Directed Interval 2 (monotone distributive lattice) &
 * Miller Pattern-Unification Metavariable Solver (ADR-0066 Phase 5).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include <eshkol/types/post_cubical.h>

#include <algorithm>

namespace eshkol::hott::post_cubical {

namespace {

bool subset_of(const std::vector<DirDim>& a, const std::vector<DirDim>& b) {
    return std::includes(b.begin(), b.end(), a.begin(), a.end());
}

DirFormula normalize_dir(std::vector<std::vector<DirDim>> clauses) {
    for (auto& c : clauses) {
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
    }
    std::sort(clauses.begin(), clauses.end());
    clauses.erase(std::unique(clauses.begin(), clauses.end()), clauses.end());
    /* Antichain minimization: if c1 ⊆ c2, then (c1 ∨ c2) = c1. */
    std::vector<std::vector<DirDim>> out;
    for (size_t i = 0; i < clauses.size(); ++i) {
        bool subsumed = false;
        for (size_t j = 0; j < clauses.size(); ++j) {
            if (i != j && subset_of(clauses[j], clauses[i])) {
                subsumed = true;
                break;
            }
        }
        if (!subsumed) out.push_back(clauses[i]);
    }
    DirFormula f;
    f.dnf = std::move(out);
    return f;
}

}  // namespace

DirFormula DirFormula::join(const DirFormula& o) const {
    std::vector<std::vector<DirDim>> all = dnf;
    all.insert(all.end(), o.dnf.begin(), o.dnf.end());
    return normalize_dir(std::move(all));
}

DirFormula DirFormula::meet(const DirFormula& o) const {
    std::vector<std::vector<DirDim>> out;
    for (const auto& c1 : dnf) {
        for (const auto& c2 : o.dnf) {
            std::vector<DirDim> merged = c1;
            merged.insert(merged.end(), c2.begin(), c2.end());
            out.push_back(std::move(merged));
        }
    }
    return normalize_dir(std::move(out));
}

DirFormula DirFormula::subst(DirDim d, const DirFormula& r) const {
    DirFormula acc = DirFormula::zero();
    for (const auto& c : dnf) {
        DirFormula term = DirFormula::one();
        for (DirDim atom_d : c) {
            term = term.meet(atom_d == d ? r : DirFormula::atom(atom_d));
        }
        acc = acc.join(term);
    }
    return acc;
}

bool DirFormula::leq(const DirFormula& o) const {
    /* In a distributive lattice: a <= b iff (a ∨ b) == b. */
    return this->join(o) == o;
}

/* ── Miller Pattern-Unification Metavariable Store ── */

MetaTerm MetaStore::zonk(const MetaTerm& t) const {
    if (t.kind == MetaTermKind::Meta) {
        auto it = solutions_.find(t.meta_id);
        if (it != solutions_.end()) return zonk(it->second);
        return t;
    }
    if (t.kind == MetaTermKind::App) {
        MetaTerm out = t;
        for (auto& a : out.args) a = zonk(a);
        return out;
    }
    return t;
}

bool MetaStore::occurs(MetaId m, const MetaTerm& t) const {
    if (t.kind == MetaTermKind::Meta) {
        if (t.meta_id == m) return true;
        auto it = solutions_.find(t.meta_id);
        if (it != solutions_.end()) return occurs(m, it->second);
        return false;
    }
    if (t.kind == MetaTermKind::App) {
        for (const auto& a : t.args) {
            if (occurs(m, a)) return true;
        }
    }
    return false;
}

bool MetaStore::unify(const MetaTerm& lhs, const MetaTerm& rhs, std::string* err_out) {
    const MetaTerm a = zonk(lhs);
    const MetaTerm b = zonk(rhs);

    if (a.kind == MetaTermKind::Meta && b.kind == MetaTermKind::Meta && a.meta_id == b.meta_id) {
        return true;
    }
    if (a.kind == MetaTermKind::Meta) {
        if (occurs(a.meta_id, b)) {
            if (err_out) *err_out = "occurs check failed (infinite type/dimension)";
            return false;
        }
        solutions_[a.meta_id] = b;
        return true;
    }
    if (b.kind == MetaTermKind::Meta) {
        if (occurs(b.meta_id, a)) {
            if (err_out) *err_out = "occurs check failed (infinite type/dimension)";
            return false;
        }
        solutions_[b.meta_id] = a;
        return true;
    }
    if (a.kind != b.kind) {
        if (err_out) *err_out = "constructor mismatch";
        return false;
    }
    switch (a.kind) {
        case MetaTermKind::ConstNat:
            if (a.nat_val != b.nat_val) {
                if (err_out) *err_out = "dimension mismatch";
                return false;
            }
            return true;
        case MetaTermKind::Var:
            if (a.name != b.name) {
                if (err_out) *err_out = "variable mismatch";
                return false;
            }
            return true;
        case MetaTermKind::App:
            if (a.name != b.name || a.args.size() != b.args.size()) {
                if (err_out) *err_out = "application head/arity mismatch";
                return false;
            }
            for (size_t i = 0; i < a.args.size(); ++i) {
                if (!unify(a.args[i], b.args[i], err_out)) return false;
            }
            return true;
        case MetaTermKind::Meta:
            return true;
    }
    return false;
}

std::optional<MetaTerm> MetaStore::lookup(MetaId m) const {
    auto it = solutions_.find(m);
    if (it == solutions_.end()) return std::nullopt;
    return zonk(it->second);
}

}  // namespace eshkol::hott::post_cubical
