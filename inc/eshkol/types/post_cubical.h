/*
 * post_cubical.h — ADR-0066 Phase 5 Post-Cubical extensions alongside CCHM:
 *   1. Directed Interval 2 (distributive lattice 0 -> 1 WITHOUT reversal/negation)
 *      for native directed Hom_A(x, y) types and OALR region lifetime ordering r1 ⊑ r2.
 *   2. Miller Pattern-Unification Metavariable Store (inferring implicit
 *      {m k n : Nat} shape/level arguments automatically with occurs check).
 *   3. 2LTT StrictEq / Fibrant Path layer-separation guard.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_TYPES_POST_CUBICAL_H
#define ESHKOL_TYPES_POST_CUBICAL_H

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::hott::post_cubical {

/* ── 1. Directed Interval 2 (free bounded distributive lattice, NO negation!) ── */

using DirDim = uint32_t;

/** Monotone DNF over positive dimension atoms only (strictly non-invertible). */
struct DirFormula {
    std::vector<std::vector<DirDim>> dnf; /**< sorted antichain of sorted atom lists */

    static DirFormula zero() { return DirFormula{}; }
    static DirFormula one() { DirFormula f; f.dnf.push_back({}); return f; }
    static DirFormula atom(DirDim d) { DirFormula f; f.dnf.push_back({d}); return f; }

    bool isZero() const { return dnf.empty(); }
    bool isOne() const { return dnf.size() == 1 && dnf[0].empty(); }
    DirFormula meet(const DirFormula& o) const;
    DirFormula join(const DirFormula& o) const;
    DirFormula subst(DirDim d, const DirFormula& r) const;
    /** Partial order r1 <= r2 in the directed interval (models r1 ⊑ r2). */
    bool leq(const DirFormula& o) const;
    bool operator==(const DirFormula& o) const { return dnf == o.dnf; }
};

/* ── 2. Miller Pattern-Unification Metavariables (for implicit {m k n : Nat}) ── */

using MetaId = uint32_t;

enum class MetaTermKind : uint8_t {
    ConstNat = 0,
    Var = 1,
    Meta = 2,
    App = 3
};

struct MetaTerm {
    MetaTermKind kind{MetaTermKind::ConstNat};
    int64_t nat_val{0};
    std::string name;
    MetaId meta_id{0};
    std::vector<MetaTerm> args;

    static MetaTerm nat(int64_t n) { MetaTerm t; t.kind = MetaTermKind::ConstNat; t.nat_val = n; return t; }
    static MetaTerm var(std::string s) { MetaTerm t; t.kind = MetaTermKind::Var; t.name = std::move(s); return t; }
    static MetaTerm meta(MetaId m) { MetaTerm t; t.kind = MetaTermKind::Meta; t.meta_id = m; return t; }
    static MetaTerm app(std::string head, std::vector<MetaTerm> as) {
        MetaTerm t; t.kind = MetaTermKind::App; t.name = std::move(head); t.args = std::move(as); return t;
    }
};

class MetaStore {
public:
    MetaId fresh() { return ++next_id_; }
    MetaTerm zonk(const MetaTerm& t) const;
    bool occurs(MetaId m, const MetaTerm& t) const;
    /** First-order Miller pattern unification with occurs check. */
    bool unify(const MetaTerm& lhs, const MetaTerm& rhs, std::string* err_out = nullptr);
    std::optional<MetaTerm> lookup(MetaId m) const;

private:
    MetaId next_id_{0};
    std::unordered_map<MetaId, MetaTerm> solutions_;
};

}  // namespace eshkol::hott::post_cubical

#endif  // ESHKOL_TYPES_POST_CUBICAL_H
