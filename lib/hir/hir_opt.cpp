/*
 * hir_opt.cpp — Backend-independent HIR optimization passes (ADR-0004).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir_opt.h>

#include <unordered_map>
#include <unordered_set>

namespace eshkol::hir {

namespace {

bool is_scalar_literal(const HirNode* n) {
    return n && (n->kind == HirKind::LiteralInt ||
                 n->kind == HirKind::LiteralFloat ||
                 n->kind == HirKind::LiteralBool ||
                 n->kind == HirKind::Unit);
}

bool is_pure_tree(const HirModule& mod, HirNodeId id) {
    const HirNode* n = mod.node(id);
    if (!n) return true;
    if (n->effects != EFFECT_PURE) return false;
    switch (n->kind) {
        case HirKind::Set:
        case HirKind::Close:
        case HirKind::Drop:
        case HirKind::EffectPerform:
            return false;
        case HirKind::Call: {
            const std::string& op = n->text;
            const bool pure_prim = (op == "+" || op == "-" || op == "*" ||
                                    op == "=" || op == "<" || op == ">" ||
                                    op == "<=" || op == ">=" || op == "not");
            if (!pure_prim) return false;
            break;
        }
        default:
            break;
    }
    for (HirNodeId ch : n->children) {
        if (!is_pure_tree(mod, ch)) return false;
    }
    for (const HirBinding& b : n->bindings) {
        if (b.init != kInvalidHirNode && !is_pure_tree(mod, b.init)) return false;
    }
    return true;
}

void collect_used_places(const HirModule& mod, HirNodeId id, std::unordered_set<PlaceId>& used) {
    const HirNode* n = mod.node(id);
    if (!n) return;
    if (n->kind == HirKind::Var || n->kind == HirKind::Move ||
        n->kind == HirKind::Borrow || n->kind == HirKind::Set ||
        n->kind == HirKind::Drop || n->kind == HirKind::Close) {
        if (n->place != kInvalidPlace) used.insert(n->place);
    }
    for (const HirBinding& b : n->bindings) {
        if (b.init != kInvalidHirNode) collect_used_places(mod, b.init, used);
    }
    for (HirNodeId ch : n->children) {
        collect_used_places(mod, ch, used);
    }
}

struct OptEnv {
    std::unordered_map<PlaceId, HirNodeId> const_places;
    std::unordered_map<std::string, HirNodeId> inlineable_fns;
};

void collect_mutated_places(const HirModule& mod, std::unordered_set<PlaceId>& mutated) {
    for (const HirNode& n : mod.all_nodes()) {
        if (n.kind == HirKind::Set && n.place != kInvalidPlace) {
            mutated.insert(n.place);
        }
    }
}

bool expr_calls_name(const HirModule& mod, HirNodeId id, const std::string& name) {
    const HirNode* n = mod.node(id);
    if (!n) return false;
    if (n->kind == HirKind::Call && n->text == name) return true;
    for (HirNodeId ch : n->children) {
        if (expr_calls_name(mod, ch, name)) return true;
    }
    return false;
}

HirNodeId substitute_places(const HirModule& src,
                            HirModule& dst,
                            HirNodeId id,
                            const std::unordered_map<PlaceId, HirNodeId>& subst) {
    const HirNode* n = src.node(id);
    if (!n) return kInvalidHirNode;
    if (n->kind == HirKind::Var) {
        auto it = subst.find(n->place);
        if (it != subst.end()) return it->second;
    }
    const HirNode orig = *n; /* snapshot by value: src and dst may alias */
    HirNodeId nid = dst.alloc_node(orig.kind, orig.source_node);
    {
        HirNode* dn = dst.node(nid);
        dn->type = orig.type;
        dn->effects = orig.effects;
        dn->region = orig.region;
        dn->loan = orig.loan;
        dn->place = orig.place;
        dn->mode = orig.mode;
        dn->polarity = orig.polarity;
        dn->is_mut_borrow = orig.is_mut_borrow;
        dn->has_layout_bijection = orig.has_layout_bijection;
        dn->is_noalias = orig.is_noalias;
        dn->is_readonly = orig.is_readonly;
        dn->erased = orig.erased;
        dn->int_val = orig.int_val;
        dn->float_val = orig.float_val;
        dn->bool_val = orig.bool_val;
        dn->text = orig.text;
        dn->evidence = orig.evidence;
    }
    std::vector<HirNodeId> new_children;
    new_children.reserve(orig.children.size());
    for (HirNodeId ch : orig.children) {
        new_children.push_back(substitute_places(src, dst, ch, subst));
    }
    std::vector<HirBinding> new_bindings;
    new_bindings.reserve(orig.bindings.size());
    for (const HirBinding& b : orig.bindings) {
        HirBinding nb = b;
        if (b.init != kInvalidHirNode) {
            nb.init = substitute_places(src, dst, b.init, subst);
        }
        new_bindings.push_back(std::move(nb));
    }
    dst.node(nid)->children = std::move(new_children);
    dst.node(nid)->bindings = std::move(new_bindings);
    return nid;
}

HirNodeId clone_and_opt(const HirModule& src,
                        HirModule& dst,
                        HirNodeId id,
                        HirOptStats& stats,
                        const std::unordered_set<PlaceId>& mutated,
                        OptEnv& oenv,
                        std::unordered_map<HirNodeId, HirNodeId>& memo,
                        bool& changed) {
    auto mit = memo.find(id);
    if (mit != memo.end()) return mit->second;

    const HirNode* n = src.node(id);
    if (!n) return kInvalidHirNode;

    /* Pass 5: Copy propagation of immutable scalar literals */
    if (n->kind == HirKind::Var && !mutated.count(n->place)) {
        auto cit = oenv.const_places.find(n->place);
        if (cit != oenv.const_places.end()) {
            stats.copies_propagated++;
            changed = true;
            memo[id] = cit->second;
            return cit->second;
        }
    }

    /* Optimize bindings first so Let/Lambda bodies see propagated constants */
    std::vector<HirBinding> opt_bindings;
    opt_bindings.reserve(n->bindings.size());
    std::vector<PlaceId> added_const_places;
    for (const HirBinding& b : n->bindings) {
        HirBinding nb = b;
        if (b.init != kInvalidHirNode) {
            nb.init = clone_and_opt(src, dst, b.init, stats, mutated, oenv, memo, changed);
            if (b.mode == UsageMode::Unrestricted &&
                !mutated.count(b.place) &&
                is_scalar_literal(dst.node(nb.init))) {
                oenv.const_places[b.place] = nb.init;
                added_const_places.push_back(b.place);
            }
        }
        opt_bindings.push_back(std::move(nb));
    }

    /* Recursively optimize children (bottom-up). */
    std::vector<HirNodeId> opt_children;
    opt_children.reserve(n->children.size());
    for (HirNodeId ch : n->children) {
        opt_children.push_back(clone_and_opt(src, dst, ch, stats, mutated, oenv, memo, changed));
    }

    for (PlaceId pid : added_const_places) {
        oenv.const_places.erase(pid);
    }

    /* Register non-recursive small pure function definitions for inlining */
    if (n->kind == HirKind::Define && !n->text.empty() && opt_children.size() == 1) {
        const HirNode* fn_node = dst.node(opt_children[0]);
        if (fn_node && fn_node->kind == HirKind::Lambda &&
            fn_node->children.size() == 1 &&
            !expr_calls_name(dst, fn_node->children[0], n->text)) {
            oenv.inlineable_fns[n->text] = opt_children[0];
        }
    }

    auto make_like = [&](HirKind k) -> HirNodeId {
        HirNodeId nid = dst.alloc_node(k, n->source_node);
        HirNode* dn = dst.node(nid);
        dn->type = n->type;
        dn->effects = n->effects;
        dn->region = n->region;
        dn->loan = n->loan;
        dn->place = n->place;
        dn->mode = n->mode;
        dn->is_mut_borrow = n->is_mut_borrow;
        dn->erased = n->erased;
        dn->int_val = n->int_val;
        dn->float_val = n->float_val;
        dn->bool_val = n->bool_val;
        dn->text = n->text;
        dn->evidence = n->evidence;
        dn->polarity = n->polarity;
        dn->has_layout_bijection = n->has_layout_bijection;
        dn->is_noalias = n->is_noalias;
        dn->is_readonly = n->is_readonly;
        return nid;
    };

    /* Pass 5a (ADR-0066): Polarized Sequent Cut Elimination:
     *   Cut(v, MuTilde(x, body)) -> body[x := v]
     *   ShiftDown(ShiftUp(v))    -> v
     *   ShiftUp(ShiftDown(e))    -> e */
    if (n->kind == HirKind::Cut && opt_children.size() == 2) {
        const HirNode* coterm = dst.node(opt_children[1]);
        if (coterm && coterm->kind == HirKind::MuTilde &&
            coterm->bindings.size() == 1 && coterm->children.size() == 1) {
            std::unordered_map<PlaceId, HirNodeId> subst;
            subst[coterm->bindings[0].place] = opt_children[0];
            HirNodeId reduced = substitute_places(dst, dst, coterm->children[0], subst);
            stats.cuts_eliminated++;
            changed = true;
            memo[id] = reduced;
            return reduced;
        }
    }
    if ((n->kind == HirKind::ShiftDown || n->kind == HirKind::ShiftUp) && opt_children.size() == 1) {
        const HirNode* inner = dst.node(opt_children[0]);
        const bool cancels = inner && inner->children.size() == 1 &&
                             ((n->kind == HirKind::ShiftDown && inner->kind == HirKind::ShiftUp) ||
                              (n->kind == HirKind::ShiftUp && inner->kind == HirKind::ShiftDown));
        if (cancels) {
            stats.cuts_eliminated++;
            changed = true;
            memo[id] = inner->children[0];
            return inner->children[0];
        }
    }

    /* Pass 5b (ADR-0066): Elementwise Tensor Fusion (zero-temporary FMA):
     *   TensorOp("tensor-add", TensorOp("tensor-mul", a, b), c) -> TensorOp("tensor-fma", a, b, c) */
    if (n->kind == HirKind::TensorOp && n->text == "tensor-add" && opt_children.size() == 2) {
        const HirNode* lhs = dst.node(opt_children[0]);
        const HirNode* rhs = dst.node(opt_children[1]);
        if (lhs && lhs->kind == HirKind::TensorOp && lhs->text == "tensor-mul" &&
            lhs->children.size() == 2) {
            HirNodeId fused = make_like(HirKind::TensorOp);
            HirNode* fn = dst.node(fused);
            fn->text = "tensor-fma";
            fn->children = {lhs->children[0], lhs->children[1], opt_children[1]};
            stats.tensor_ops_fused++;
            changed = true;
            memo[id] = fused;
            return fused;
        }
        if (rhs && rhs->kind == HirKind::TensorOp && rhs->text == "tensor-mul" &&
            rhs->children.size() == 2) {
            HirNodeId fused = make_like(HirKind::TensorOp);
            HirNode* fn = dst.node(fused);
            fn->text = "tensor-fma";
            fn->children = {rhs->children[0], rhs->children[1], opt_children[0]};
            stats.tensor_ops_fused++;
            changed = true;
            memo[id] = fused;
            return fused;
        }
    }
    /* Pass 5c (ADR-0066 APL/Fortran algebraic fusion):
     *   tensor-reduce-add(tensor-mul(a, b)) -> tensor-dot(a, b)
     *   tensor-transpose(tensor-transpose(x)) -> x
     *   tensor-reverse(tensor-reverse(x))     -> x */
    if (n->kind == HirKind::TensorOp && opt_children.size() == 1) {
        const HirNode* inner = dst.node(opt_children[0]);
        if (n->text == "tensor-reduce-add" && inner &&
            inner->kind == HirKind::TensorOp && inner->text == "tensor-mul" &&
            inner->children.size() == 2) {
            HirNodeId dot = make_like(HirKind::TensorOp);
            HirNode* dn = dst.node(dot);
            dn->text = "tensor-dot";
            dn->children = {inner->children[0], inner->children[1]};
            stats.tensor_ops_fused++;
            changed = true;
            memo[id] = dot;
            return dot;
        }
        if ((n->text == "tensor-transpose" || n->text == "tensor-reverse") &&
            inner && inner->kind == HirKind::TensorOp && inner->text == n->text &&
            inner->children.size() == 1) {
            stats.tensor_ops_fused++;
            changed = true;
            memo[id] = inner->children[0];
            return inner->children[0];
        }
    }

    /* Pass 6: Small pure user-function inlining */
    if (n->kind == HirKind::Call && !n->text.empty()) {
        auto fit = oenv.inlineable_fns.find(n->text);
        if (fit != oenv.inlineable_fns.end()) {
            const HirNode* lfn = dst.node(fit->second);
            if (lfn && lfn->kind == HirKind::Lambda &&
                lfn->bindings.size() == opt_children.size() &&
                lfn->children.size() == 1) {
                bool all_scalar_args = true;
                for (HirNodeId arg : opt_children) {
                    if (!is_scalar_literal(dst.node(arg))) {
                        all_scalar_args = false;
                        break;
                    }
                }
                if (all_scalar_args) {
                    std::unordered_map<PlaceId, HirNodeId> subst;
                    for (size_t i = 0; i < lfn->bindings.size(); ++i) {
                        subst[lfn->bindings[i].place] = opt_children[i];
                    }
                    HirNodeId inlined = substitute_places(dst, dst, lfn->children[0], subst);
                    stats.functions_inlined++;
                    changed = true;
                    memo[id] = inlined;
                    return inlined;
                }
            }
        }
    }

    /* Pass 1: Constant folding & algebraic identities on pure Calls */
    if (n->kind == HirKind::Call) {
        const std::string& op = n->text;
        if (op == "-" && opt_children.size() == 1) {
            const HirNode* a = dst.node(opt_children[0]);
            if (a && a->kind == HirKind::LiteralInt && a->int_val != INT64_MIN) {
                HirNodeId folded = dst.alloc_node(HirKind::LiteralInt, n->source_node);
                HirNode* fn = dst.node(folded);
                fn->int_val = -a->int_val;
                fn->type = dst.types().int64_type();
                fn->erased = n->erased;
                stats.constants_folded++;
                changed = true;
                memo[id] = folded;
                return folded;
            }
        }
        if (opt_children.size() >= 3 && (op == "+" || op == "-" || op == "*")) {
            bool all_int = true;
            for (HirNodeId cid : opt_children) {
                const HirNode* cn = dst.node(cid);
                if (!cn || cn->kind != HirKind::LiteralInt) { all_int = false; break; }
            }
            if (all_int) {
                int64_t acc = dst.node(opt_children[0])->int_val;
                bool overflow = false;
                for (size_t i = 1; i < opt_children.size(); ++i) {
                    const int64_t v = dst.node(opt_children[i])->int_val;
                    if (op == "+") overflow = __builtin_add_overflow(acc, v, &acc);
                    else if (op == "-") overflow = __builtin_sub_overflow(acc, v, &acc);
                    else overflow = __builtin_mul_overflow(acc, v, &acc);
                    if (overflow) break;
                }
                if (!overflow) {
                    HirNodeId folded = dst.alloc_node(HirKind::LiteralInt, n->source_node);
                    HirNode* fn = dst.node(folded);
                    fn->int_val = acc;
                    fn->type = dst.types().int64_type();
                    fn->erased = n->erased;
                    stats.constants_folded++;
                    changed = true;
                    memo[id] = folded;
                    return folded;
                }
            }
        }
        if (op == "not" && opt_children.size() == 1) {
            const HirNode* a = dst.node(opt_children[0]);
            if (a && a->kind == HirKind::LiteralBool) {
                HirNodeId folded = dst.alloc_node(HirKind::LiteralBool, n->source_node);
                HirNode* fn = dst.node(folded);
                fn->bool_val = !a->bool_val;
                fn->type = dst.types().bool_type();
                fn->erased = n->erased;
                stats.constants_folded++;
                changed = true;
                memo[id] = folded;
                return folded;
            }
        }
        if (opt_children.size() == 2) {
            const HirNode* a = dst.node(opt_children[0]);
            const HirNode* b = dst.node(opt_children[1]);
            if (a && b && a->kind == HirKind::LiteralInt && b->kind == HirKind::LiteralInt) {
                const int64_t av = a->int_val;
                const int64_t bv = b->int_val;
                int64_t ir = 0;
                bool br = false;
                bool folded_int = false;
                bool folded_bool = false;
                if (op == "+" && !__builtin_add_overflow(av, bv, &ir)) folded_int = true;
                else if (op == "-" && !__builtin_sub_overflow(av, bv, &ir)) folded_int = true;
                else if (op == "*" && !__builtin_mul_overflow(av, bv, &ir)) folded_int = true;
                else if (op == "/" && bv != 0 && !(av == INT64_MIN && bv == -1) && (av % bv) == 0) {
                    ir = av / bv;
                    folded_int = true;
                } else if (op == "quotient" && bv != 0 && !(av == INT64_MIN && bv == -1)) {
                    ir = av / bv;
                    folded_int = true;
                } else if ((op == "remainder" || op == "modulo") && bv != 0 && !(av == INT64_MIN && bv == -1)) {
                    ir = av % bv;
                    folded_int = true;
                } else if (op == "=")  { br = (av == bv); folded_bool = true; }
                else if (op == "<")    { br = (av < bv);  folded_bool = true; }
                else if (op == ">")    { br = (av > bv);  folded_bool = true; }
                else if (op == "<=")   { br = (av <= bv); folded_bool = true; }
                else if (op == ">=")   { br = (av >= bv); folded_bool = true; }

                if (folded_int) {
                    HirNodeId f = dst.alloc_node(HirKind::LiteralInt, n->source_node);
                    HirNode* fn = dst.node(f);
                    fn->int_val = ir;
                    fn->type = dst.types().int64_type();
                    fn->erased = n->erased;
                    stats.constants_folded++;
                    changed = true;
                    memo[id] = f;
                    return f;
                }
                if (folded_bool) {
                    HirNodeId f = dst.alloc_node(HirKind::LiteralBool, n->source_node);
                    HirNode* fn = dst.node(f);
                    fn->bool_val = br;
                    fn->type = dst.types().bool_type();
                    fn->erased = n->erased;
                    stats.constants_folded++;
                    changed = true;
                    memo[id] = f;
                    return f;
                }
            }
            /* Pure algebraic identities: (+ x 0) -> x, (* x 1) -> x, (- x 0) -> x, (* x 0) -> 0 */
            if (a && b) {
                if ((op == "+" || op == "-") && b->kind == HirKind::LiteralInt && b->int_val == 0) {
                    stats.algebraic_simplifications++;
                    changed = true;
                    memo[id] = opt_children[0];
                    return opt_children[0];
                }
                if (op == "+" && a->kind == HirKind::LiteralInt && a->int_val == 0) {
                    stats.algebraic_simplifications++;
                    changed = true;
                    memo[id] = opt_children[1];
                    return opt_children[1];
                }
                if (op == "*" && b->kind == HirKind::LiteralInt && b->int_val == 1) {
                    stats.algebraic_simplifications++;
                    changed = true;
                    memo[id] = opt_children[0];
                    return opt_children[0];
                }
                if (op == "*" && a->kind == HirKind::LiteralInt && a->int_val == 1) {
                    stats.algebraic_simplifications++;
                    changed = true;
                    memo[id] = opt_children[1];
                    return opt_children[1];
                }
                if (op == "*" && b->kind == HirKind::LiteralInt && b->int_val == 0 &&
                    is_pure_tree(dst, opt_children[0])) {
                    stats.algebraic_simplifications++;
                    changed = true;
                    memo[id] = opt_children[1];
                    return opt_children[1];
                }
            }
        }
    }

    /* Pass 2: Dead-branch elimination on constant If condition */
    if (n->kind == HirKind::If && opt_children.size() == 3) {
        const HirNode* c = dst.node(opt_children[0]);
        if (c && c->kind == HirKind::LiteralBool) {
            HirNodeId chosen = c->bool_val ? opt_children[1] : opt_children[2];
            stats.branches_eliminated++;
            changed = true;
            memo[id] = chosen;
            return chosen;
        }
    }

    /* Pass 3: Scalar Promote & Region elision */
    if (n->kind == HirKind::Promote && opt_children.size() == 1 &&
        is_scalar_literal(dst.node(opt_children[0]))) {
        stats.regions_elided++;
        changed = true;
        memo[id] = opt_children[0];
        return opt_children[0];
    }
    if (n->kind == HirKind::Region && opt_children.size() == 1 &&
        is_scalar_literal(dst.node(opt_children[0]))) {
        stats.regions_elided++;
        changed = true;
        memo[id] = opt_children[0];
        return opt_children[0];
    }

    /* Pass 4: Dead pure statement elimination in Seq */
    if (n->kind == HirKind::Seq && opt_children.size() > 1) {
        std::vector<HirNodeId> kept;
        for (size_t i = 0; i + 1 < opt_children.size(); ++i) {
            if (is_pure_tree(dst, opt_children[i])) {
                stats.dead_stmts_eliminated++;
                changed = true;
                continue;
            }
            kept.push_back(opt_children[i]);
        }
        kept.push_back(opt_children.back());
        if (kept.size() == 1) {
            memo[id] = kept[0];
            return kept[0];
        }
        opt_children = std::move(kept);
    }

    /* Pass 4b: Unused pure Let binding elimination */
    if (n->kind == HirKind::Let && !opt_bindings.empty() && !opt_children.empty()) {
        std::unordered_set<PlaceId> used;
        for (HirNodeId ch : opt_children) collect_used_places(dst, ch, used);
        for (const HirBinding& b : opt_bindings) {
            if (b.init != kInvalidHirNode) collect_used_places(dst, b.init, used);
        }
        std::vector<HirBinding> live_binds;
        for (const HirBinding& b : opt_bindings) {
            if (b.mode == UsageMode::Unrestricted &&
                !used.count(b.place) &&
                is_pure_tree(dst, b.init)) {
                stats.dead_stmts_eliminated++;
                changed = true;
                continue;
            }
            live_binds.push_back(b);
        }
        if (live_binds.empty() && opt_children.size() == 1) {
            memo[id] = opt_children[0];
            return opt_children[0];
        }
        opt_bindings = std::move(live_binds);
    }

    HirNodeId nid = make_like(n->kind);
    HirNode* dn = dst.node(nid);
    dn->bindings = std::move(opt_bindings);
    dn->children = std::move(opt_children);
    memo[id] = nid;
    return nid;
}

}  // namespace

HirModule HirOptimizer::optimize(const HirModule& mod,
                                 HirOptStats* stats_out,
                                 size_t max_iters) const {
    HirOptStats total{};
    total.nodes_before = mod.all_nodes().size();
    HirModule cur = mod;

    for (size_t iter = 0; iter < max_iters; ++iter) {
        HirModule next;
        next.types() = cur.types();
        next.set_strict_types(cur.strict_types());
        std::unordered_set<PlaceId> mutated;
        collect_mutated_places(cur, mutated);
        OptEnv oenv;
        std::unordered_map<HirNodeId, HirNodeId> memo;
        bool changed = false;
        for (HirNodeId r : cur.roots()) {
            HirNodeId nr = clone_and_opt(cur, next, r, total, mutated, oenv, memo, changed);
            if (nr != kInvalidHirNode) next.roots().push_back(nr);
        }
        cur = std::move(next);
        if (!changed) break;
    }

    total.nodes_after = cur.all_nodes().size();
    if (stats_out) *stats_out = total;
    return cur;
}

}  // namespace eshkol::hir
