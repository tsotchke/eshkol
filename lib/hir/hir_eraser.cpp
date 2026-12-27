/*
 * hir_eraser.cpp — ADR-0004 & ADR-0066 Representation-Preserving HIR Erasure.
 *
 * Erases compile-time-only artifacts (ProofTerm, StrictJ, QTT 0-multiplicity
 * bindings/arguments, static region/loan names, static effect rows, and
 * already-proved subtyping evidence) while PRESERVING runtime-relevant Exo
 * representations (Int64, Float64, Rational, Dual64, Jet<T,k>, Tensor,
 * TensorView, Function with erased params stripped) and stamping LLVM
 * `noalias`/`readonly` qualifiers from verified QTT 1 / Borrow proofs.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <unordered_map>

namespace eshkol::hir {

namespace {

bool is_erased_type_term(const HirTypeTerm* t) {
    if (!t) return false;
    return t->mode == UsageMode::Erased ||
           t->kind == HirTypeKind::Proof ||
           t->kind == HirTypeKind::StrictEq ||
           t->kind == HirTypeKind::Path ||
           t->kind == HirTypeKind::Equiv;
}

HirTypeId copy_runtime_type(const TypeInterner& src_types,
                            TypeInterner& dst_types,
                            HirTypeId src_id,
                            std::unordered_map<HirTypeId, HirTypeId>& memo) {
    if (src_id == kInvalidType) return dst_types.dyn_type();
    auto mit = memo.find(src_id);
    if (mit != memo.end()) return mit->second;

    const HirTypeTerm* t = src_types.get(src_id);
    if (!t) return dst_types.dyn_type();

    if (is_erased_type_term(t)) {
        HirTypeId uid = dst_types.unit_type();
        memo[src_id] = uid;
        return uid;
    }

    HirTypeTerm nt = *t;
    /* Strip static region/loan/effect/predicate annotations; preserve runtime rep & aliasing mode. */
    nt.region = kGlobalRegion;
    nt.loan = kNoLoan;
    nt.effect_mask = EFFECT_PURE;
    nt.predicate = kTrivialPredicate;
    nt.children.clear();

    if (t->kind == HirTypeKind::Function && !t->children.empty()) {
        /* Drop QTT 0 (Erased) parameter types; keep all runtime parameter types + return type. */
        const size_t n_params = t->children.size() - 1;
        for (size_t i = 0; i < n_params; ++i) {
            const HirTypeTerm* pt = src_types.get(t->children[i]);
            if (is_erased_type_term(pt)) continue;
            nt.children.push_back(copy_runtime_type(src_types, dst_types, t->children[i], memo));
        }
        nt.children.push_back(copy_runtime_type(src_types, dst_types, t->children.back(), memo));
    } else if (t->kind == HirTypeKind::Refinement && !t->children.empty()) {
        /* Erase refinement predicate to its underlying carrier representation. */
        HirTypeId base_id = copy_runtime_type(src_types, dst_types, t->children[0], memo);
        memo[src_id] = base_id;
        return base_id;
    } else {
        for (HirTypeId ch : t->children) {
            nt.children.push_back(copy_runtime_type(src_types, dst_types, ch, memo));
        }
    }

    HirTypeId out_id = dst_types.intern(nt);
    memo[src_id] = out_id;
    return out_id;
}

bool node_is_erased(const HirModule& mod, const HirNode& n) {
    if (n.kind == HirKind::ProofTerm || n.kind == HirKind::StrictJ) return true;
    if (n.mode == UsageMode::Erased) return true;
    return is_erased_type_term(mod.types().get(n.type));
}

}  // namespace

HirModule HirEraser::erase(const HirModule& verified_mod) const {
    HirModule out;
    out.set_strict_types(verified_mod.strict_types());
    std::unordered_map<HirNodeId, HirNodeId> remap;
    std::unordered_map<HirTypeId, HirTypeId> type_memo;

    for (const HirNode& src : verified_mod.all_nodes()) {
        /* Compile-time proofs, StrictJ, and QTT 0 nodes erase completely to Unit. */
        if (node_is_erased(verified_mod, src)) {
            HirNodeId uid = out.alloc_node(HirKind::Unit, src.source_node);
            HirNode* dst = out.node(uid);
            dst->type = out.types().unit_type();
            dst->mode = UsageMode::Unrestricted;
            dst->erased = true;
            remap[src.id] = uid;
            continue;
        }

        /* Zero-copy 2LTT layout transport lowers directly to its inner value (no allocation). */
        if (src.kind == HirKind::Transport && src.has_layout_bijection && !src.children.empty()) {
            auto it = remap.find(src.children.back());
            if (it != remap.end()) {
                remap[src.id] = it->second;
                continue;
            }
        }

        HirNodeId nid = out.alloc_node(src.kind, src.source_node);
        HirNode* dst = out.node(nid);
        /* Representation-preserving erasure: keep static Exo types, drop proofs/regions/loans. */
        dst->type = copy_runtime_type(verified_mod.types(), out.types(), src.type, type_memo);
        dst->effects = EFFECT_PURE;         /* static effect rows erased */
        dst->region = kGlobalRegion;        /* static region vars erased */
        dst->loan = kNoLoan;                /* static loan vars erased */
        dst->place = src.place;
        dst->mode = src.mode;
        dst->polarity = src.polarity;
        dst->is_mut_borrow = src.is_mut_borrow;
        dst->has_layout_bijection = src.has_layout_bijection;
        /* Stamp LLVM aliasing qualifiers from verified QTT 1 / Borrow proofs. */
        const HirTypeTerm* dst_ty = out.types().get(dst->type);
        const UsageMode eff_mode = (src.mode != UsageMode::Unrestricted)
                                       ? src.mode
                                       : (dst_ty ? dst_ty->mode : UsageMode::Unrestricted);
        dst->is_noalias = (eff_mode == UsageMode::Linear ||
                           eff_mode == UsageMode::BorrowedMut ||
                           eff_mode == UsageMode::BorrowedShared);
        dst->is_readonly = (eff_mode == UsageMode::BorrowedShared);
        dst->erased = true;
        dst->int_val = src.int_val;
        dst->float_val = src.float_val;
        dst->bool_val = src.bool_val;
        dst->text = src.text;

        /* Keep only runtime-relevant evidence (casts, refinement checks, drop/close/promote). */
        for (const EvidenceItem& ev : src.evidence) {
            if (ev.kind == EvidenceKind::Subtyping || ev.kind == EvidenceKind::EffectLift) {
                continue;
            }
            EvidenceItem kept = ev;
            kept.from_type = copy_runtime_type(verified_mod.types(), out.types(), ev.from_type, type_memo);
            kept.to_type = copy_runtime_type(verified_mod.types(), out.types(), ev.to_type, type_memo);
            kept.erased_at_codegen = false;
            dst->evidence.push_back(kept);
        }
        remap[src.id] = nid;
    }

    /* Remap children and bindings, dropping QTT 0 (Erased) parameters and arguments. */
    for (const HirNode& src : verified_mod.all_nodes()) {
        if (node_is_erased(verified_mod, src)) continue;
        if (src.kind == HirKind::Transport && src.has_layout_bijection && !src.children.empty()) {
            continue;
        }
        HirNode* dst = out.node(remap[src.id]);
        for (size_t i = 0; i < src.children.size(); ++i) {
            const HirNodeId ch = src.children[i];
            const HirNode* ch_src = verified_mod.node(ch);
            /* Drop QTT 0 erased arguments from Call sites (callee is children[0] when present). */
            if (src.kind == HirKind::Call && ch_src && node_is_erased(verified_mod, *ch_src)) {
                continue;
            }
            auto it = remap.find(ch);
            if (it != remap.end()) dst->children.push_back(it->second);
        }
        for (const HirBinding& b : src.bindings) {
            /* Drop QTT 0 (Erased) bindings from Lambda parameter lists and Let scopes. */
            if (b.mode == UsageMode::Erased || is_erased_type_term(verified_mod.types().get(b.type))) {
                continue;
            }
            HirBinding nb = b;
            nb.type = copy_runtime_type(verified_mod.types(), out.types(), b.type, type_memo);
            auto it = remap.find(b.init);
            nb.init = (it != remap.end()) ? it->second : kInvalidHirNode;
            dst->bindings.push_back(std::move(nb));
        }
    }

    for (HirNodeId r : verified_mod.roots()) {
        auto it = remap.find(r);
        if (it != remap.end()) out.roots().push_back(it->second);
    }

    return out;
}

}  // namespace eshkol::hir
