/*
 * hir_eraser.cpp — ADR-0004 Typed HIR erasure pass.
 *
 * Erases compile-time-only artifacts (ProofTerm, static region/loan names,
 * static effect rows, and already-proved subtyping evidence) while preserving
 * all computational nodes, dynamic casts, refinement guards, and explicit
 * Drop / Close / Promote operations for LLVM and VM lowering.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <unordered_map>

namespace eshkol::hir {

HirModule HirEraser::erase(const HirModule& verified_mod) const {
    HirModule out;
    std::unordered_map<HirNodeId, HirNodeId> remap;

    for (const HirNode& src : verified_mod.all_nodes()) {
        /* Proof terms erase completely to Unit. */
        if (src.kind == HirKind::ProofTerm) {
            HirNodeId uid = out.alloc_node(HirKind::Unit, src.source_node);
            HirNode* dst = out.node(uid);
            dst->type = out.types().unit_type();
            dst->erased = true;
            remap[src.id] = uid;
            continue;
        }

        HirNodeId nid = out.alloc_node(src.kind, src.source_node);
        HirNode* dst = out.node(nid);
        dst->type = out.types().dyn_type(); /* erased runtime rep computed by backend */
        dst->effects = EFFECT_PURE;         /* static effect rows erased */
        dst->region = kGlobalRegion;        /* static region vars erased */
        dst->loan = kNoLoan;                /* static loan vars erased */
        dst->place = src.place;
        dst->mode = src.mode;
        dst->is_mut_borrow = src.is_mut_borrow;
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
            kept.erased_at_codegen = false;
            dst->evidence.push_back(kept);
        }
        remap[src.id] = nid;
    }

    /* Remap children and bindings. */
    for (const HirNode& src : verified_mod.all_nodes()) {
        if (src.kind == HirKind::ProofTerm) continue;
        HirNode* dst = out.node(remap[src.id]);
        for (HirNodeId ch : src.children) {
            auto it = remap.find(ch);
            if (it != remap.end()) dst->children.push_back(it->second);
        }
        for (const HirBinding& b : src.bindings) {
            HirBinding nb = b;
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
