/*
 * hir_verifier.cpp — ADR-0004 & ADR-0066 Typed HIR verifier (sole authorization gate).
 *
 * Enforces:
 *   1. No unsolved codegen type metavariables remain.
 *   2. No local region or loan escapes in a returned type or closure.
 *   3. No affine/linear capability is boxed into Dyn[unrestricted].
 *   4. No proof term contains runtime-owned payload or side effects.
 *   5. All FlowEnv diagnostics emitted during elaboration fail verification.
 *   6. QTT 0 (Erased) non-leakage: erased proofs/indices never govern runtime
 *      control flow or escape into non-erased runtime values.
 *   7. QTT 1 (Linear / BorrowedMut) non-aliasing: no linear or mutable place
 *      may appear more than once in the same Call / TensorOp / Cut.
 *   8. 2LTT UIP-collapse prevention: StrictJ cannot eliminate a fibrant Path;
 *      Transport into Exo layout requires a registered layout bijection.
 *   9. Cohesive flat (♭) exactness preservation under strict-types: no implicit
 *      exact-to-inexact demotion unless explicitly marked `exact->inexact`.
 *  10. Polarized Sequent (λ̄μ̃μ_Q) & DiLL co-structural well-formedness.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <unordered_set>

namespace eshkol::hir {

namespace {

bool is_erased_node(const HirModule& mod, const HirNode* n) {
    if (!n) return false;
    if (n->kind == HirKind::ProofTerm || n->kind == HirKind::StrictJ) return true;
    if (n->mode == UsageMode::Erased) return true;
    const HirTypeTerm* ty = mod.types().get(n->type);
    return ty && (ty->mode == UsageMode::Erased ||
                  ty->kind == HirTypeKind::Proof ||
                  ty->kind == HirTypeKind::StrictEq ||
                  ty->kind == HirTypeKind::Path);
}

bool is_linear_or_mut(UsageMode m) {
    return m == UsageMode::Linear || m == UsageMode::BorrowedMut;
}

}  // namespace

static bool contains_unsolved_metavar(const HirModule& mod,
                                      HirTypeId tid,
                                      std::unordered_set<HirTypeId>& seen) {
    if (tid == 0 || !seen.insert(tid).second) return false;
    const HirTypeTerm* t = mod.types().get(tid);
    if (!t) return false;
    if (t->kind == HirTypeKind::MetaVar) return true;
    for (HirTypeId child : t->children) {
        if (contains_unsolved_metavar(mod, child, seen)) return true;
    }
    return false;
}

VerificationResult HirVerifier::verify(const HirModule& mod) const {
    VerificationResult res;
    res.errors = mod.diagnostics();

    for (const HirNode& n : mod.all_nodes()) {
        if (n.kind == HirKind::Error) {
            res.errors.push_back({n.source_node, n.place, "HIR error node: " + n.text});
            continue;
        }

        const HirTypeTerm* ty = mod.types().get(n.type);
        if (ty) {
            /* Rule 1: No unsolved metavariables (top-level or nested) required by codegen. */
            std::unordered_set<HirTypeId> seen_tys;
            if (contains_unsolved_metavar(mod, n.type, seen_tys)) {
                res.errors.push_back({n.source_node, n.place,
                                      "unsolved type metavariable remaining in HIR"});
            }

            /* Rule 2: No local region escapes a Region node without Promote. */
            if (n.kind == HirKind::Region && ty->region == n.region && n.region != kGlobalRegion) {
                bool has_promote = !n.children.empty() &&
                                   mod.node(n.children.back()) &&
                                   mod.node(n.children.back())->kind == HirKind::Promote;
                if (!has_promote) {
                    res.errors.push_back({n.source_node, n.place,
                                          "local region escapes without explicit Promote evidence"});
                }
            }

            /* Rule 3: No Dyn[unrestricted] box may hold an affine/linear capability. */
            if (n.kind == HirKind::Cast && ty->kind == HirTypeKind::Dyn &&
                ty->mode == UsageMode::Unrestricted && !n.children.empty()) {
                const HirNode* src_node = mod.node(n.children[0]);
                if (src_node && (src_node->mode == UsageMode::Affine ||
                                 src_node->mode == UsageMode::Linear)) {
                    res.errors.push_back({n.source_node, src_node->place,
                                          "cannot box affine/linear capability into Dyn[unrestricted]"});
                }
            }
        }

        /* Rule 4: Proof terms must be pure and carry no runtime-owned payload. */
        if (n.kind == HirKind::ProofTerm) {
            if (n.effects != EFFECT_PURE) {
                res.errors.push_back({n.source_node, n.place,
                                      "proof term cannot have computational effects"});
            }
            if (n.mode == UsageMode::Affine || n.mode == UsageMode::Linear) {
                res.errors.push_back({n.source_node, n.place,
                                      "proof term cannot contain runtime-owned linear/affine payload"});
            }
        }

        /* Rule 6: QTT 0 (Erased) leakage controls. */
        if (n.kind == HirKind::If && !n.children.empty()) {
            const HirNode* cond = mod.node(n.children[0]);
            if (is_erased_node(mod, cond)) {
                res.errors.push_back({n.source_node, cond ? cond->place : kInvalidPlace,
                                      "QTT 0 violation: erased proof/index cannot control runtime branch"});
            }
        }
        if (n.kind == HirKind::Let) {
            for (const HirBinding& b : n.bindings) {
                if (b.mode != UsageMode::Erased && b.init != kInvalidHirNode) {
                    const HirNode* init_n = mod.node(b.init);
                    if (is_erased_node(mod, init_n)) {
                        res.errors.push_back({n.source_node, b.place,
                                              "QTT 0 violation: non-erased binding '" + b.name +
                                              "' initialized from erased value"});
                    }
                }
            }
        }
        if (n.kind == HirKind::Set && !n.children.empty()) {
            const HirNode* rhs = mod.node(n.children[0]);
            if (n.mode != UsageMode::Erased && is_erased_node(mod, rhs)) {
                res.errors.push_back({n.source_node, n.place,
                                      "QTT 0 violation: cannot assign erased value into runtime place"});
            }
        }

        /* Rule 7: QTT 1 (Linear / BorrowedMut) non-aliasing across operands. */
        if (n.kind == HirKind::Call || n.kind == HirKind::TensorOp || n.kind == HirKind::Cut) {
            std::unordered_set<PlaceId> seen_places;
            std::unordered_set<PlaceId> exclusive_places;
            for (HirNodeId ch_id : n.children) {
                const HirNode* arg = mod.node(ch_id);
                if (!arg || arg->place == kInvalidPlace) continue;
                const HirTypeTerm* arg_ty = mod.types().get(arg->type);
                const bool excl = is_linear_or_mut(arg->mode) ||
                                  (arg_ty && is_linear_or_mut(arg_ty->mode));
                if (excl && seen_places.count(arg->place)) {
                    res.errors.push_back({n.source_node, arg->place,
                                          "QTT 1 violation: linear/mutable place aliased in single operation"});
                } else if (!excl && exclusive_places.count(arg->place)) {
                    res.errors.push_back({n.source_node, arg->place,
                                          "QTT 1 violation: linear/mutable place aliased with shared use"});
                }
                seen_places.insert(arg->place);
                if (excl) exclusive_places.insert(arg->place);
            }
        }

        /* Rule 8: 2LTT UIP-collapse prevention. */
        if (n.kind == HirKind::StrictJ && !n.children.empty()) {
            const HirNode* eq_witness = mod.node(n.children[0]);
            const HirTypeTerm* wty = eq_witness ? mod.types().get(eq_witness->type) : nullptr;
            if (wty && (wty->kind == HirTypeKind::Path || wty->layer == UniverseLayer::Fibrant)) {
                res.errors.push_back({n.source_node, n.place,
                                      "2LTT violation: StrictJ cannot eliminate a fibrant Path"});
            }
        }
        if (n.kind == HirKind::Transport && ty && ty->layer == UniverseLayer::Exo &&
            !n.has_layout_bijection) {
            res.errors.push_back({n.source_node, n.place,
                                  "2LTT violation: fibrant transport into Exo layout requires registered layout bijection"});
        }

        /* Rule 9: Cohesive flat (♭) exactness preservation under strict-types. */
        if (mod.strict_types() && n.kind == HirKind::Cast && ty &&
            ty->modality == CohesiveModality::Smooth &&
            (ty->kind == HirTypeKind::Float64 || ty->kind == HirTypeKind::Dual64) &&
            n.text != "exact->inexact" && !n.children.empty()) {
            const HirNode* src_node = mod.node(n.children[0]);
            const HirTypeTerm* src_ty = src_node ? mod.types().get(src_node->type) : nullptr;
            if (src_ty && src_ty->modality == CohesiveModality::DiscreteFlat &&
                (src_ty->kind == HirTypeKind::Int64 || src_ty->kind == HirTypeKind::Rational)) {
                res.errors.push_back({n.source_node, n.place,
                                      "cohesive flat violation: implicit exact-to-inexact demotion under strict-types (use exact->inexact)"});
            }
        }

        /* Rule 10: Polarized Sequent Calculus (λ̄μ̃μ_Q) & DiLL well-formedness. */
        if (n.kind == HirKind::Cut) {
            if (n.children.size() != 2) {
                res.errors.push_back({n.source_node, n.place,
                                      "sequent Cut must have exactly 2 children (producer, coterm)"});
            } else {
                const HirNode* prod = mod.node(n.children[0]);
                const HirNode* coterm = mod.node(n.children[1]);
                if (is_erased_node(mod, prod) && n.mode != UsageMode::Erased) {
                    res.errors.push_back({n.source_node, prod ? prod->place : kInvalidPlace,
                                          "QTT 0 violation: erased producer cannot feed runtime Cut"});
                }
                const HirTypeTerm* pty = prod ? mod.types().get(prod->type) : nullptr;
                const HirTypeTerm* cty = coterm ? mod.types().get(coterm->type) : nullptr;
                if (pty && cty && cty->kind == HirTypeKind::Coterm && !cty->children.empty() &&
                    pty->kind != HirTypeKind::Dyn && cty->children[0] != mod.types().dyn_type() &&
                    prod->type != cty->children[0]) {
                    res.errors.push_back({n.source_node, n.place,
                                          "sequent Cut type mismatch between producer and coterm"});
                }
            }
        }
        if (n.kind == HirKind::ShiftUp && !n.children.empty()) {
            const HirNode* inner = mod.node(n.children[0]);
            if (inner && inner->polarity != Polarity::Positive) {
                res.errors.push_back({n.source_node, n.place,
                                      "ShiftUp (↑) requires a Positive producer"});
            }
        }
        if (n.kind == HirKind::ShiftDown && !n.children.empty()) {
            const HirNode* inner = mod.node(n.children[0]);
            if (inner && inner->polarity != Polarity::Negative) {
                res.errors.push_back({n.source_node, n.place,
                                      "ShiftDown (↓) requires a Negative computation"});
            }
        }
        if (n.kind == HirKind::CoDerelict || n.kind == HirKind::CoContract ||
            n.kind == HirKind::CoWeaken) {
            const uint32_t allowed = EFFECT_PURE | EFFECT_AD;
            if ((n.effects & ~allowed) != 0) {
                res.errors.push_back({n.source_node, n.place,
                                      "DiLL co-structural node must be pure or AD-only"});
            }
        }
    }

    res.ok = res.errors.empty();
    return res;
}

}  // namespace eshkol::hir
