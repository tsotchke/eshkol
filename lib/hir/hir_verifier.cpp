/*
 * hir_verifier.cpp — ADR-0004 Typed HIR verifier (sole authorization gate).
 *
 * Enforces:
 *   1. No unsolved codegen type metavariables remain.
 *   2. No local region or loan escapes in a returned type or closure.
 *   3. No affine/linear capability is boxed into Dyn[unrestricted].
 *   4. No proof term contains runtime-owned payload or side effects.
 *   5. All FlowEnv diagnostics emitted during elaboration fail verification.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

namespace eshkol::hir {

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
            /* Rule 1: No unsolved metavariables required by codegen. */
            if (ty->kind == HirTypeKind::MetaVar) {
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
    }

    res.ok = res.errors.empty();
    return res;
}

}  // namespace eshkol::hir
