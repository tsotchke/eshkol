/*
 * hir_diff_net.h — ADR-0066 Phase 4: Unified Differential Linear Logic (DiLL)
 * & Cartesian Reverse Differential Category (CRDC) differentiation pass over
 * Eshkol-Core HIR, plus Danos-Regnier proof-net correctness verification.
 *
 * Unifies:
 *   - Forward-mode numeric AD (JVP / co-dereliction D_1 over R/C/Q)
 *   - Higher-order Taylor jets (D_k iterated co-dereliction)
 *   - Static zero-tape reverse-mode AD (VJP / linear coterm transposition)
 *   - DBSP incrementalization (discrete change-action over Z-sets with dA*dB)
 *   - SBLC resource Taylor expansion & ZX-calculus formal linear sums
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_HIR_HIR_DIFF_NET_H
#define ESHKOL_HIR_HIR_DIFF_NET_H

#include <eshkol/hir/hir.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::hir {

enum class DiffCarrier : uint8_t {
    RealF64 = 0,       /**< Infinitesimal smooth real numbers R */
    ExactRational = 1, /**< Exact discrete rational polynomials Q */
    ZSetDBSP = 2,      /**< Discrete abelian Z-sets (retains bilinear dA ⋈ dB) */
    SBLCResource = 3,  /**< Formal Q-linear combinations of resource λ-terms */
    ZXSpider = 4       /**< Formal Q(ζ_n)-linear combinations of ZX diagrams */
};

struct DiffNetResult {
    bool ok{false};
    std::string error;
    HirModule module;
    HirNodeId derivative_root{kInvalidHirNode};
    /** For VJP: maps each input PlaceId to its zero-tape adjoint HIR node. */
    std::unordered_map<PlaceId, HirNodeId> adjoints;
};

/**
 * Forward-mode DiLL co-dereliction (JVP / D_1): differentiates `root` with
 * respect to `wrt_place` using perturbation `tangent_place` (or constant 1
 * when `tangent_place == kInvalidPlace`).
 */
DiffNetResult hir_diff_jvp(const HirModule& src,
                           HirNodeId root,
                           PlaceId wrt_place,
                           PlaceId tangent_place = kInvalidPlace,
                           DiffCarrier carrier = DiffCarrier::RealF64);

/**
 * Higher-order Taylor co-dereliction (D^k): applies `order_k` nested
 * co-derelictions with respect to `wrt_place` (order_k == 0 returns primal).
 */
DiffNetResult hir_diff_taylor(const HirModule& src,
                              HirNodeId root,
                              PlaceId wrt_place,
                              uint32_t order_k,
                              DiffCarrier carrier = DiffCarrier::RealF64);

/**
 * Static zero-tape reverse-mode VJP (linear coterm transposition f† : B⊥ ⊸ A⊥):
 * computes symbolic adjoint HIR expressions for every PlaceId in `wrt_places`
 * seeded with `cotangent_seed` (or constant 1.0 when kInvalidHirNode).
 */
DiffNetResult hir_diff_vjp(const HirModule& src,
                           HirNodeId root,
                           const std::vector<PlaceId>& wrt_places,
                           DiffCarrier carrier = DiffCarrier::RealF64);

/**
 * DBSP discrete differentiation over Z-sets: emits exact change-action
 * delta expressions including the bilinear cross-term (dA ⋈ dB).
 */
DiffNetResult hir_diff_dbsp(const HirModule& src,
                            HirNodeId root,
                            const std::unordered_map<PlaceId, PlaceId>& delta_places);

/* ── Danos-Regnier Proof-Net Correctness Criterion (DiLL) ── */

enum class ProofNetLinkKind : uint8_t {
    Axiom = 0,       /**< 2-port identity link */
    Cut = 1,         /**< 2-port cut link */
    Tensor = 2,      /**< Multiplicative ⊗ (both premises connected) */
    Par = 3,         /**< Multiplicative ⅋ (switching link: choose left OR right) */
    OfCourse = 4,    /**< Exponential !A */
    WhyNot = 5,      /**< Exponential ?A */
    CoDerelict = 6,  /**< DiLL co-dereliction A ⊸ !A */
    CoContract = 7,  /**< DiLL co-contraction !A ⊗ !A ⊸ !A (switching link) */
    CoWeaken = 8     /**< DiLL co-weakening 1 ⊸ !A (0 premises) */
};

struct ProofNetNode {
    uint32_t id{0};
    ProofNetLinkKind kind{ProofNetLinkKind::Axiom};
    std::vector<uint32_t> premises; /**< Upstream node IDs (0, 1, or 2) */
};

struct DillProofNet {
    std::vector<ProofNetNode> nodes;
};

struct DanosRegnierResult {
    bool valid{false};
    uint32_t switchings_checked{0};
    std::string reason;
};

/**
 * Verify the Danos-Regnier correctness criterion: every switching of `Par`
 * and `CoContract` links yields an acyclic, connected undirected graph.
 * Fails closed on cycles, disconnected components, or invalid node IDs.
 */
DanosRegnierResult verify_danos_regnier(const DillProofNet& net);

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_DIFF_NET_H
