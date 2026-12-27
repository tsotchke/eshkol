/*
 * flow_env.h — Persistent unified FlowEnv for ADR-0004 Typed HIR.
 *
 * Unifies lexical type environment, affine/linear ownership tracking,
 * borrow/loan intervals, and computational effect rows into one
 * snapshot-friendly flow environment with explicit branch join semantics.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_FLOW_ENV_H
#define ESHKOL_HIR_FLOW_ENV_H

#include <eshkol/hir/hir_types.h>

#include <map>
#include <string>
#include <vector>

namespace eshkol::hir {

struct PlaceEntry {
    PlaceId id{kInvalidPlace};
    std::string name;
    HirTypeId type{kInvalidType};
    UsageMode mode{UsageMode::Unrestricted};
    PlaceState state{PlaceState::Live};
    RegionVar region{kGlobalRegion};
    uint32_t scope_depth{0};
    std::vector<LoanVar> active_loans;
    NodeId origin{ESHKOL_NODE_ID_NONE};
};

struct FlowDiagnostic {
    NodeId node{ESHKOL_NODE_ID_NONE};
    PlaceId place{kInvalidPlace};
    std::string message;
};

class FlowEnv {
public:
    PlaceEntry* bind(PlaceId id,
                     std::string name,
                     HirTypeId type,
                     UsageMode mode,
                     RegionVar region,
                     uint32_t scope_depth,
                     NodeId origin);

    const PlaceEntry* lookup(PlaceId id) const noexcept;
    PlaceEntry* lookup_mut(PlaceId id) noexcept;

    /** Consume (move) a place. Reports diagnostic on double-move or active loan. */
    bool move_place(PlaceId id, NodeId use_site, std::vector<FlowDiagnostic>& diags);

    /** Close a linear/affine handle place. */
    bool close_place(PlaceId id, NodeId use_site, std::vector<FlowDiagnostic>& diags);

    /** Emit deterministic drop of an affine place at scope exit. */
    bool drop_place(PlaceId id, NodeId site, std::vector<FlowDiagnostic>& diags);

    /** Record an active loan against `id`. Refuses mut borrow while any loan active. */
    bool borrow_place(PlaceId id, LoanVar loan, bool is_mut, NodeId site,
                      std::vector<FlowDiagnostic>& diags);

    /** End a specific loan on `id`. */
    void end_loan(PlaceId id, LoanVar loan);

    /** Record an observed computational effect in this flow state. */
    void add_effect(uint32_t mask) noexcept { effects_ |= mask; }
    uint32_t effects() const noexcept { return effects_; }

    /** Return all places at `scope_depth` that are still Live (for drop/error checks). */
    std::vector<PlaceId> live_places_at_depth(uint32_t scope_depth) const;

    /** Remove all places at `scope_depth` after scope exit cleanup. */
    void pop_scope(uint32_t scope_depth);

    /**
     * Explicit ADR-0004 branch join:
     * - Unrestricted places remain Live.
     * - Affine/Linear places agree if both Live or both consumed; Live vs
     *   consumed yields MaybeLive + diagnostic.
     * - Effect masks take bitwise union.
     * - Active loans must agree or be ended before join.
     */
    static FlowEnv join(const FlowEnv& a,
                        const FlowEnv& b,
                        NodeId join_site,
                        std::vector<FlowDiagnostic>& diags);

    const std::map<PlaceId, PlaceEntry>& entries() const noexcept { return entries_; }

private:
    std::map<PlaceId, PlaceEntry> entries_;
    uint32_t effects_{EFFECT_PURE};
};

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_FLOW_ENV_H
