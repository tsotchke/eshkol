/*
 * flow_env.cpp — Persistent unified FlowEnv implementation (ADR-0004).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/flow_env.h>

#include <algorithm>

namespace eshkol::hir {

namespace {

bool is_consumed(PlaceState s) noexcept {
    return s == PlaceState::Moved || s == PlaceState::Closed || s == PlaceState::Dropped;
}

bool is_linear_or_affine(UsageMode m) noexcept {
    return m == UsageMode::Linear || m == UsageMode::Affine;
}

}  // namespace

PlaceEntry* FlowEnv::bind(PlaceId id,
                          std::string name,
                          HirTypeId type,
                          UsageMode mode,
                          RegionVar region,
                          uint32_t scope_depth,
                          NodeId origin) {
    PlaceEntry entry{};
    entry.id = id;
    entry.name = std::move(name);
    entry.type = type;
    entry.mode = mode;
    entry.state = PlaceState::Live;
    entry.region = region;
    entry.scope_depth = scope_depth;
    entry.origin = origin;
    auto [it, _] = entries_.insert_or_assign(id, std::move(entry));
    return &it->second;
}

const PlaceEntry* FlowEnv::lookup(PlaceId id) const noexcept {
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : &it->second;
}

PlaceEntry* FlowEnv::lookup_mut(PlaceId id) noexcept {
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : &it->second;
}

bool FlowEnv::move_place(PlaceId id, NodeId use_site, std::vector<FlowDiagnostic>& diags) {
    PlaceEntry* e = lookup_mut(id);
    if (!e) return false;
    if (!e->active_loans.empty()) {
        diags.push_back({use_site, id,
                         "cannot move '" + e->name + "' while active borrow loan exists"});
        return false;
    }
    if (e->mode == UsageMode::Unrestricted) {
        return true;
    }
    if (e->state != PlaceState::Live) {
        diags.push_back({use_site, id,
                         "use-after-move or invalid move of '" + e->name + "'"});
        return false;
    }
    e->state = PlaceState::Moved;
    return true;
}

bool FlowEnv::close_place(PlaceId id, NodeId use_site, std::vector<FlowDiagnostic>& diags) {
    PlaceEntry* e = lookup_mut(id);
    if (!e) return false;
    if (!e->active_loans.empty()) {
        diags.push_back({use_site, id,
                         "cannot close '" + e->name + "' while borrowed"});
        return false;
    }
    if (e->state != PlaceState::Live) {
        diags.push_back({use_site, id,
                         "double-close or close of non-live resource '" + e->name + "'"});
        return false;
    }
    e->state = PlaceState::Closed;
    return true;
}

bool FlowEnv::drop_place(PlaceId id, NodeId site, std::vector<FlowDiagnostic>& diags) {
    PlaceEntry* e = lookup_mut(id);
    if (!e) return false;
    if (!e->active_loans.empty()) {
        diags.push_back({site, id,
                         "cannot drop '" + e->name + "' while active loan remains"});
        return false;
    }
    if (e->mode == UsageMode::Linear && e->state == PlaceState::Live) {
        diags.push_back({site, id,
                         "strict-linear resource '" + e->name + "' cannot be implicitly dropped"});
        return false;
    }
    if (e->state == PlaceState::Live) {
        e->state = PlaceState::Dropped;
    }
    return true;
}

bool FlowEnv::borrow_place(PlaceId id, LoanVar loan, bool is_mut, NodeId site,
                           std::vector<FlowDiagnostic>& diags) {
    PlaceEntry* e = lookup_mut(id);
    if (!e) return false;
    if (e->state != PlaceState::Live && e->state != PlaceState::Borrowed) {
        diags.push_back({site, id,
                         "cannot borrow non-live binding '" + e->name + "'"});
        return false;
    }
    if (is_mut && !e->active_loans.empty()) {
        diags.push_back({site, id,
                         "cannot mutably borrow '" + e->name + "' while already borrowed"});
        return false;
    }
    e->active_loans.push_back(loan);
    e->state = PlaceState::Borrowed;
    return true;
}

void FlowEnv::end_loan(PlaceId id, LoanVar loan) {
    PlaceEntry* e = lookup_mut(id);
    if (!e) return;
    auto it = std::find(e->active_loans.begin(), e->active_loans.end(), loan);
    if (it != e->active_loans.end()) {
        e->active_loans.erase(it);
    }
    if (e->active_loans.empty() && e->state == PlaceState::Borrowed) {
        e->state = PlaceState::Live;
    }
}

std::vector<PlaceId> FlowEnv::live_places_at_depth(uint32_t scope_depth) const {
    std::vector<PlaceId> out;
    for (const auto& [id, e] : entries_) {
        if (e.scope_depth == scope_depth &&
            (e.state == PlaceState::Live || e.state == PlaceState::Borrowed)) {
            out.push_back(id);
        }
    }
    return out;
}

void FlowEnv::pop_scope(uint32_t scope_depth) {
    for (auto it = entries_.begin(); it != entries_.end(); ) {
        if (it->second.scope_depth == scope_depth) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

FlowEnv FlowEnv::join(const FlowEnv& a,
                      const FlowEnv& b,
                      NodeId join_site,
                      std::vector<FlowDiagnostic>& diags) {
    FlowEnv out;
    out.effects_ = a.effects_ | b.effects_;

    for (const auto& [id, ea] : a.entries_) {
        auto it_b = b.entries_.find(id);
        if (it_b == b.entries_.end()) {
            continue;
        }
        const PlaceEntry& eb = it_b->second;
        PlaceEntry merged = ea;

        if (ea.active_loans != eb.active_loans) {
            diags.push_back({join_site, id,
                             "active borrow loans for '" + ea.name + "' disagree across branch join"});
        }

        if (!is_linear_or_affine(ea.mode)) {
            merged.state = PlaceState::Live;
        } else if (ea.state == eb.state) {
            merged.state = ea.state;
        } else if (is_consumed(ea.state) && is_consumed(eb.state)) {
            merged.state = PlaceState::Moved;
        } else {
            merged.state = PlaceState::MaybeLive;
            diags.push_back({join_site, id,
                             "affine/linear place '" + ea.name +
                                 "' is live on one branch and consumed on another"});
        }
        out.entries_.emplace(id, std::move(merged));
    }
    return out;
}

}  // namespace eshkol::hir
