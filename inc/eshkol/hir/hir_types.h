/*
 * hir_types.h — ADR-0004 Typed HIR core identities and structural type interner.
 *
 * Shares the exact same `eshkol_node_id_t` and `eshkol_binding_id_t` substrate
 * as `node_identity.h` and `semantic_identity.h` so parser, type checker,
 * ownership/FlowEnv, LLVM lowering, VM lowering, and LSP share one answer.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_HIR_TYPES_H
#define ESHKOL_HIR_HIR_TYPES_H

#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/semantic_identity.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::hir {

using NodeId = eshkol_node_id_t;
using BindingId = eshkol_binding_id_t;
using NominalTypeId = eshkol_nominal_type_id_t;

using HirNodeId = uint32_t;
using PlaceId = uint32_t;
using RegionVar = uint32_t;
using LoanVar = uint32_t;
using PredicateRef = uint32_t;
using FlowStateId = uint32_t;
using HirTypeId = uint32_t;

constexpr HirNodeId kInvalidHirNode = 0;
constexpr PlaceId kInvalidPlace = 0;
constexpr RegionVar kGlobalRegion = 0;
constexpr LoanVar kNoLoan = 0;
constexpr PredicateRef kTrivialPredicate = 0;
constexpr HirTypeId kInvalidType = 0;

/** Usage / linearity mode of a place or type (ADR-0004). */
enum class UsageMode : uint8_t {
    Unrestricted = 0,
    Affine = 1,
    Linear = 2,
    BorrowedShared = 3,
    BorrowedMut = 4
};

/** Flow-sensitive state of a tracked place in FlowEnv. */
enum class PlaceState : uint8_t {
    Live = 0,
    Moved = 1,
    Closed = 2,
    Dropped = 3,
    Borrowed = 4,
    MaybeLive = 5 /**< Divergent branch state (live on one path, consumed on another). */
};

/** Bitmask of canonical computational effects (ADR-0004 / ADR-0045). */
enum EffectMask : uint32_t {
    EFFECT_PURE    = 0u,
    EFFECT_IO      = 1u << 0,
    EFFECT_STATE   = 1u << 1,
    EFFECT_ALLOC   = 1u << 2,
    EFFECT_RAISE   = 1u << 3,
    EFFECT_DIVERGE = 1u << 4,
    EFFECT_FFI     = 1u << 5,
    EFFECT_AD      = 1u << 6,
    EFFECT_QUANTUM = 1u << 7
};

/** Explicit HIR evidence attached to an expression (no hidden runtime work). */
enum class EvidenceKind : uint8_t {
    Subtyping = 0,
    DynamicCast = 1,
    RefinementCheck = 2,
    RegionPromote = 3,
    DropGlue = 4,
    CloseGlue = 5,
    EffectLift = 6
};

struct EvidenceItem {
    EvidenceKind kind{EvidenceKind::Subtyping};
    HirTypeId from_type{kInvalidType};
    HirTypeId to_type{kInvalidType};
    PlaceId place{kInvalidPlace};
    RegionVar target_region{kGlobalRegion};
    bool erased_at_codegen{false};
};

/** Structural HIR type term kinds (hash-consed in TypeInterner). */
enum class HirTypeKind : uint8_t {
    Dyn = 0,
    Unit = 1,
    Bool = 2,
    Int64 = 3,
    Rational = 4,
    Float64 = 5,
    Dual64 = 6,
    String = 7,
    Symbol = 8,
    Nominal = 9,
    Function = 10,
    Tensor = 11,
    Borrow = 12,
    Refinement = 13,
    MetaVar = 14,
    Proof = 15
};

struct HirTypeTerm {
    HirTypeKind kind{HirTypeKind::Dyn};
    UsageMode mode{UsageMode::Unrestricted};
    NominalTypeId nominal_id{0};
    RegionVar region{kGlobalRegion};
    LoanVar loan{kNoLoan};
    uint32_t effect_mask{EFFECT_PURE};
    PredicateRef predicate{kTrivialPredicate};
    std::vector<HirTypeId> children; /**< params + ret for Function; elem for Tensor/Borrow/Refinement */
    std::vector<int64_t> shape;      /**< static tensor dims (-1 = dynamic) */

    bool operator==(const HirTypeTerm& o) const noexcept = default;
};

struct HirTypeTermHash {
    size_t operator()(const HirTypeTerm& t) const noexcept {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(t.kind));
        mix(static_cast<uint64_t>(t.mode));
        mix(t.nominal_id);
        mix(t.region);
        mix(t.loan);
        mix(t.effect_mask);
        mix(t.predicate);
        for (HirTypeId c : t.children) mix(c);
        for (int64_t d : t.shape) mix(static_cast<uint64_t>(d));
        return h;
    }
};

/** Structural hash-consing interner for HirTypeTerm (ADR-0004). */
class TypeInterner {
public:
    TypeInterner() {
        /* Pre-intern canonical primitive types at deterministic IDs. */
        dyn_id_ = intern(HirTypeTerm{HirTypeKind::Dyn, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        unit_id_ = intern(HirTypeTerm{HirTypeKind::Unit, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        bool_id_ = intern(HirTypeTerm{HirTypeKind::Bool, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        int64_id_ = intern(HirTypeTerm{HirTypeKind::Int64, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        rational_id_ = intern(HirTypeTerm{HirTypeKind::Rational, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        f64_id_ = intern(HirTypeTerm{HirTypeKind::Float64, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        dual64_id_ = intern(HirTypeTerm{HirTypeKind::Dual64, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        string_id_ = intern(HirTypeTerm{HirTypeKind::String, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
        symbol_id_ = intern(HirTypeTerm{HirTypeKind::Symbol, UsageMode::Unrestricted, 0, kGlobalRegion, kNoLoan, EFFECT_PURE, kTrivialPredicate, {}, {}});
    }

    HirTypeId intern(const HirTypeTerm& term) {
        auto it = index_.find(term);
        if (it != index_.end()) return it->second;
        const HirTypeId id = static_cast<HirTypeId>(terms_.size() + 1u);
        terms_.push_back(term);
        index_.emplace(term, id);
        return id;
    }

    const HirTypeTerm* get(HirTypeId id) const noexcept {
        if (id == kInvalidType || id > terms_.size()) return nullptr;
        return &terms_[id - 1u];
    }

    HirTypeId dyn_type() const noexcept { return dyn_id_; }
    HirTypeId unit_type() const noexcept { return unit_id_; }
    HirTypeId bool_type() const noexcept { return bool_id_; }
    HirTypeId int64_type() const noexcept { return int64_id_; }
    HirTypeId rational_type() const noexcept { return rational_id_; }
    HirTypeId f64_type() const noexcept { return f64_id_; }
    HirTypeId dual64_type() const noexcept { return dual64_id_; }
    HirTypeId string_type() const noexcept { return string_id_; }
    HirTypeId symbol_type() const noexcept { return symbol_id_; }

    HirTypeId make_function(std::vector<HirTypeId> params, HirTypeId ret, uint32_t effects = EFFECT_PURE) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Function;
        t.effect_mask = effects;
        t.children = std::move(params);
        t.children.push_back(ret);
        return intern(t);
    }

    HirTypeId make_tensor(HirTypeId elem, std::vector<int64_t> shape, RegionVar region = kGlobalRegion) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Tensor;
        t.region = region;
        t.children.push_back(elem);
        t.shape = std::move(shape);
        return intern(t);
    }

    HirTypeId make_borrow(HirTypeId target, bool mut_borrow, RegionVar region, LoanVar loan) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Borrow;
        t.mode = mut_borrow ? UsageMode::BorrowedMut : UsageMode::BorrowedShared;
        t.region = region;
        t.loan = loan;
        t.children.push_back(target);
        return intern(t);
    }

    HirTypeId make_linear_nominal(NominalTypeId nom, UsageMode mode, RegionVar region = kGlobalRegion) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Nominal;
        t.mode = mode;
        t.nominal_id = nom;
        t.region = region;
        return intern(t);
    }

    size_t size() const noexcept { return terms_.size(); }

private:
    std::vector<HirTypeTerm> terms_;
    std::unordered_map<HirTypeTerm, HirTypeId, HirTypeTermHash> index_;
    HirTypeId dyn_id_{kInvalidType};
    HirTypeId unit_id_{kInvalidType};
    HirTypeId bool_id_{kInvalidType};
    HirTypeId int64_id_{kInvalidType};
    HirTypeId rational_id_{kInvalidType};
    HirTypeId f64_id_{kInvalidType};
    HirTypeId dual64_id_{kInvalidType};
    HirTypeId string_id_{kInvalidType};
    HirTypeId symbol_id_{kInvalidType};
};

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_TYPES_H
