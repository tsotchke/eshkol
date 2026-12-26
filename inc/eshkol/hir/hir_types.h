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

/** Usage / linearity mode of a place or type (ADR-0004 / ADR-0066 QTT semiring). */
enum class UsageMode : uint8_t {
    Unrestricted = 0,   /**< QTT ω */
    Affine = 1,
    Linear = 2,         /**< QTT 1 (qubits, linear handles, noalias owned tensors) */
    BorrowedShared = 3, /**< &T (LLVM noalias readonly) */
    BorrowedMut = 4,    /**< &mut T (LLVM noalias) */
    Erased = 5          /**< QTT 0 (proofs, shapes, types — 0 runtime bytes) */
};

/** Two-Level Type Theory (2LTT) universe stratification (ADR-0066). */
enum class UniverseLayer : uint8_t {
    Exo = 0,     /**< Strict outer layer: hardware layouts, OALR regions, StrictEq */
    Fibrant = 1  /**< Fibrant Cubical HoTT layer: PathP, Transp, HComp, Glue/ua */
};

/** Cohesive modality separating exact discrete carriers from smooth/inexact (ADR-0066). */
enum class CohesiveModality : uint8_t {
    Smooth = 0,       /**< Float64, Dual64, Jet<Float64>, smooth manifolds */
    DiscreteFlat = 1  /**< ♭: Int64, Rational, ExactInt, RingElem, Fin n */
};

/** Homotopy truncation level for observational hSet / hProp fast path (ADR-0066). */
enum class TruncationLevel : uint8_t {
    HProp = 0,    /**< (-1)-truncated: mere proposition, proof-irrelevant */
    HSet = 1,     /**< 0-truncated: observational equality, zero hcomp */
    Groupoid = 2, /**< 1-truncated */
    Higher = 3    /**< ∞-groupoid: full cubical Kan composition */
};

/** Polarity in Polarized Quantitative Sequent Calculus λ̄μ̃μ_Q (ADR-0066). */
enum class Polarity : uint8_t {
    Positive = 0, /**< CBV eager values: unboxed scalars, tensors, sums, !A */
    Negative = 1  /**< CBN/CBNeed computations: functions, thunks, streams, coterms */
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
    Proof = 15,
    Jet = 16,        /**< Infinitesimal disk D_k: children=[base_T], jet_order=k */
    TensorView = 17, /**< Exo zero-copy strided view (CFI_cdesc_t / DLPack compatible) */
    StrictEq = 18,   /**< 2LTT Exo strict equality (≡ˢ) */
    Path = 19,       /**< 2LTT Fibrant cubical path (PathP) */
    Hom = 20,        /**< Directed interval 2 morphism (Hom_A x y) */
    Equiv = 21,      /**< Fibrant equivalence (A ≃ B) */
    ShiftUp = 22,    /**< Polarity shift ↑A⁺ (positive -> negative computation) */
    ShiftDown = 23,  /**< Polarity shift ↓A⁻ (negative -> positive value) */
    Bang = 24,       /**< DiLL exponential modality !A */
    Coterm = 25      /**< Sequent consumer / continuation / adjoint A⊥ */
};

struct HirTypeTerm {
    HirTypeKind kind{HirTypeKind::Dyn};
    UsageMode mode{UsageMode::Unrestricted};
    NominalTypeId nominal_id{0};
    RegionVar region{kGlobalRegion};
    LoanVar loan{kNoLoan};
    uint32_t effect_mask{EFFECT_PURE};
    PredicateRef predicate{kTrivialPredicate};
    std::vector<HirTypeId> children; /**< params + ret for Function; elem for Tensor/Borrow/Jet/Bang/Coterm */
    std::vector<int64_t> shape;      /**< static tensor dims (-1 = dynamic) */
    UniverseLayer layer{UniverseLayer::Exo};
    CohesiveModality modality{CohesiveModality::Smooth};
    TruncationLevel trunc{TruncationLevel::HSet};
    Polarity polarity{Polarity::Positive};
    uint16_t universe_level{0};
    uint16_t jet_order{0};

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
        mix(static_cast<uint64_t>(t.layer));
        mix(static_cast<uint64_t>(t.modality));
        mix(static_cast<uint64_t>(t.trunc));
        mix(static_cast<uint64_t>(t.polarity));
        mix(t.universe_level);
        mix(t.jet_order);
        for (HirTypeId c : t.children) mix(c);
        for (int64_t d : t.shape) mix(static_cast<uint64_t>(d));
        return h;
    }
};

/** Structural hash-consing interner for HirTypeTerm (ADR-0004 / ADR-0066). */
class TypeInterner {
public:
    TypeInterner() {
        /* Pre-intern canonical primitive types at deterministic IDs. */
        auto mk_prim = [](HirTypeKind k, CohesiveModality mod) {
            HirTypeTerm t{};
            t.kind = k;
            t.layer = UniverseLayer::Exo;
            t.modality = mod;
            t.trunc = TruncationLevel::HSet;
            t.polarity = Polarity::Positive;
            return t;
        };
        dyn_id_ = intern(mk_prim(HirTypeKind::Dyn, CohesiveModality::Smooth));
        unit_id_ = intern(mk_prim(HirTypeKind::Unit, CohesiveModality::DiscreteFlat));
        bool_id_ = intern(mk_prim(HirTypeKind::Bool, CohesiveModality::DiscreteFlat));
        int64_id_ = intern(mk_prim(HirTypeKind::Int64, CohesiveModality::DiscreteFlat));
        rational_id_ = intern(mk_prim(HirTypeKind::Rational, CohesiveModality::DiscreteFlat));
        f64_id_ = intern(mk_prim(HirTypeKind::Float64, CohesiveModality::Smooth));
        dual64_id_ = intern(mk_prim(HirTypeKind::Dual64, CohesiveModality::Smooth));
        string_id_ = intern(mk_prim(HirTypeKind::String, CohesiveModality::DiscreteFlat));
        symbol_id_ = intern(mk_prim(HirTypeKind::Symbol, CohesiveModality::DiscreteFlat));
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

    HirTypeId make_erased(HirTypeId inner) {
        const HirTypeTerm* base = get(inner);
        HirTypeTerm t = base ? *base : HirTypeTerm{};
        t.mode = UsageMode::Erased;
        return intern(t);
    }

    HirTypeId make_flat(HirTypeId inner) {
        const HirTypeTerm* base = get(inner);
        HirTypeTerm t = base ? *base : HirTypeTerm{};
        t.modality = CohesiveModality::DiscreteFlat;
        return intern(t);
    }

    HirTypeId make_jet(HirTypeId elem, uint16_t order) {
        const HirTypeTerm* et = get(elem);
        HirTypeTerm t{};
        t.kind = HirTypeKind::Jet;
        t.jet_order = order;
        t.layer = UniverseLayer::Exo;
        t.modality = et ? et->modality : CohesiveModality::Smooth;
        t.polarity = Polarity::Positive;
        t.children.push_back(elem);
        return intern(t);
    }

    HirTypeId make_tensor_view(HirTypeId elem, std::vector<int64_t> shape, UsageMode mode = UsageMode::BorrowedShared) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::TensorView;
        t.mode = mode;
        t.layer = UniverseLayer::Exo;
        t.polarity = Polarity::Positive;
        t.children.push_back(elem);
        t.shape = std::move(shape);
        return intern(t);
    }

    HirTypeId make_strict_eq(HirTypeId lhs, HirTypeId rhs) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::StrictEq;
        t.mode = UsageMode::Erased;
        t.layer = UniverseLayer::Exo;
        t.trunc = TruncationLevel::HProp;
        t.children = {lhs, rhs};
        return intern(t);
    }

    HirTypeId make_path(HirTypeId space, HirTypeId lhs, HirTypeId rhs) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Path;
        t.mode = UsageMode::Erased;
        t.layer = UniverseLayer::Fibrant;
        t.trunc = TruncationLevel::Higher;
        t.children = {space, lhs, rhs};
        return intern(t);
    }

    HirTypeId make_hom(HirTypeId cat, HirTypeId src, HirTypeId dst) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Hom;
        t.layer = UniverseLayer::Fibrant;
        t.polarity = Polarity::Negative;
        t.children = {cat, src, dst};
        return intern(t);
    }

    HirTypeId make_equiv(HirTypeId a, HirTypeId b) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Equiv;
        t.layer = UniverseLayer::Fibrant;
        t.children = {a, b};
        return intern(t);
    }

    HirTypeId make_bang(HirTypeId inner) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Bang;
        t.polarity = Polarity::Positive;
        t.children.push_back(inner);
        return intern(t);
    }

    HirTypeId make_coterm(HirTypeId inner) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::Coterm;
        t.polarity = Polarity::Negative;
        t.children.push_back(inner);
        return intern(t);
    }

    HirTypeId make_shift_up(HirTypeId pos) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::ShiftUp;
        t.polarity = Polarity::Negative;
        t.children.push_back(pos);
        return intern(t);
    }

    HirTypeId make_shift_down(HirTypeId neg) {
        HirTypeTerm t{};
        t.kind = HirTypeKind::ShiftDown;
        t.polarity = Polarity::Positive;
        t.children.push_back(neg);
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
