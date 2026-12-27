/*
 * hir.h — ADR-0004 Typed HIR representation, elaborator, verifier, and eraser.
 *
 * Pipeline:
 *   eshkol_ast_t (surface AST)
 *     -> HirElaborator  -> HirModule (Typed HIR + FlowEnv + Evidence)
 *     -> HirVerifier    -> VerificationResult (sole authorization to lower)
 *     -> HirEraser      -> Erased HirModule (ready for LLVM 21 IR / VM bytecode)
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_HIR_H
#define ESHKOL_HIR_HIR_H

#include <eshkol/eshkol.h>
#include <eshkol/hir/flow_env.h>
#include <eshkol/hir/hir_types.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::hir {

enum class HirKind : uint8_t {
    Unit = 0,
    LiteralInt,
    LiteralFloat,
    LiteralBool,
    LiteralString,
    LiteralSymbol,
    Var,
    Define,
    Let,
    Lambda,
    Call,
    If,
    Seq,
    Set,
    Region,
    Owned,
    Move,
    Borrow,
    Drop,
    Close,
    Promote,
    Cast,
    RefinementGuard,
    EffectPerform,
    EffectHandle,
    Diff,
    TensorOp,
    ProofTerm,
    /* ADR-0066: Polarized Quantitative Sequent Calculus (λ̄μ̃μ_Q) & DiLL */
    Cut,        /**< ⟨v | e⟩: producer children[0] meets coterm children[1] */
    Mu,         /**< μα.c: capture continuation */
    MuTilde,    /**< μ̃x.c: consumer / join point / handler / reverse adjoint */
    ShiftUp,    /**< ↑v: suspend positive value into negative computation */
    ShiftDown,  /**< ↓e: force/box negative computation into positive value */
    CoDerelict, /**< DiLL A ⊸ !A: inject linear perturbation dx */
    CoContract, /**< DiLL !A ⊗ !A ⊸ !A: formal R-sum / resource merge */
    CoWeaken,   /**< DiLL 1 ⊸ !A: zero proof */
    ProofSum,   /**< Formal R-linear combination Σ r_i π_i */
    StrictJ,    /**< 2LTT Exo strict-equality eliminator */
    Transport,  /**< 2LTT Fibrant transport (zero-copy when has_layout_bijection) */
    Error
};

struct HirBinding {
    PlaceId place{kInvalidPlace};
    std::string name;
    HirTypeId type{kInvalidType};
    UsageMode mode{UsageMode::Unrestricted};
    HirNodeId init{kInvalidHirNode};
};

struct HirNode {
    HirNodeId id{kInvalidHirNode};
    HirKind kind{HirKind::Unit};
    NodeId source_node{ESHKOL_NODE_ID_NONE};
    HirTypeId type{kInvalidType};
    uint32_t effects{EFFECT_PURE};
    RegionVar region{kGlobalRegion};
    LoanVar loan{kNoLoan};
    PlaceId place{kInvalidPlace};
    UsageMode mode{UsageMode::Unrestricted};
    Polarity polarity{Polarity::Positive};
    bool is_mut_borrow{false};
    bool erased{false};
    bool has_layout_bijection{false}; /**< True when Transport lowers to zero-copy Exo stride view */
    bool is_noalias{false};           /**< Stamped by HirEraser from QTT 1 / Borrow proofs */
    bool is_readonly{false};          /**< Stamped by HirEraser from BorrowedShared proofs */

    /* Literal payloads */
    int64_t int_val{0};
    double float_val{0.0};
    bool bool_val{false};
    std::string text; /**< symbol/string/callee/op name */

    /* Structured children */
    std::vector<HirBinding> bindings; /**< Let / Lambda params */
    std::vector<HirNodeId> children;  /**< Call args, Seq exprs, If [cond,then,else], body, cleanup */
    std::vector<EvidenceItem> evidence;
};

struct TypedExprSideEntry {
    NodeId source_node{ESHKOL_NODE_ID_NONE};
    HirNodeId hir_node{kInvalidHirNode};
    HirTypeId type{kInvalidType};
    uint32_t effects{EFFECT_PURE};
    UsageMode mode{UsageMode::Unrestricted};
};

class HirModule {
public:
    HirNodeId alloc_node(HirKind kind, NodeId source_node = ESHKOL_NODE_ID_NONE) {
        HirNode n{};
        n.id = static_cast<HirNodeId>(nodes_.size() + 1u);
        n.kind = kind;
        n.source_node = source_node;
        nodes_.push_back(std::move(n));
        if (source_node != ESHKOL_NODE_ID_NONE) {
            source_to_hir_[source_node] = nodes_.back().id;
        }
        return nodes_.back().id;
    }

    HirNode* node(HirNodeId id) noexcept {
        if (id == kInvalidHirNode || id > nodes_.size()) return nullptr;
        return &nodes_[id - 1u];
    }

    const HirNode* node(HirNodeId id) const noexcept {
        if (id == kInvalidHirNode || id > nodes_.size()) return nullptr;
        return &nodes_[id - 1u];
    }

    PlaceId fresh_place() noexcept { return ++next_place_; }
    RegionVar fresh_region() noexcept { return ++next_region_; }
    LoanVar fresh_loan() noexcept { return ++next_loan_; }

    TypeInterner& types() noexcept { return types_; }
    const TypeInterner& types() const noexcept { return types_; }

    std::vector<HirNodeId>& roots() noexcept { return roots_; }
    const std::vector<HirNodeId>& roots() const noexcept { return roots_; }

    const std::vector<HirNode>& all_nodes() const noexcept { return nodes_; }

    HirNodeId hir_for_source(NodeId src) const noexcept {
        auto it = source_to_hir_.find(src);
        return it == source_to_hir_.end() ? kInvalidHirNode : it->second;
    }

    void record_side_entry(const TypedExprSideEntry& e) {
        if (e.source_node != ESHKOL_NODE_ID_NONE) {
            side_table_[e.source_node] = e;
        }
    }

    const TypedExprSideEntry* lookup_side_entry(NodeId src) const noexcept {
        auto it = side_table_.find(src);
        return it == side_table_.end() ? nullptr : &it->second;
    }

    std::vector<FlowDiagnostic>& diagnostics() noexcept { return diags_; }
    const std::vector<FlowDiagnostic>& diagnostics() const noexcept { return diags_; }

    bool strict_types() const noexcept { return strict_types_; }
    void set_strict_types(bool v) noexcept { strict_types_ = v; }

private:
    TypeInterner types_;
    std::vector<HirNode> nodes_;
    std::vector<HirNodeId> roots_;
    std::unordered_map<NodeId, HirNodeId> source_to_hir_;
    std::unordered_map<NodeId, TypedExprSideEntry> side_table_;
    std::vector<FlowDiagnostic> diags_;
    PlaceId next_place_{0};
    RegionVar next_region_{0};
    LoanVar next_loan_{0};
    bool strict_types_{false};
};

struct VerificationResult {
    bool ok{true};
    std::vector<FlowDiagnostic> errors;
};

/** Lowers surface `eshkol_ast_t` into ADR-0004 Typed HIR with FlowEnv & evidence. */
class HirElaborator {
public:
    HirModule elaborate(const std::vector<eshkol_ast_t>& forms);
    HirNodeId elaborate_expr(HirModule& mod,
                             const eshkol_ast_t* ast,
                             FlowEnv& env,
                             RegionVar current_region,
                             uint32_t scope_depth);

private:
    std::vector<std::unordered_map<std::string, PlaceId>> lexical_scopes_;

    PlaceId lookup_name(const std::string& name) const;
    void push_lexical_scope();
    void pop_lexical_scope(HirModule& mod,
                           FlowEnv& env,
                           uint32_t scope_depth,
                           NodeId exit_site,
                           std::vector<HirNodeId>& cleanup_nodes);
};

/** Verifies all ADR-0004 HIR invariants before erasure and backend lowering. */
class HirVerifier {
public:
    VerificationResult verify(const HirModule& mod) const;
};

/** Erases proofs, static region/loan names, and proved refinements for codegen. */
class HirEraser {
public:
    HirModule erase(const HirModule& verified_mod) const;
};

/** Format a Typed or Erased HIR module as readable S-expressions. */
std::string print_hir_module(const HirModule& mod);

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_H
