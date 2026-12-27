/*
 * hir_printer.cpp — Human-readable S-expression printer for ADR-0004 Typed HIR
 * and Erased HIR (`eshkol-run --dump-hir`).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <sstream>

namespace eshkol::hir {

namespace {

const char* kind_name(HirKind k) {
    switch (k) {
        case HirKind::Unit:            return "unit";
        case HirKind::LiteralInt:      return "int";
        case HirKind::LiteralFloat:    return "f64";
        case HirKind::LiteralBool:     return "bool";
        case HirKind::LiteralString:   return "string";
        case HirKind::LiteralSymbol:   return "symbol";
        case HirKind::Var:             return "var";
        case HirKind::Define:          return "define";
        case HirKind::Let:             return "let";
        case HirKind::Lambda:          return "lambda";
        case HirKind::Call:            return "call";
        case HirKind::If:              return "if";
        case HirKind::Seq:             return "seq";
        case HirKind::Set:             return "set!";
        case HirKind::Region:          return "region";
        case HirKind::Owned:           return "owned";
        case HirKind::Move:            return "move";
        case HirKind::Borrow:          return "borrow";
        case HirKind::Drop:            return "drop";
        case HirKind::Close:           return "close";
        case HirKind::Promote:         return "promote";
        case HirKind::Cast:            return "cast";
        case HirKind::RefinementGuard: return "refine-guard";
        case HirKind::EffectPerform:   return "perform";
        case HirKind::EffectHandle:    return "handle";
        case HirKind::Diff:            return "diff";
        case HirKind::TensorOp:        return "tensor-op";
        case HirKind::ProofTerm:       return "proof";
        case HirKind::Cut:             return "cut";
        case HirKind::Mu:              return "mu";
        case HirKind::MuTilde:         return "mu-tilde";
        case HirKind::ShiftUp:         return "shift-up";
        case HirKind::ShiftDown:       return "shift-down";
        case HirKind::CoDerelict:      return "co-derelict";
        case HirKind::CoContract:      return "co-contract";
        case HirKind::CoWeaken:        return "co-weaken";
        case HirKind::ProofSum:        return "proof-sum";
        case HirKind::StrictJ:         return "strict-j";
        case HirKind::Transport:       return "transport";
        case HirKind::Error:           return "error";
    }
    return "unknown";
}

const char* mode_name(UsageMode m) {
    switch (m) {
        case UsageMode::Unrestricted:   return "unrestricted";
        case UsageMode::Affine:         return "affine";
        case UsageMode::Linear:         return "linear";
        case UsageMode::BorrowedShared: return "borrow-shared";
        case UsageMode::BorrowedMut:    return "borrow-mut";
        case UsageMode::Erased:         return "erased";
    }
    return "unrestricted";
}

void format_effects(std::ostringstream& os, uint32_t mask) {
    if (mask == EFFECT_PURE) {
        os << "pure";
        return;
    }
    bool first = true;
    auto emit = [&](uint32_t bit, const char* name) {
        if (mask & bit) {
            if (!first) os << "|";
            os << name;
            first = false;
        }
    };
    emit(EFFECT_IO, "io");
    emit(EFFECT_STATE, "state");
    emit(EFFECT_ALLOC, "alloc");
    emit(EFFECT_RAISE, "raise");
    emit(EFFECT_DIVERGE, "diverge");
    emit(EFFECT_FFI, "ffi");
    emit(EFFECT_AD, "ad");
    emit(EFFECT_QUANTUM, "quantum");
}

void print_node(const HirModule& mod, HirNodeId id, int indent, std::ostringstream& os) {
    const HirNode* n = mod.node(id);
    if (!n) return;
    for (int i = 0; i < indent; ++i) os << "  ";
    os << "(" << kind_name(n->kind) << " #" << n->id;
    if (!n->text.empty()) os << " :" << n->text;
    if (n->kind == HirKind::LiteralInt) os << " " << n->int_val;
    if (n->kind == HirKind::LiteralFloat) os << " " << n->float_val;
    if (n->kind == HirKind::LiteralBool) os << (n->bool_val ? " #t" : " #f");
    if (n->place != kInvalidPlace) os << " @p" << n->place;
    if (n->region != kGlobalRegion) os << " @r" << n->region;
    if (n->loan != kNoLoan) os << " @l" << n->loan;
    if (n->mode != UsageMode::Unrestricted) os << " :" << mode_name(n->mode);
    if (n->effects != EFFECT_PURE) {
        os << " !";
        format_effects(os, n->effects);
    }
    if (!n->evidence.empty()) os << " [ev=" << n->evidence.size() << "]";
    if (n->bindings.empty() && n->children.empty()) {
        os << ")\n";
        return;
    }
    os << "\n";
    for (const HirBinding& b : n->bindings) {
        for (int i = 0; i < indent + 1; ++i) os << "  ";
        os << "(bind " << b.name << " @p" << b.place << " :" << mode_name(b.mode) << "\n";
        print_node(mod, b.init, indent + 2, os);
        for (int i = 0; i < indent + 1; ++i) os << "  ";
        os << ")\n";
    }
    for (HirNodeId ch : n->children) {
        print_node(mod, ch, indent + 1, os);
    }
    for (int i = 0; i < indent; ++i) os << "  ";
    os << ")\n";
}

}  // namespace

std::string print_hir_module(const HirModule& mod) {
    std::ostringstream os;
    os << "; Eshkol ADR-0004 Typed HIR (" << mod.all_nodes().size()
       << " nodes, " << mod.roots().size() << " roots)\n";
    for (HirNodeId r : mod.roots()) {
        print_node(mod, r, 0, os);
    }
    return os.str();
}

}  // namespace eshkol::hir
