/*
 * hir_lower_mir.h — Erased-HIR -> Executable MIR lowerer (ADR-0067 Phase 2).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_HIR_LOWER_MIR_H
#define ESHKOL_MIR_HIR_LOWER_MIR_H

#include <eshkol/hir/hir.h>
#include <eshkol/mir/mir.h>

#include <string>

namespace eshkol::mir {

struct HirLowerMIRResult {
    bool ok{false};
    MirModule module;
    std::string error;
};

class HirLowerMIR {
public:
    HirLowerMIRResult lower(const eshkol::hir::HirModule& erased_mod,
                            MirDialect dialect = MirDialect::Scheme,
                            bool allow_unerased = false) const;
};

}  // namespace eshkol::mir

#endif  // ESHKOL_MIR_HIR_LOWER_MIR_H
