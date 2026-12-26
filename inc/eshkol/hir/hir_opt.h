/*
 * hir_opt.h — ADR-0004 Typed/Erased HIR optimization passes.
 *
 * Runs backend-independent optimizations ONCE on HIR before lowering to both
 * LLVM 21 IR and ESKB v2 VM bytecode:
 *   1. Exact constant folding & pure algebraic simplification
 *   2. Dead-branch elimination on constant `if` conditions
 *   3. Pure scalar region & promotion elision (zero-allocation fast path)
 *   4. Dead pure-expression elimination in `Seq` and unused pure `Let` bindings
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_HIR_OPT_H
#define ESHKOL_HIR_HIR_OPT_H

#include <eshkol/hir/hir.h>

#include <cstddef>

namespace eshkol::hir {

struct HirOptStats {
    size_t constants_folded{0};
    size_t branches_eliminated{0};
    size_t regions_elided{0};
    size_t dead_stmts_eliminated{0};
    size_t algebraic_simplifications{0};
    size_t copies_propagated{0};
    size_t functions_inlined{0};
    size_t cuts_eliminated{0};
    size_t tensor_ops_fused{0};
    size_t nodes_before{0};
    size_t nodes_after{0};
};

class HirOptimizer {
public:
    /**
     * Optimize `mod` to a fixed point (bounded by `max_iters`), returning a
     * compacted optimized `HirModule` and populating `stats_out` if non-null.
     */
    HirModule optimize(const HirModule& mod,
                       HirOptStats* stats_out = nullptr,
                       size_t max_iters = 4) const;
};

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_OPT_H
