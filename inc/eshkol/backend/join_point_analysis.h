/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Join-Point Analysis (ADR-0066 v1.5 groundwork).
 *
 * Identifies internal helper functions whose every call site is in strict tail
 * position and whose address never escapes (Maurer, Downen, Ariola, Peyton
 * Jones, PLDI 2017: "Compiling without Continuations"). In v1.5, eligible join
 * points lower directly to intra-procedural SSA blocks + PHI nodes instead of
 * allocating closure frames or stack frames.
 */

#ifndef ESHKOL_BACKEND_JOIN_POINT_ANALYSIS_H
#define ESHKOL_BACKEND_JOIN_POINT_ANALYSIS_H

#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/User.h>

#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

namespace eshkol {

struct JoinPointCandidate {
    llvm::Function* fn = nullptr;
    llvm::Function* unique_caller = nullptr; // non-null if all non-self calls come from one function
    std::size_t tail_call_sites = 0;
    std::size_t self_tail_calls = 0;
};

struct JoinPointReport {
    std::size_t internal_functions_scanned = 0;
    std::vector<JoinPointCandidate> candidates;
};

namespace detail {

/// Returns true iff `call` is immediately returned by its enclosing basic block
/// (direct tail call: `call` -> `ret call` or `call` (void) -> `ret void`).
inline bool isStrictTailCall(const llvm::CallBase* call) {
    if (!call || !call->getParent()) return false;
    const llvm::Instruction* next = call->getNextNode();
    if (!next) return false;
    const auto* ret = llvm::dyn_cast<llvm::ReturnInst>(next);
    if (!ret) return false;
    if (call->getType()->isVoidTy()) {
        return ret->getReturnValue() == nullptr;
    }
    return ret->getReturnValue() == call;
}

} // namespace detail

/// Scans `module` for internal, non-variadic, non-escaping functions whose
/// every call site is a strict tail call. Pure analysis pass (does not mutate
/// the IR); intended as the v1.5 precondition for join-point SSA lowering.
inline JoinPointReport analyzeJoinPoints(llvm::Module& module) {
    JoinPointReport report;

    for (llvm::Function& fn : module) {
        if (fn.isDeclaration() || !fn.hasLocalLinkage() || fn.isVarArg()) {
            continue;
        }
        ++report.internal_functions_scanned;

        if (fn.use_empty()) continue;

        bool eligible = true;
        std::size_t tail_sites = 0;
        std::size_t self_tail = 0;
        llvm::Function* sole_external_caller = nullptr;
        bool multiple_external_callers = false;

        for (const llvm::Use& u : fn.uses()) {
            const auto* call = llvm::dyn_cast<llvm::CallBase>(u.getUser());
            // Reject any address-taken escape (bitcast, store, global init, indirect arg).
            if (!call || call->getCalledOperand() != &fn) {
                eligible = false;
                break;
            }
            if (!detail::isStrictTailCall(call)) {
                eligible = false;
                break;
            }
            llvm::Function* caller = const_cast<llvm::Function*>(call->getFunction());
            if (caller == &fn) {
                ++self_tail;
            } else {
                ++tail_sites;
                if (!sole_external_caller) {
                    sole_external_caller = caller;
                } else if (sole_external_caller != caller) {
                    multiple_external_callers = true;
                }
            }
        }

        if (eligible && tail_sites > 0) {
            JoinPointCandidate cand;
            cand.fn = &fn;
            cand.unique_caller = multiple_external_callers ? nullptr : sole_external_caller;
            cand.tail_call_sites = tail_sites;
            cand.self_tail_calls = self_tail;
            report.candidates.push_back(cand);
        }
    }

    return report;
}

} // namespace eshkol

#endif // ESHKOL_BACKEND_JOIN_POINT_ANALYSIS_H
