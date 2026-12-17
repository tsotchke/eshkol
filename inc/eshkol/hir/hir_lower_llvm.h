/*
 * hir_lower_llvm.h — Direct Erased-HIR -> LLVM 21 IR lowerer (ADR-0004).
 *
 * Lowers a verified, erased `eshkol::hir::HirModule` directly into an
 * `llvm::Module` (validated via `llvm::verifyModule`) without walking raw
 * surface `eshkol_ast_t`.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_HIR_LOWER_LLVM_H
#define ESHKOL_HIR_HIR_LOWER_LLVM_H

#include <eshkol/hir/hir.h>

#include <string>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <memory>
#endif

namespace eshkol::hir {

struct HirLowerLLVMResult {
    bool ok{false};
    std::string ir_text;
    std::string error;
    size_t functions_emitted{0};
    size_t instructions_emitted{0};
};

class HirLowerLLVM {
public:
    /**
     * Lower `erased_mod` into a verified LLVM 21 IR module and serialize to
     * `result.ir_text`. Refuses unverified/non-erased modules unless
     * `allow_unerased` is true.
     */
    HirLowerLLVMResult lower_to_ir(const HirModule& erased_mod,
                                   const std::string& module_name = "eshkol_hir_module",
                                   bool allow_unerased = false) const;

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
    std::unique_ptr<llvm::Module> lower_to_module(const HirModule& erased_mod,
                                                  llvm::LLVMContext& ctx,
                                                  const std::string& module_name,
                                                  std::string* error_out = nullptr) const;
#endif
};

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_LOWER_LLVM_H
