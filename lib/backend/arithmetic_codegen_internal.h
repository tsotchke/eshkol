/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Internal shared helpers for lib/backend/arithmetic_codegen*.cpp.
 */

#ifndef ESHKOL_ARITHMETIC_CODEGEN_INTERNAL_H
#define ESHKOL_ARITHMETIC_CODEGEN_INTERNAL_H

#include <eshkol/backend/arithmetic_codegen.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

namespace eshkol {
namespace arith_detail {

llvm::Value* getArenaPtr(CodegenContext& ctx);
llvm::Value* emitBignumPromotion(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                 llvm::Value* left_int, llvm::Value* right_int,
                                 int op_code);
llvm::Function* getRationalCreateFunc(CodegenContext& ctx);

} // namespace arith_detail
} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
#endif // ESHKOL_ARITHMETIC_CODEGEN_INTERNAL_H
