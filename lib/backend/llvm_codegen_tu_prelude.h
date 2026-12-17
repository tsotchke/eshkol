/*
 * llvm_codegen_tu_prelude.h — Shared include prelude for modular
 * EshkolLLVMCodeGen translation units extracted from llvm_codegen.cpp.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_BACKEND_LLVM_CODEGEN_TU_PRELUDE_H
#define ESHKOL_BACKEND_LLVM_CODEGEN_TU_PRELUDE_H

#include "clause_body.h"
#include "match_pattern_scope.h"
#include "../core/ascription_tags.h"
#include "../core/arena_memory.h"
#include "../core/taylor_opcodes.h"
#include <eshkol/eshkol.h>
#include <eshkol/core/ast_routing.h>
#include <eshkol/module_resolver.h>
#include <eshkol/llvm_backend.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/backend/libm_codegen.h>
#include <eshkol/backend/ir_builder.h>
#include <eshkol/backend/noreturn_blocks.h>
#include <eshkol/backend/closure_capture_scope.h>
#include <eshkol/backend/static_callee_binding.h>
#include <eshkol/backend/llvm_codegen.h>
#include <eshkol/util/continuation_task.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/syntax_datum.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/semantic_identity.h>
#include <eshkol/frontend/shadowable_ops.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/frontend/incrementalize.h>
#include <eshkol/core/arity_contract.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/runtime_exports.h>
#include <eshkol/logger.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
#include <llvm/TargetParser/Triple.h>
static inline llvm::Triple eshkolGetModuleTargetTriple(const llvm::Module& module) {
#if LLVM_VERSION_MAJOR >= 21
    return module.getTargetTriple();
#else
    return llvm::Triple(module.getTargetTriple());
#endif
}
#ifndef ESHKOL_GET_INTRINSIC
#if LLVM_VERSION_MAJOR >= 20
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getDeclaration(mod, id, types)
#endif
#endif
#endif

#endif  // ESHKOL_BACKEND_LLVM_CODEGEN_TU_PRELUDE_H
