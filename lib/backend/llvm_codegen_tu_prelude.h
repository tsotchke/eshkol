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
#include <filesystem>
namespace llvm { class TargetMachine; class TargetOptions; }
namespace eshkol::profile { struct EmbeddedTarget; }
namespace eshkol::hott { class TypeChecker; class TypeEnvironment; }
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

namespace eshkol::llvm_codegen_detail {
std::string& debugSourceFilename();
std::string& debugSourceDirectory();
std::string& sourceHostpath();
int& optimizationLevel();
bool isLambdaName(const std::string& name);
llvm::GlobalValue::LinkageTypes publicDefinitionLinkage(bool library_mode);
std::string mangleSchemeFunctionLinkerName(const std::string& name);
void coerceCallArgIntegerTypes(llvm::Module& module);
void coerceIntegerBinaryOperandTypes(llvm::Module& module);
void normalizeDebugLocations(llvm::Module& module, llvm::LLVMContext& ctx);
void optimizeModule(llvm::Module& module, llvm::TargetMachine* TM, bool is_wasm = false);
void deadStripWasmModule(llvm::Module& module);
#if LLVM_VERSION_MAJOR >= 18
llvm::CodeGenOptLevel getCodeGenOptLevel();
#else
llvm::CodeGenOpt::Level getCodeGenOptLevel();
#endif
unsigned int linkSubprocessTimeoutSeconds();
bool appendHostRuntimeLinkArgs(std::vector<std::string>& link_args);
void appendConfiguredLinkArgs(const char* raw_args, std::vector<std::string>& link_args);
void appendHostAgentFfiDependencyLinkArgs(std::vector<std::string>& link_args,
                                          const std::filesystem::path& agent_library_dir);
void appendHostLlvmLinkArgs(std::vector<std::string>& link_args);
void appendHostTensorcoreLinkArgs(std::vector<std::string>& link_args);
bool isReplNativeCFunction(const std::string& name);
void resetReplGlobalState();

struct ExternalFuncInfo {
    size_t num_params;
    bool is_variadic;
};
std::unordered_map<std::string, ExternalFuncInfo>& externalFunctions();
std::mutex& externalMutex();
const std::string& sourceTextForFile(const std::string& path);
void seedTypeCheckerWithReplFunctions(eshkol::hott::TypeChecker& checker, eshkol::hott::TypeEnvironment& env);
}  // namespace eshkol::llvm_codegen_detail

class ScopedAstProvenance {
public:
    explicit ScopedAstProvenance(uint32_t source_file_id) {
        if (source_file_id == 0) return;
        if (source_file_id == ::eshkol::llvm_codegen_detail::sourceFileIdActive()) return;
        const char* name = eshkol_source_file_name(source_file_id);
        if (!name || !*name) return;
        if (::eshkol::llvm_codegen_detail::sourceFilepath() == name) {
            // Same file under a different route in. Record the id so the next
            // node from this file settles on the integer compare above instead
            // of resolving the name again.
            ::eshkol::llvm_codegen_detail::sourceFileIdActive() = source_file_id;
            return;
        }
        // Resolve the text BEFORE rebinding ::eshkol::llvm_codegen_detail::sourceFilepath(): sourceTextForFile
        // short-circuits on `path == ::eshkol::llvm_codegen_detail::sourceFilepath()` to reuse the ambient
        // text, so assigning the new path first made that test trivially true
        // and handed back the OUTGOING file's text — the caret then rendered a
        // line from the wrong file (or nothing, when the new line number ran
        // past the old file's end).
        const char* host = eshkol_source_file_host_path(source_file_id);
        std::string text = ::eshkol::llvm_codegen_detail::sourceTextForFile(std::string(host && *host ? host : name));
        saved_path_ = std::move(::eshkol::llvm_codegen_detail::sourceFilepath());
        saved_host_ = std::move(::eshkol::llvm_codegen_detail::sourceHostpath());
        saved_text_ = std::move(::eshkol::llvm_codegen_detail::sourceText());
        saved_file_id_ = ::eshkol::llvm_codegen_detail::sourceFileIdActive();
        active_ = true;
        ::eshkol::llvm_codegen_detail::sourceFilepath() = name;
        ::eshkol::llvm_codegen_detail::sourceHostpath() = host ? host : "";
        ::eshkol::llvm_codegen_detail::sourceText() = std::move(text);
        ::eshkol::llvm_codegen_detail::sourceFileIdActive() = source_file_id;
    }
    ~ScopedAstProvenance() {
        if (!active_) return;
        ::eshkol::llvm_codegen_detail::sourceFilepath() = std::move(saved_path_);
        ::eshkol::llvm_codegen_detail::sourceHostpath() = std::move(saved_host_);
        ::eshkol::llvm_codegen_detail::sourceText() = std::move(saved_text_);
        ::eshkol::llvm_codegen_detail::sourceFileIdActive() = saved_file_id_;
    }
    ScopedAstProvenance(const ScopedAstProvenance&) = delete;
    ScopedAstProvenance& operator=(const ScopedAstProvenance&) = delete;
private:
    std::string saved_host_;
    std::string saved_path_;
    std::string saved_text_;
    uint32_t saved_file_id_ = 0;
    bool active_ = false;
};


#include <atomic>
namespace eshkol::llvm_codegen_detail {
bool& freestandingCodegen();
bool& freestandingKernelCodegen();
bool& sharedLibraryExports();
std::unordered_map<std::string, uint64_t>& replSexprValues();
std::atomic<int>& replDefineCounter();
bool& replHasLastValue();
eshkol_tagged_value_t& replLastValue();
std::map<std::string, std::string>& sourceTextByFile();
void initializeCachedTargetInfo();
std::string& cachedTargetTriple();
std::string& cachedCpuName();
std::string& cachedCpuFeatures();
const eshkol::profile::EmbeddedTarget* embeddedTargetForModule(const llvm::Module& module);
std::string effectiveEmbeddedTargetFeatures(const eshkol::profile::EmbeddedTarget& target, bool freestanding_kernel);
void applyEmbeddedTargetOptions(const eshkol::profile::EmbeddedTarget& target, llvm::TargetOptions& options, bool freestanding_kernel);
std::string userGlobalStorageName(const std::string& name, bool library_mode, bool repl_mode);
bool moduleIsFreestandingKernel(const llvm::Module& module);
}  // namespace eshkol::llvm_codegen_detail


#if LLVM_VERSION_MAJOR >= 18
#define ESHKOL_CODEGEN_FILETYPE llvm::CodeGenFileType::ObjectFile
#else
#define ESHKOL_CODEGEN_FILETYPE llvm::CGFT_ObjectFile
#endif

#endif

#endif  // ESHKOL_BACKEND_LLVM_CODEGEN_TU_PRELUDE_H
