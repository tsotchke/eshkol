//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//

#include <eshkol/core/scalar_adjoint.h>
#include "repl_jit.h"
#include <eshkol/core/introspection.h>
#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/llvm_backend.h>
#include <eshkol/module_visibility.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/module_resolver.h>
#include <eshkol/stdlib_identity.h>
#include <eshkol/runtime_exports.h>
#include "../core/keychain_native.h"
#include "eshkol/core/curvature_runtime.h"
#include <eshkol/model_io.h>
#include <eshkol/core/bignum.h>
#include <eshkol/core/i128_runtime.h>
#include <eshkol/core/linear_solve.h>
#include <eshkol/core/rational.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/resource_limits.h>  // For the SW-10 limit poll symbol
#include <eshkol/core/reader_limits.h>    // For eshkol_reader_max_pass_depth()
#include <eshkol/types/hott_types.h>  // For TypeId decoding and BuiltinTypes
#include "eshkol/core/net.h"
#include "eshkol/core/tls.h"
#if defined(ESHKOL_PLATFORM_LAYER)
#include <eshkol/platform/audio.h>   // Platform layer bridge (ADR-0053)
#include <eshkol/platform/midi.h>
#include <eshkol/platform/window.h>
#endif
#include "../core/arena_memory.h"  // For runtime function declarations
#include "../frontend/library_registry.h"  // R7RS same-unit define-library resolution
#include <eshkol/backend/blas_backend.h>  // For BLAS runtime functions

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h>  // JITLink-based layer (for Branch26 plugin)
#include <llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h>  // ObjectLinkingLayerCreator arg (LLVM 24)
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include "jit_coff_memory_manager.h"  // Co-located Windows ARM64 RuntimeDyld arena
#include "jit_windows_x64_memory_manager.h"  // Native Windows unwind registration
#include "jitlink_branch26_range_extension.h"  // AArch64 Branch26 range-extension plugin
#include "jit_target_config.h"  // Windows ARM64 external-data import indirection
#include "jit_parallel_init.h"  // JIT-only worker initializer visibility
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/CFG.h>  // For predecessors()
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/Errc.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/DynamicLibrary.h>
#include <llvm/Support/MemoryBuffer.h>  // For loading object files
#include <llvm/Bitcode/BitcodeReader.h>  // For loading .bc files
#include <llvm/TargetParser/SubtargetFeature.h>  // For SubtargetFeatures
#include <llvm/MC/TargetRegistry.h>              // For TargetRegistry
#include <llvm/Target/TargetMachine.h>           // For TargetMachine
#include <llvm/TargetParser/Host.h>              // For sys::getHostCPUName/Features
#include <llvm/IR/LegacyPassManager.h>           // For emitting stdlib.bc -> object
#include <llvm/Passes/PassBuilder.h>             // For JIT -O1/-O2/-O3 optimization pipeline
#include <llvm/Passes/StandardInstrumentations.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Support/xxhash.h>                 // For content-hashing stdlib.bc
#include <llvm/Support/FileSystem.h>             // For atomic cache writes
#include <llvm/ADT/StringExtras.h>               // For utohexstr
#include <llvm/ADT/SmallString.h>
#include <llvm/Object/ObjectFile.h>              // For reading an object's ABI guard symbol

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstddef>
#include <cstdint>
#ifdef _WIN32
#include <malloc.h>           // _aligned_malloc / _aligned_free
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>            // dladdr / dlopen for module-scoped JIT symbols
#endif
#include <filesystem>
#include <set>
#include <vector>
#include <tuple>
#include <cctype>
#include <algorithm>
#include <csignal>

namespace {
eshkol::ReplNativeEvalBoundary g_native_eval_boundary = nullptr;
eshkol::ReplCompileHook g_compile_hook = nullptr;

class ContinuationExtentGuard {
public:
    explicit ContinuationExtentGuard(void* frame)
        : id_(eshkol_continuation_extent_enter(frame)) {}
    ~ContinuationExtentGuard() { eshkol_continuation_extent_leave(id_); }
    ContinuationExtentGuard(const ContinuationExtentGuard&) = delete;
    ContinuationExtentGuard& operator=(const ContinuationExtentGuard&) = delete;
private:
    uint64_t id_;
};
}

extern "C" void eshkol_build_quoted_datum_sret(
    eshkol_tagged_value_t* out, arena_t* arena, const uint8_t* data, uint64_t len);

extern "C" void eshkol_repl_set_native_eval_boundary(
    eshkol::ReplNativeEvalBoundary boundary) {
    g_native_eval_boundary = boundary;
}

extern "C" int eshkol_repl_invoke_native(
    eshkol::ReplNativeEvalFunction function, int32_t* result, int* signal_number) {
    if (g_native_eval_boundary) {
        return g_native_eval_boundary(function, result, signal_number);
    }
    *result = function(0, nullptr);
    if (signal_number) *signal_number = 0;
    return 0;
}

extern "C" void eshkol_repl_set_compile_hook(eshkol::ReplCompileHook hook) {
    g_compile_hook = hook;
}

extern "C" void eshkol_repl_run_compile_hook() {
    if (g_compile_hook) g_compile_hook();
}

static constexpr char eshkol_path_separator =
#ifdef _WIN32
    ';';
#else
    ':';
#endif

using namespace llvm;

// Forward declaration — defined in llvm_codegen.cpp (C++ linkage)
// Extracts the module's original LLVMContext and releases module ownership from g_llvm_modules.
std::unique_ptr<LLVMContext> eshkol_extract_module_context_for_jit(LLVMModuleRef module_ref);

/**
 * @brief Reinterprets an opaque C-ABI @p module_ref back into the LLVM Module it wraps.
 */
static llvm::Module* module_from_ref(LLVMModuleRef module_ref) {
    return reinterpret_cast<llvm::Module*>(module_ref);
}

/**
 * @brief Applies the one authoritative TargetMachine configuration used by
 * both LLJIT and the persistent stdlib JIT-object cache.
 *
 * LLVM 21's AArch64-COFF Large code model emits invalid Windows unwind data:
 * the generated prologue can contain 28 bytes while its `.seh_*` directives
 * describe only 24.  LLVM's assembler correctly rejects that object, and
 * accepting it would be unsafe because Eshkol exceptions unwind through SEH.
 * Keep the SEH-correct Small model on Windows ARM64. RuntimeDyldCOFFAArch64
 * supplies absolute branch stubs for external calls, Eshkol's co-located
 * per-object arena keeps internal code/data within Small-model reach, and
 * prepare_jit_module_for_target() lowers external host data through nearby
 * COFF import-address cells. Other targets preserve the existing Large model.
 *
 * AArch64 ELF also needs function/data sections because its Large model is
 * incomplete for intra-object Branch26 calls; the same JITLink veneer handles
 * those calls.  Mach-O's complete Large model and native linker stubs remain
 * unchanged.
 */
static void configure_jit_target_machine_builder(
    llvm::orc::JITTargetMachineBuilder& builder,
    int opt_level = 0
) {
    builder.setRelocationModel(llvm::Reloc::PIC_);

    const llvm::Triple& triple = builder.getTargetTriple();
    const bool windows_aarch64_coff =
        triple.getArch() == llvm::Triple::aarch64 &&
        triple.isOSWindows() &&
        triple.getObjectFormat() == llvm::Triple::COFF;
    builder.setCodeModel(windows_aarch64_coff
                             ? llvm::CodeModel::Small
                             : llvm::CodeModel::Large);

    const bool needs_branch26_sections =
        triple.getArch() == llvm::Triple::aarch64 &&
        (triple.getObjectFormat() == llvm::Triple::COFF ||
         triple.getObjectFormat() == llvm::Triple::ELF);
    if (needs_branch26_sections) {
        builder.getOptions().FunctionSections = true;
        builder.getOptions().DataSections = true;
    }

#if LLVM_VERSION_MAJOR >= 18
    llvm::CodeGenOptLevel cg_opt = llvm::CodeGenOptLevel::None;
    if (opt_level == 1) cg_opt = llvm::CodeGenOptLevel::Less;
    else if (opt_level == 2) cg_opt = llvm::CodeGenOptLevel::Default;
    else if (opt_level >= 3) cg_opt = llvm::CodeGenOptLevel::Aggressive;
    builder.setCodeGenOptLevel(cg_opt);
#else
    llvm::CodeGenOpt::Level cg_opt = llvm::CodeGenOpt::None;
    if (opt_level == 1) cg_opt = llvm::CodeGenOpt::Less;
    else if (opt_level == 2) cg_opt = llvm::CodeGenOpt::Default;
    else if (opt_level >= 3) cg_opt = llvm::CodeGenOpt::Aggressive;
    builder.setCodeGenOptLevel(cg_opt);
#endif
}

/**
 * @brief Appends synthesized `(define prefixed-name original-name)` AST nodes for an R7RS `(prefix ...)` import clause.
 *
 * For the module at @p module_index within @p require_ast, if an import
 * prefix was specified, generates one alias definition per name in
 * @p exports (skipping any listed in that module's `except` clause) and
 * pushes them onto @p out in sorted order. No-op if @p require_ast has no
 * prefix configured for @p module_index.
 */
static void register_repl_r7rs_import_bindings(
    const eshkol_ast_t& require_ast, uint64_t module_index,
    const std::unordered_set<std::string>& exports,
    std::unordered_map<std::string, std::string>& bindings) {
    const auto& require_op = require_ast.operation.require_op;
    if (module_index >= require_op.num_modules) return;

    std::unordered_set<std::string> excepts;
    if (require_op.import_except_names &&
        require_op.num_import_except_names &&
        require_op.import_except_names[module_index]) {
        for (uint64_t i = 0; i < require_op.num_import_except_names[module_index]; i++) {
            const char* name = require_op.import_except_names[module_index][i];
            if (name) {
                excepts.insert(name);
            }
        }
    }

    std::unordered_set<std::string> selected = exports;
    if (require_op.import_only_names && require_op.num_import_only_names &&
        require_op.import_only_names[module_index]) {
        selected.clear();
        for (uint64_t i = 0; i < require_op.num_import_only_names[module_index]; ++i) {
            const char* name = require_op.import_only_names[module_index][i];
            if (name && exports.count(name)) selected.insert(name);
        }
    }
    std::vector<std::string> sorted_exports(selected.begin(), selected.end());
    std::sort(sorted_exports.begin(), sorted_exports.end());
    const std::string prefix = require_op.import_prefixes && require_op.import_prefixes[module_index]
        ? require_op.import_prefixes[module_index] : std::string();
    for (const auto& exported : sorted_exports) {
        if (excepts.count(exported) > 0) continue;
        std::string imported = exported;
        if (require_op.import_rename_from && require_op.import_rename_to &&
            require_op.num_import_renames && require_op.import_rename_from[module_index]) {
            for (uint64_t i = 0; i < require_op.num_import_renames[module_index]; ++i) {
                if (std::string(require_op.import_rename_from[module_index][i]) == exported) {
                    imported = require_op.import_rename_to[module_index][i];
                    break;
                }
            }
        }
        const std::string alias = prefix + imported;
        if (alias != exported) bindings[alias] = exported;
    }
}

static void rewrite_repl_import_bindings(
    eshkol_ast_t* ast,
    const std::unordered_map<std::string, std::string>& bindings,
    size_t depth = 0) {
    if (!ast || bindings.empty()) return;
    const size_t max_depth = eshkol_reader_max_pass_depth();
    if (max_depth > 0 && depth > max_depth) return;
    if (ast->type == ESHKOL_VAR && ast->variable.id) {
        auto it = bindings.find(ast->variable.id);
        if (it != bindings.end()) {
            ast->variable.id = eshkol_ast_string_copy(it->second);
        }
        return;
    }
    if (ast->type != ESHKOL_OP) return;
    switch (ast->operation.op) {
    case ESHKOL_DEFINE_OP: {
        auto scoped_bindings = bindings;
        const auto& def = ast->operation.define_op;
        if (def.is_function) {
            for (uint64_t i = 0; def.parameters && i < def.num_params; ++i) {
                if (def.parameters[i].type == ESHKOL_VAR &&
                    def.parameters[i].variable.id) {
                    scoped_bindings.erase(def.parameters[i].variable.id);
                }
            }
            if (def.is_variadic && def.rest_param) {
                scoped_bindings.erase(def.rest_param);
            }
        }
        rewrite_repl_import_bindings(def.value, scoped_bindings, depth + 1);
        break;
    }
    case ESHKOL_LAMBDA_OP: {
        auto scoped_bindings = bindings;
        const auto& lambda = ast->operation.lambda_op;
        for (uint64_t i = 0; i < lambda.num_params; ++i) {
            if (lambda.parameters && lambda.parameters[i].type == ESHKOL_VAR &&
                lambda.parameters[i].variable.id) {
                scoped_bindings.erase(lambda.parameters[i].variable.id);
            }
        }
        if (lambda.is_variadic && lambda.rest_param) {
            scoped_bindings.erase(lambda.rest_param);
        }
        rewrite_repl_import_bindings(lambda.body, scoped_bindings, depth + 1);
        break;
    }
    case ESHKOL_LET_OP:
    case ESHKOL_LET_STAR_OP:
    case ESHKOL_LETREC_OP:
    case ESHKOL_LETREC_STAR_OP: {
        const auto& let = ast->operation.let_op;
        auto body_bindings = bindings;
        auto erase_binding_name = [&](auto& scoped, const eshkol_ast_t& binding) {
            if (binding.type == ESHKOL_CONS && binding.cons_cell.car &&
                binding.cons_cell.car->type == ESHKOL_VAR &&
                binding.cons_cell.car->variable.id) {
                scoped.erase(binding.cons_cell.car->variable.id);
            }
        };

        if (ast->operation.op == ESHKOL_LETREC_OP ||
            ast->operation.op == ESHKOL_LETREC_STAR_OP) {
            for (uint64_t i = 0; i < let.num_bindings; ++i) {
                erase_binding_name(body_bindings, let.bindings[i]);
            }
            for (uint64_t i = 0; i < let.num_bindings; ++i) {
                eshkol_ast_t& binding = let.bindings[i];
                if (binding.type == ESHKOL_CONS && binding.cons_cell.cdr) {
                    rewrite_repl_import_bindings(binding.cons_cell.cdr,
                                                 body_bindings, depth + 1);
                } else {
                    rewrite_repl_import_bindings(&binding, body_bindings, depth + 1);
                }
            }
        } else if (ast->operation.op == ESHKOL_LET_STAR_OP) {
            auto initializer_bindings = bindings;
            for (uint64_t i = 0; i < let.num_bindings; ++i) {
                eshkol_ast_t& binding = let.bindings[i];
                if (binding.type == ESHKOL_CONS && binding.cons_cell.cdr) {
                    rewrite_repl_import_bindings(binding.cons_cell.cdr,
                                                 initializer_bindings, depth + 1);
                } else {
                    rewrite_repl_import_bindings(&binding,
                                                 initializer_bindings, depth + 1);
                }
                erase_binding_name(initializer_bindings, binding);
            }
            body_bindings = std::move(initializer_bindings);
        } else {
            // Ordinary and named LET initializers are outside the new scope.
            for (uint64_t i = 0; i < let.num_bindings; ++i) {
                eshkol_ast_t& binding = let.bindings[i];
                if (binding.type == ESHKOL_CONS && binding.cons_cell.cdr) {
                    rewrite_repl_import_bindings(binding.cons_cell.cdr,
                                                 bindings, depth + 1);
                } else {
                    rewrite_repl_import_bindings(&binding, bindings, depth + 1);
                }
                erase_binding_name(body_bindings, binding);
            }
        }
        if (let.name) body_bindings.erase(let.name);
        rewrite_repl_import_bindings(let.body, body_bindings, depth + 1);
        break;
    }
    case ESHKOL_SEQUENCE_OP:
    case ESHKOL_AND_OP:
    case ESHKOL_OR_OP:
        for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; ++i)
            rewrite_repl_import_bindings(&ast->operation.sequence_op.expressions[i], bindings, depth + 1);
        break;
    case ESHKOL_SET_OP:
        if (ast->operation.set_op.name) {
            auto it = bindings.find(ast->operation.set_op.name);
            if (it != bindings.end()) {
                ast->operation.set_op.name = eshkol_ast_string_copy(it->second);
            }
        }
        rewrite_repl_import_bindings(ast->operation.set_op.value, bindings, depth + 1);
        break;
    case ESHKOL_CALL_OP:
    case ESHKOL_IF_OP:
    case ESHKOL_WHEN_OP:
    case ESHKOL_UNLESS_OP:
        rewrite_repl_import_bindings(ast->operation.call_op.func, bindings, depth + 1);
        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; ++i)
            rewrite_repl_import_bindings(&ast->operation.call_op.variables[i], bindings, depth + 1);
        break;
    default:
        break;
    }
}

// ===== EXTERN DECLARATIONS FOR RUNTIME SYMBOLS =====
// These are defined in runtime.cpp with extern "C" linkage
extern "C" {
    void eshkol_type_error(const char* proc_name, const char* expected_type);
    void eshkol_type_error_with_value(const char* proc_name, const char* expected_type,
                                       const char* actual_type);
    void eshkol_set_error_location(const char* file, uint32_t line, uint32_t column);
    void eshkol_shape_error(const char* proc_name,
                            const int64_t* a_dims, int64_t a_ndim,
                            const int64_t* b_dims, int64_t b_ndim);
    void eshkol_ffi_pointer_arg_type_error(const char* extern_name,
                                           const char* real_symbol,
                                           int32_t arg_position,
                                           const char* declared_type,
                                           uint8_t observed_type,
                                           uint64_t observed_bits);
    int64_t eshkol_shapes_equal(const int64_t* shape_a, const int64_t* shape_b, int64_t rank);
    void eshkol_batch_matmul_f64(const double* a, const double* b, double* c,
                                  int64_t batch, int64_t M, int64_t K, int64_t N);
    int64_t eshkol_broadcast_elementwise_f64(
        int64_t op, const double* a_data, const int64_t* a_shape, int64_t a_rank,
        const double* b_data, const int64_t* b_shape, int64_t b_rank,
        double* out_data, int64_t* out_dims,
        int64_t* out_ndim, int64_t* out_total);
    int64_t eshkol_check_recursion_depth(void);
    void eshkol_decrement_recursion_depth(void);
    int64_t eshkol_utf8_strlen(const char* s);
    int64_t eshkol_utf8_byte_offset(const char* s, int64_t index);
    int32_t eshkol_utf8_copy_bang(char* to, int64_t at, const char* from,
                                  int64_t start, int32_t has_end, int64_t end);
    int64_t eshkol_string_byte_length(const char* s);
    int64_t eshkol_utf8_ref(const char* s, int64_t k);
    void* eshkol_runtime_string_to_list(void* arena, const char* s);
    char* eshkol_utf8_substring(const char* s, int64_t start, int64_t end, void* arena);
    int32_t eshkol_utf8_is_valid(const uint8_t* bytes, int64_t len);
    int64_t eshkol_unwrap_list_index(const eshkol_tagged_value_t* tv);
    int64_t eshkol_tensor_linear_from_index_arg(const eshkol_tagged_value_t* tv,
                                                const int64_t* dims, int64_t ndim);
    int64_t eshkol_tensor_slice_offset_from_index_arg(const eshkol_tagged_value_t* tv,
                                                     const int64_t* dims, int64_t ndim);
    int64_t eshkol_tensor_index_arg_count(const eshkol_tagged_value_t* tv);
    int64_t eshkol_vref_unwrap_index(const eshkol_tagged_value_t* vec_tv,
                                     const eshkol_tagged_value_t* idx_tv);
    void eshkol_tensor_rect_fill(const eshkol_tagged_value_t* t_tv,
                                 int64_t row0, int64_t col0,
                                 int64_t row1, int64_t col1,
                                 const double* channels, int64_t num_channels);
    void eshkol_tensor_disk_fill(const eshkol_tagged_value_t* t_tv,
                                 int64_t cy, int64_t cx, int64_t radius,
                                 const double* channels, int64_t num_channels);
    void* eshkol_repl_forward_ref_stub_addr(void);
    int64_t eshkol_repl_variadic_fixed_params(const char* name);
#ifdef _WIN32
    double drand48(void);
#ifndef __MINGW32__
    int clock_gettime(int clock_id, void* ts_raw);
#endif
#endif
}

// ===== PARALLEL EXECUTION RUNTIME (parallel_codegen.cpp) =====
// eshkol_tagged_value_t and arena_t are already declared via eshkol.h included above
extern "C" {
    void eshkol_parallel_map(eshkol_tagged_value_t fn,
                              eshkol_tagged_value_t list,
                              arena_t* arena,
                              eshkol_tagged_value_t* out_result);
    void eshkol_parallel_fold(eshkol_tagged_value_t fn,
                               eshkol_tagged_value_t init,
                               eshkol_tagged_value_t list,
                               arena_t* arena,
                               eshkol_tagged_value_t* out_result);
    void eshkol_parallel_filter(eshkol_tagged_value_t pred,
                                 eshkol_tagged_value_t list,
                                 arena_t* arena,
                                 eshkol_tagged_value_t* out_result);
    void eshkol_parallel_for_each(eshkol_tagged_value_t fn,
                                   eshkol_tagged_value_t list,
                                   arena_t* arena);
    int64_t eshkol_thread_pool_num_threads(void);
    void eshkol_thread_pool_print_stats(void);

    // Worker registration function (called by LLVM-generated module initializer)
    void __eshkol_register_parallel_workers(void* map_worker, void* fold_worker,
                                            void* filter_worker, void* unary_dispatcher,
                                            void* binary_dispatcher);
    bool eshkol_parallel_workers_registered(void);

#if !defined(_WIN32)
#if defined(__APPLE__)
#define ESHKOL_OPTIONAL_AGENT_FFI __attribute__((weak_import))
#else
#define ESHKOL_OPTIONAL_AGENT_FFI __attribute__((weak))
#endif

    int eshkol_term_init(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_shutdown(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_raw_mode(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_cooked_mode(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_width(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_height(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_resized(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_read_key(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_read_key_timeout(int timeout_ms) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_clear(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_move_to(int row, int col) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_cursor_row(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_cursor_col(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_show_cursor(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_hide_cursor(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_write(const char* str) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_flush(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_set_title(const char* title) ESHKOL_OPTIONAL_AGENT_FFI;

    int eshkol_hmac_sha256(const char* key, size_t key_len, const char* data,
                           size_t data_len, char* out_hex, size_t out_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sha256(const char* data, size_t data_len, char* out_hex,
                      size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_random_bytes(char* buf, size_t len) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_random_hex(char* buf, size_t hex_len) ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_regex_compile(const char* pattern, int flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match(int64_t handle, const char* subject, char* out,
                           size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_all(int64_t handle, const char* subject, char* out,
                               size_t out_size, int include_groups)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_replace(int64_t handle, const char* subject,
                             const char* replacement, char* out,
                             size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_regex_free(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_groups(int64_t handle, const char* subject,
                                  char* out, size_t out_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_groups_count(int64_t handle, const char* subject)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_named_group_number(int64_t handle, const char* name)
        ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_sqlite_open(const char* path) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_sqlite_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_exec(int64_t handle, const char* sql)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_prepare(int64_t db_handle, const char* sql)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_step(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_reset(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_sqlite_finalize(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_text(int64_t stmt_handle, int index,
                                const char* text) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_int(int64_t stmt_handle, int index, int64_t value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_double(int64_t stmt_handle, int index, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_null(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_text(int64_t stmt_handle, int index, char* out,
                                  int64_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_column_int(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_sqlite_column_double(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_count(int64_t stmt_handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_name(int64_t stmt_handle, int index, char* out,
                                  int64_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_type(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_last_error(int64_t db_handle, char* out,
                                 size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_last_insert_rowid(int64_t db_handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_changes(int64_t db_handle) ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab quantum state-vector core (agent.quantum, Stage S1). Weak like
    // the rest of this table: only defined when the build was configured
    // with -DESHKOL_QUANTUM_ENABLED=ON and Moonlab linked successfully
    // (see CMakeLists.txt's Agent FFI block and
    // docs/design/MOONLAB_INTEGRATION.md). Symbol names verified against
    // lib/agent/c/agent_quantum.c.
    int64_t eshkol_quantum_state_create(int32_t num_qubits) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_quantum_state_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_num_qubits(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_hadamard(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_x(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_y(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_z(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_cnot(int64_t handle, int32_t control, int32_t target)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_rx(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_ry(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_rz(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_measure(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_quantum_expectation_z(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_quantum_bell_chsh(int32_t num_trials) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_last_error(char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab VQE (agent.quantum, Stage S2).  The C shim owns all Moonlab
    // structs behind integer handles; see lib/agent/c/agent_quantum.c.
    int64_t eshkol_vqe_make_h2_hamiltonian(double bond_distance)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_make_lih_hamiltonian(double bond_distance)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_make_h2o_hamiltonian(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_vqe_hamiltonian_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_hamiltonian_exact_ground_energy(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_optimize(int64_t handle, int32_t iterations)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_energy_from_tagged(int64_t handle, const void* params)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_qexpect_create(int32_t num_qubits) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_qexpect_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_qexpect_add_gate(int64_t handle, int32_t kind, int32_t q0, int32_t q1,
                                    int32_t param, double coef) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_qexpect_add_term(int64_t handle, double coef, const char* paulis)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_qexpect_parameter_count(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepare(int64_t handle, const void* params)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_ad_prepared_energy(const void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepared_inputs(void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_ad_prepared_input_count(const void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepared_vjp(void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_gradient_context_create(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_vqe_gradient_context_destroy(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_gradient_parameter_count(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_vqe_gradient_set_parameter(int64_t handle, int32_t index,
                                               double value) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_vqe_gradient_compute(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_gradient_get(int64_t handle, int32_t index)
        ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab ML-KEM (agent.pqc, Stage S4).  Bytevectors are passed as their
    // arena payload pointers; agent_pqc.c validates their subtype and exact
    // FIPS 203 length before calling Moonlab.
    int32_t eshkol_mlkem_keygen(int32_t level, void* public_key,
                                void* secret_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_encaps(int32_t level, void* ciphertext,
                                void* shared_secret,
                                const void* public_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_decaps(int32_t level, void* shared_secret,
                                const void* ciphertext,
                                const void* secret_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_last_error(char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_nist_kat(int32_t level) ESHKOL_OPTIONAL_AGENT_FFI;

    void* qllm_process_spawn(const char* command, const char* cwd_arg,
                             const char* env_arg, int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_shell(const char* command, const char* cwd_arg,
                                   int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_argv(const char* tab_packed_argv,
                                  const char* cwd_arg)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_argv_flags(const char* tab_packed_argv,
                                        const char* cwd_arg, int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_write_stdin(void* proc, const char* data, int64_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_close_stdin(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_read_stdout(void* proc, char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_read_stderr(void* proc, char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    char* qllm_process_read_all_stdout(void* proc, int64_t max_size,
                                       int64_t* out_len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    char* qllm_process_read_all_stderr(void* proc, int64_t max_size,
                                       int64_t* out_len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_wait(void* proc, int32_t timeout_ms)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_running(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_exit_code(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_kill(void* proc, int32_t signal) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_destroy(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_free_buffer(char* buf) ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_process_stream_open(int64_t, const char*, const char*, const char*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_process_stream_read_bytevector(int64_t, int32_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_poll(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_exit_code(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_cancel(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_close(int64_t, int32_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_process_cleanup_next(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_status(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_drain(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_consume(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_runtime_shutdown(void) ESHKOL_OPTIONAL_AGENT_FFI;

    /* Optional Unix-domain stream socket bridge, implemented by the native
     * agent FFI socket and bytevector bindings. */
    int64_t eshkol_unix_stream_socket_listen(int64_t, const char*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_accept(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_connect_begin(int64_t, const char*, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_connect_finish(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_read_bytevector(int64_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_write_bytevector(int64_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_poll(int64_t, int32_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cancel(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_close(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_close_request(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_cleanup_result_packed(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_retry(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_release(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_detach(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_cleanup_ticket(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_last_os_error(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_last_path_error(void) ESHKOL_OPTIONAL_AGENT_FFI;

    void* qllm_ffi_linear_create(int64_t in_dim, int64_t out_dim)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_ffi_linear_destroy(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_weight(void* handle, int64_t out, int64_t in,
                                       double value) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_get_weight(void* handle, int64_t out, int64_t in)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_input(void* handle, int64_t in, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_target(void* handle, int64_t out, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_forward(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_pred(void* handle, int64_t out) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_loss(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_backward(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_grad(void* handle, int64_t out, int64_t in)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_sgd_step(void* handle, double lr)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_train_step(void* handle, double lr)
        ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_http_server_create(int32_t port) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_server_port(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_server_accept(int64_t handle, char* buf, int32_t buf_size,
                                       int32_t timeout_ms) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_http_server_respond(int64_t handle, int32_t status,
                                     const char* content_type, const char* body)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_http_server_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    struct HttpSseStream;
    HttpSseStream* eshkol_http_sse_scope_begin(int64_t, int64_t, int64_t)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_scope_id(const HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_sse_scope_close(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_scope_cleanup_ticket(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_send(HttpSseStream*, const char*, const char*, const char*)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_send_bytes(HttpSseStream*, const char*, int64_t,
                                         const char*, int64_t, const char*, int64_t)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_finish(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_progress(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_stream_deadline(const HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_socket_connect(const char* path) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_ws_wrap_fd(int32_t fd) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_send_text(int64_t handle, const char* data, int32_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_send_binary(int64_t handle, const char* data, int32_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_receive(int64_t handle, char* buf, int32_t buf_size,
                               int32_t* frame_type, int32_t timeout_ms)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_ws_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;

    // ── Bulk agent FFI symbols (compression, concurrency, kb-io, platform,
    // poll, signal, tensor-io, treesitter, watch, yoga).  Declared with
    // void* / void(void) signatures because the JIT only needs the address
    // — actual call types come from each user `(extern …)` declaration.
    // We use opaque `void` parameters so the linker pulls the symbol from
    // libeshkol-agent-ffi.a without dragging in C++ type cruft here.
    #define ESHKOL_AGENT_FFI_SYMBOL(name) void name() ESHKOL_OPTIONAL_AGENT_FFI;
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_compression_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_deflate)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_inflate_data)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_gzip)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_gunzip)

    // (agent_concurrency.c — intentionally omitted; collides with core.threads.)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_save_json)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_load_json)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_count)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_clear)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_add)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_field)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_value)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_has_value)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkdir_recursive)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_rmdir_recursive)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_directory_walk)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_copy)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_chmod)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields_v2)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_lock)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_unlock)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_mmap)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_munmap)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mmap_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mmap_length)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_symlink_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_symlink_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_realpath_resolve)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_glob_match)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_glob_expand)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_temp_directory)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkstemp_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkdtemp_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_executable_exists)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_executable_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_home_directory)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_hostname)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_username)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_os_type)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_os_arch)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_getpid_val)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_pid)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_stdout_fd)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_stderr_fd)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_kill_tree)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_current_time_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_monotonic_time_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_sleep_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_format_iso8601)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_parse_iso8601)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_format_relative)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_local_timezone_offset)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_uuid_v4)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_base64url_encode)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_base64url_decode)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_constant_time_equal)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_sha256_file)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_shell_quote)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_shell_split)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_string_display_width)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_string_truncate_display)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_eprint)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_poll)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_poll_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_set_nonblocking)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_set_blocking)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_read_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_write_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_make_pipe)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_close)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_next)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_eof)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_buffered)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_handler_install)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_handler_reset)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_ignore)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_check)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_total_count)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_atexit_init)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_save)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_load)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_file_info)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_free_loaded)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parser_new)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parser_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parse)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_root)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_sexp)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_node_text)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_node_children)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_new)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_matches)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_start)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_stop)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_poll)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_int)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_float)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_add_child)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_calculate)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_get_computed)

    #undef ESHKOL_AGENT_FFI_SYMBOL

#undef ESHKOL_OPTIONAL_AGENT_FFI
#endif
}

// Track already-loaded modules to prevent circular imports
static std::set<std::string> loaded_modules;
using namespace llvm::orc;

namespace eshkol {

#if defined(__unix__) || defined(__APPLE__)
// This translation-unit-local object identifies the exact image containing
// the JIT resolver, even when an embedding host exports an identically named
// runtime global that could interpose `__repl_shared_arena`.
static const unsigned char repl_runtime_image_anchor = 0xE5;

/**
 * Return a handle to the image that owns the REPL runtime anchor, if that
 * image is already loaded as a dynamic library. In Python, the extension is
 * commonly loaded RTLD_LOCAL, so ORC's current-process search cannot see its
 * exported runtime symbols. Keep this lookup scoped to the owning image.
 *
 * The permanent handle is initialized once per image, rather than once per
 * ReplJITContext, so repeated contexts do not accumulate dlopen references.
 * Executables are not necessarily dlopen-able; failure is expected there and
 * leaves the existing current-process resolver as the fallback.
 */
static sys::DynamicLibrary get_repl_runtime_image_library() {
    static sys::DynamicLibrary library = [] {
        Dl_info image{};
        if (dladdr(static_cast<const void*>(&repl_runtime_image_anchor), &image) == 0 ||
            !image.dli_fname || !*image.dli_fname) {
            return sys::DynamicLibrary();
        }

        int flags = RTLD_LAZY | RTLD_LOCAL;
#ifdef RTLD_NOLOAD
        // The extension is already executing this code. Avoid loading a
        // second image if its loader path cannot be matched exactly.
        flags |= RTLD_NOLOAD;
#endif
        // Do not let a previous loader error affect diagnostics, and consume
        // the expected failure for non-dlopen-able executable images.
        (void)dlerror();
        void* handle = dlopen(image.dli_fname, flags);
        if (!handle) {
            (void)dlerror();
            return sys::DynamicLibrary();
        }

        std::string error;
        auto loaded = sys::DynamicLibrary::addPermanentLibrary(handle, &error);
        if (!loaded.isValid()) {
            dlclose(handle);
            return sys::DynamicLibrary();
        }
        return loaded;
    }();
    return library;
}
#endif

// Forward declarations for static helper functions
static std::vector<eshkol_ast_t> parseAllAstsFromString(const std::string& content);
// base_dir defaults to the directory of the file currently being compiled —
// NOT to the process's working directory. The old `= "."` default was the
// whole of the JIT/AOT divergence: every call site took it, so the in-process
// JIT never knew which file was doing the require/import/load.
static std::string resolveModulePath(const std::string& module_name,
                                     const std::string& base_dir =
                                         platform::current_requiring_directory());

/**
 * Scoped parser/codegen provenance for nested module loads.
 *
 * Requiring a module can recursively require another module. A one-way
 * eshkol_set_source_context() call would leave the caller attributed to the
 * last dependency compiled, so preserve and restore all active source text.
 *
 * The same scope also establishes the requiring file for module resolution:
 * "these forms came from this file" is one fact, and answering it in two
 * places is exactly how the two lanes drifted apart. Every site that
 * attributes source text therefore also roots the search path, and no site
 * can do one without the other.
 */
/** True when the ambient source context is not @p expected (a display path). */
static bool source_path_context_differs(const char* expected) {
    const char* actual = eshkol_get_source_context_path();
    return !actual || std::strcmp(actual, expected) != 0;
}

class ScopedSourceContext {
public:
    ScopedSourceContext(const std::string& path, const std::string& text)
        : previous_path_(eshkol_get_source_context_path())
        , previous_text_(eshkol_get_source_context_text())
        , previous_parse_path_(eshkol_get_parse_source_context())
        , requiring_file_(path)
    {
        eshkol_set_source_context(path.c_str(), text.c_str());
    }

    ~ScopedSourceContext() {
        eshkol_set_source_context(previous_path_.c_str(), previous_text_.c_str());
        eshkol_set_parse_source_context(previous_parse_path_.c_str());
    }

    ScopedSourceContext(const ScopedSourceContext&) = delete;
    ScopedSourceContext& operator=(const ScopedSourceContext&) = delete;

private:
    std::string previous_path_;
    std::string previous_text_;
    std::string previous_parse_path_;
    platform::ScopedRequiringFile requiring_file_;
};

/**
 * @brief Constructs an empty REPL JIT context and enables REPL-mode codegen immediately.
 *
 * The LLJIT instance itself is not created here; call initializeJIT() before
 * compiling or executing any forms. Enabling REPL mode up front ensures
 * modules compiled prior to LLJIT startup still emit shared runtime globals
 * as extern declarations instead of local definitions.
 */
ReplJITContext::ReplJITContext()
    : jit_(nullptr)
    , eval_counter_(0)
    , shared_arena_(nullptr)
{
    // Enable REPL-mode codegen immediately so modules compiled before LLJIT
    // startup still emit shared runtime globals as extern declarations.
    eshkol_repl_enable();
}

/**
 * @brief Destroys the REPL JIT context, freeing forward-reference pointer slots allocated during evaluation.
 *
 * The underlying LLJIT instance's own destructor handles teardown of
 * compiled modules and JIT dylibs.
 */
ReplJITContext::~ReplJITContext() {
    // NOTE: do NOT reset jit_ here. Tearing the LLJIT down inside this body
    // (rather than leaving it to the member destruction that runs after it)
    // looks safer — both maps below hold addresses ORC was given as absolute
    // symbols — but it aborts the process: `-e` and `-r` end with
    // "libc++abi: terminating due to uncaught exception of type
    // std::__1::system_error: recursive_mutex lock failed: Invalid argument",
    // AFTER printing the program's correct answer, because the driver has
    // already run eshkol_runtime_shutdown() by the time this destructor is
    // reached and ORC's session teardown then locks a mutex that is gone.
    // Freeing the raw storage below without touching jit_ is what the
    // pre-existing forward_ref_slots_ cleanup already did, and is safe for
    // the same reason: no JIT-compiled code runs during teardown, so nothing
    // dereferences these addresses after this point.

    // Free all forward-reference pointer slots allocated with 'new void*'
    for (auto& [name, ptr_slot] : forward_ref_slots_) {
        delete ptr_slot;
    }
    forward_ref_slots_.clear();

    // Free the per-variable REPL storage slots. addModule() allocates one
    // 16-byte aligned tagged_value slot the first time a top-level variable
    // is defined (posix_memalign / _aligned_malloc) and registers its address
    // as an absolute JIT symbol so every later module's loads and stores hit
    // the same address. The map holds them as raw `void*`, so destroying the
    // map dropped the pointers without freeing them: one 16-byte leak per
    // distinct top-level variable, for the lifetime of the process. Its
    // sibling map above was already freed here; this one was simply missed.
    // Measured before the fix: 352 bytes in 22 objects on the v1.2 edge-case
    // suite alone, and it grows with the number of distinct variables a
    // session defines, so a long REPL session never gave any of it back.
    //
    // The free MUST match the allocator: _aligned_malloc memory is invalid to
    // pass to free() on Windows.
    for (auto& [var_name, storage] : repl_var_storage_) {
        if (!storage) continue;
#ifdef _WIN32
        _aligned_free(storage);
#else
        std::free(storage);
#endif
    }
    repl_var_storage_.clear();
}

/**
 * @brief Creates and configures the LLJIT instance used to compile and run REPL forms.
 *
 * Initializes all LLVM targets, loads the current process's symbols into the
 * dynamic-library search path, and builds a JITTargetMachineBuilder from the
 * detected host CPU/features so the JIT's code generation matches the
 * precompiled stdlib.o exactly: PIC relocation, a platform-correct code model
 * (Small on Windows ARM64 because LLVM's AArch64-COFF Large model emits invalid
 * SEH, Large elsewhere), and -O0 codegen (matching stdlib.o's ABI for tagged-
 * value struct arguments). Also installs the AArch64 Branch26
 * range-extension JITLink plugin when applicable, installs an error reporter
 * that filters out benign "became defunct" teardown errors, registers the
 * runtime's manually-exported symbols (registerRuntimeSymbols()), and binds
 * shared_arena_ to the process-global arena. Must be called once before any
 * form is compiled or executed. Exits the process on unrecoverable LLJIT
 * creation failures.
 */
void ReplJITContext::initializeJIT() {
    // Match the batch compiler's target initialization so the Windows LLVM SDK
    // exposes registered targets to LLJIT before host detection runs.
    InitializeAllTargetInfos();
    InitializeAllTargets();
    InitializeAllTargetMCs();
    InitializeAllAsmParsers();
    InitializeAllAsmPrinters();

    // Load symbols from current process (includes eshkol-static runtime)
    // This makes arena_*, printf, malloc, etc. available to JIT code
    sys::DynamicLibrary::LoadLibraryPermanently(nullptr);

    // CRITICAL: Build a JITTargetMachineBuilder with the ACTUAL host CPU and features.
    // Without this, LLJIT's ConcurrentIRCompiler uses a default TM that may scalarize
    // struct arguments differently from stdlib.o's TM, breaking 3+ arg function calls.
    auto jtmb = orc::JITTargetMachineBuilder::detectHost();
    if (!jtmb) {
        std::cerr << "Failed to detect host for JIT: " << toString(jtmb.takeError()) << std::endl;
        std::exit(1);
    }
    // Keep LLJIT and the persistent stdlib object cache on the exact same
    // relocation/code-model/section/optimization contract. In particular,
    // Windows ARM64 must never use LLVM's invalid AArch64-COFF Large model.
    configure_jit_target_machine_builder(*jtmb, eshkol_get_optimization_level());

    // Create LLJIT instance with explicit host-matched TM.
    //
    // setNumCompileThreads(N): with N=1 the ORC compile pool serialises
    // every IR materialisation, so parallel-map workers that lazy-trigger
    // any new symbol lookup queue behind that single compile thread.
    // Profiler trace on a 24-core M2 Max showed 100% of worker time inside
    // `MaterializationTask::run → CloneFunctionInto`, with 8 parallel
    // tasks delivering 1.02× speedup vs sequential map.
    //
    // ESHKOL_JIT_COMPILE_THREADS overrides at runtime; defaults to
    // hardware_concurrency() / 2 (capped to ≥1, ≤16). Larger values
    // reduce contention proportionally but add memory pressure (each
    // compile thread holds its own LLVMContext + cloned module).
    unsigned compile_threads = std::thread::hardware_concurrency();
    if (compile_threads == 0) compile_threads = 4;
    compile_threads = std::max(1u, compile_threads / 2);
    if (compile_threads > 16) compile_threads = 16;
    if (const char* env = std::getenv("ESHKOL_JIT_COMPILE_THREADS")) {
        long v = std::strtol(env, nullptr, 10);
        if (v > 0 && v <= 64) compile_threads = static_cast<unsigned>(v);
    }
    const bool windows_aarch64_coff =
        eshkol::is_windows_aarch64_coff(jtmb->getTargetTriple());
    const bool windows_x64_coff =
        jtmb->getTargetTriple().isOSWindows() &&
        jtmb->getTargetTriple().getArch() == Triple::x86_64 &&
        jtmb->getTargetTriple().getObjectFormat() == Triple::COFF;
    LLJITBuilder jit_builder;
    jit_builder
        .setJITTargetMachineBuilder(std::move(*jtmb))
        .setNumCompileThreads(compile_threads);

    if (windows_aarch64_coff || windows_x64_coff) {
        // LLVM 21 selects RuntimeDyld rather than JITLink for AArch64 COFF.
        // Its default SectionMemoryManager uses three independent OS mapping
        // pools, so Small-model PAGEBASE/PAGEOFFSET relocations between JIT-
        // owned code and data can truncate when ASLR places those pools more
        // than 4 GiB apart. Reserve all sections for each object in one bounded
        // arena while retaining LLJIT's normal COFF symbol-claiming behavior.
        // On x64 the normal section allocation is retained, but .pdata must
        // be registered with Windows: LLVM's default __register_frame hook
        // does not make COFF frames visible to the native SEH unwinder.
        auto make_windows_rtdyld_layer =
            [windows_x64_coff](orc::ExecutionSession& execution_session)
                -> Expected<std::unique_ptr<orc::ObjectLayer>> {
                auto layer =
                    std::make_unique<orc::RTDyldObjectLinkingLayer>(
                        execution_session,
                        [windows_x64_coff](const MemoryBuffer&)
                            -> std::unique_ptr<RuntimeDyld::MemoryManager> {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
                            if (windows_x64_coff) {
                                return std::make_unique<
                                    eshkol::WindowsX64SectionMemoryManager>();
                            }
#else
                            (void)windows_x64_coff;
#endif
                            return std::make_unique<
                                eshkol::CoLocatedSectionMemoryManager>();
                        });
                layer->setOverrideObjectFlagsWithResponsibilityFlags(true);
                layer->setAutoClaimResponsibilityForObjectSymbols(true);
                std::unique_ptr<orc::ObjectLayer> object_layer =
                    std::move(layer);
                return std::move(object_layer);
            };
#if LLVM_VERSION_MAJOR >= 23
        // LLVM 23 widened LLJITBuilderState::ObjectLinkingLayerCreator to
        //   Expected<std::unique_ptr<ObjectLayer>>(ExecutionSession &,
        //                                          jitlink::JITLinkMemoryManager &)
        // so that a creator building a JITLink-backed ObjectLinkingLayer can
        // share the memory manager LLJIT already owns instead of making its
        // own.  This layer is RTDyld-backed, not JITLink-backed: it takes a
        // RuntimeDyld::MemoryManager factory, a different and incompatible
        // manager interface, and deliberately supplies the platform's native
        // RuntimeDyld memory manager above.
        // The JITLink manager therefore has nothing to bind to here and is
        // intentionally unused; it stays owned by LLJIT, so nothing leaks and
        // no second manager of the same kind is constructed.
        jit_builder.setObjectLinkingLayerCreator(
            [make_windows_rtdyld_layer](
                orc::ExecutionSession& execution_session,
                jitlink::JITLinkMemoryManager& /*unused: RTDyld layer*/)
                -> Expected<std::unique_ptr<orc::ObjectLayer>> {
                return make_windows_rtdyld_layer(execution_session);
            });
#else
        jit_builder.setObjectLinkingLayerCreator(make_windows_rtdyld_layer);
#endif
    }

    auto jit_or_err = jit_builder.create();

    if (!jit_or_err) {
        auto err = jit_or_err.takeError();
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Failed to create LLJIT: " << err_msg << std::endl;
        std::exit(1);
    }

    jit_ = std::move(*jit_or_err);

    // AArch64 Branch26 range-extension for JITLink-backed object formats.
    // LLVM 21 uses RuntimeDyld for AArch64 COFF, so Windows instead relies on
    // RuntimeDyld's external stubs plus the bounded co-located arena above.
    // Where JITLink is active, this plugin veneers every Branch26 edge through
    // an inline absolute-jump stub placed in the caller's own section.
    if (auto *OLL = llvm::dyn_cast<llvm::orc::ObjectLinkingLayer>(
            &jit_->getObjLinkingLayer())) {
        OLL->addPlugin(std::make_shared<eshkol::Branch26RangeExtensionPlugin>());
    }

    // Install a custom error reporter that suppresses "became defunct" messages.
    // These fire during JIT teardown when a resource tracker is invalidated while
    // modules are still registered — the computation already completed successfully,
    // so this is a harmless cleanup-ordering artifact, not a real error.
    jit_->getExecutionSession().setErrorReporter([](Error Err) {
        handleAllErrors(std::move(Err), [](ErrorInfoBase& EIB) {
            if (EIB.message().find("became defunct") == std::string::npos) {
                std::cerr << "JIT session error: " << EIB.message() << "\n";
            }
        });
    });

    // Enable REPL mode in the compiler for cross-evaluation symbol persistence
    eshkol_repl_enable();

    // Add symbol resolvers. A Python extension is commonly dlopen'ed
    // RTLD_LOCAL, so its exported eshkol-static runtime symbols are not in
    // RTLD_DEFAULT even though they are present in the extension's dynsym.
    // Search the image containing the runtime first, by its own loader handle,
    // without promoting it into process-global scope. Ordinary executables
    // cannot always be dlopen'ed; in that case the existing process resolver
    // below continues to serve their exported host symbols.
    auto& main_dylib = jit_->getMainJITDylib();
#if defined(__unix__) || defined(__APPLE__)
    auto runtime_image = get_repl_runtime_image_library();
    if (runtime_image.isValid()) {
        main_dylib.addGenerator(
            std::make_unique<orc::DynamicLibrarySearchGenerator>(
                runtime_image, jit_->getDataLayout().getGlobalPrefix()));
    }
#endif

    auto generator = orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
        jit_->getDataLayout().getGlobalPrefix());

    if (!generator) {
        auto err = generator.takeError();
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Failed to create symbol generator: " << err_msg << std::endl;
        std::exit(1);
    }

    main_dylib.addGenerator(std::move(*generator));

    // Manually register runtime symbols (arena functions, etc.)
    // This is needed because macOS doesn't export symbols from static libraries
    registerRuntimeSymbols();

    // Use the runtime global arena for REPL allocations so precompiled stdlib.o
    // and JIT-generated REPL modules allocate into the same live arena.
    shared_arena_ = get_global_arena();
    __repl_shared_arena.store(static_cast<arena_t*>(shared_arena_));

    // REPL JIT initialized silently
}

// REMOVED: Failed IR manipulation approach - now using AST-level wrapping instead
// void ReplJITContext::modifyToDisplayResult(Module* module, Function* func) { ... }

/**
 * @brief Manually registers every eshkol-static runtime function/global the JIT needs, since dlsym-based discovery is unreliable on some platforms.
 *
 * Builds an orc::SymbolMap of process-local addresses (arena allocation,
 * exception handling, platform runtime exports, optional agent-FFI hooks,
 * type-error reporting, automatic differentiation, closure/tensor/hash-table/
 * region/ref-counted memory management, BLAS acceleration, bignum/rational
 * numerics, global data symbols, and the parallel-execution runtime) using
 * the ADD_SYMBOL / ADD_DATA_SYMBOL / ADD_TLS_SYMBOL helper macros, then
 * defines them all in the JIT's main JITDylib via orc::absoluteSymbols().
 * This is required because macOS does not export symbols from statically
 * linked libraries through the normal dynamic-library search path, so
 * DynamicLibrarySearchGenerator alone cannot resolve them. Exits the process
 * if defining the symbols in the dylib fails.
 */
void ReplJITContext::registerRuntimeSymbols() {
    // Build a symbol map with addresses of runtime functions
    // These are all from eshkol-static which is statically linked
    orc::SymbolMap symbols;
    auto& ES = jit_->getExecutionSession();
    auto& DL = jit_->getDataLayout();

    // Helper macro to add a callable symbol
    #define ADD_SYMBOL(name) \
        symbols[ES.intern(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Callable | JITSymbolFlags::Exported \
        }

#if !defined(_WIN32)
    #define ADD_OPTIONAL_AGENT_FFI_SYMBOL(name) \
        do { \
            if (reinterpret_cast<void*>(&name) != nullptr) { \
                symbols[ES.intern(#name)] = { \
                    orc::ExecutorAddr::fromPtr((void*)&name), \
                    JITSymbolFlags::Callable | JITSymbolFlags::Exported \
                }; \
            } \
        } while (0)
#endif

    // Helper macro to add a data symbol (global variable)
    // NOTE: Regular (non-TLS) globals are found by DynamicLibrarySearchGenerator via dlsym,
    // so the unmangled ES.intern name works (the generator handles the mangling internally).
    #define ADD_DATA_SYMBOL(name) \
        symbols[ES.intern(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Exported \
        }

    // Helper macro for thread_local data symbols.
    // DynamicLibrarySearchGenerator cannot find TLS symbols via dlsym, so we MUST register
    // them here with the MANGLED name (MangleAndInterner adds the platform prefix, e.g. '_'
    // on macOS, so @__foo in IR → "_" + "__foo" = "___foo" which matches the JIT lookup).
    orc::MangleAndInterner Mangle(ES, DL);
    #define ADD_TLS_SYMBOL(name) \
        symbols[Mangle(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Exported \
        }

    // ===== ARENA MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_create);
    ADD_SYMBOL(arena_destroy);
    ADD_SYMBOL(arena_allocate);
    ADD_SYMBOL(arena_allocate_aligned);
    ADD_SYMBOL(arena_allocate_zeroed);
    ADD_SYMBOL(arena_push_scope);
    ADD_SYMBOL(arena_pop_scope);
    ADD_SYMBOL(arena_commit_scope);
    ADD_SYMBOL(eshkol_arena_iter_scope_end);
    // ESH-0214e nursery lowering emits both helpers.  Static Windows hosts do
    // not make them discoverable through the process symbol generator, so keep
    // this explicit resolver closure in lockstep with the code generator.
    ADD_SYMBOL(region_escape_tagged_value_into);
    ADD_SYMBOL(eshkol_region_resolve_payload);
    ADD_SYMBOL(eshkol_iter_nursery_recycle);
    ADD_SYMBOL(arena_reset);
    ADD_SYMBOL(arena_get_used_memory);
    ADD_SYMBOL(arena_get_total_memory);
    ADD_SYMBOL(arena_get_block_count);

    // Header-aware allocation (for consolidated HEAP_PTR/CALLABLE types)
    ADD_SYMBOL(arena_allocate_with_header);
    ADD_SYMBOL(arena_allocate_with_header_zeroed);
    ADD_SYMBOL(arena_allocate_multi_value);

    // Cons cell allocation
    ADD_SYMBOL(arena_allocate_cons_cell);
    ADD_SYMBOL(arena_allocate_tagged_cons_cell);
    ADD_SYMBOL(arena_allocate_tagged_cons_batch);
    ADD_SYMBOL(arena_allocate_cons_with_header);
    ADD_SYMBOL(eshkol_build_quoted_datum_sret);

    // String allocation
    ADD_SYMBOL(arena_allocate_string_with_header);

    // Vector allocation
    ADD_SYMBOL(arena_allocate_vector_with_header);

    // Tagged cons cell accessors
    ADD_SYMBOL(arena_tagged_cons_get_int64);
    ADD_SYMBOL(arena_tagged_cons_get_double);
    ADD_SYMBOL(arena_tagged_cons_get_ptr);
    ADD_SYMBOL(arena_tagged_cons_set_int64);
    ADD_SYMBOL(arena_tagged_cons_set_double);
    ADD_SYMBOL(arena_tagged_cons_set_ptr);
    ADD_SYMBOL(arena_tagged_cons_set_null);
    ADD_SYMBOL(arena_tagged_cons_get_type);
    ADD_SYMBOL(arena_tagged_cons_get_flags);
    ADD_SYMBOL(arena_tagged_cons_is_type);
    ADD_SYMBOL(arena_tagged_cons_set_tagged_value);
    ADD_SYMBOL(arena_tagged_cons_get_tagged_value);

    // Tagged cons constructors
    ADD_SYMBOL(arena_create_int64_cons);
    ADD_SYMBOL(arena_create_mixed_cons);

    // Deep equality
    ADD_SYMBOL(eshkol_deep_equal);
    ADD_SYMBOL(eshkol_format_double);
    ADD_SYMBOL(eshkol_fprint_double);
    ADD_SYMBOL(eshkol_display_value);
    ADD_SYMBOL(eshkol_lambda_registry_init);
    ADD_SYMBOL(eshkol_lambda_registry_destroy);
    ADD_SYMBOL(eshkol_lambda_registry_add);
    ADD_SYMBOL(eshkol_lambda_registry_lookup);
    ADD_SYMBOL(eshkol_init_stack_size);
    ADD_SYMBOL(eshkol_intern_symbol_lookup);
    ADD_SYMBOL(eshkol_runtime_current_output_fp);
    ADD_SYMBOL(eshkol_runtime_current_input_fp);
    ADD_SYMBOL(eshkol_runtime_current_error_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_output_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_input_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_error_fp);
    ADD_SYMBOL(eshkol_language_coverage_exec_op);
    ADD_SYMBOL(eshkol_language_coverage_exec_call);
    ADD_SYMBOL(eshkol_language_coverage_flush);
    ADD_SYMBOL(eshkol_check_forward_ref);
    ADD_SYMBOL(eshkol_repl_forward_ref_stub_addr);
    ADD_SYMBOL(eshkol_repl_variadic_fixed_params);
    ADD_SYMBOL(eshkol_raise_not_pair);
    ADD_DATA_SYMBOL(g_lambda_registry);

    // ===== EXCEPTION HANDLING =====
    ADD_SYMBOL(eshkol_raise);
    ADD_SYMBOL(eshkol_raise_secondary_exception);
    ADD_SYMBOL(eshkol_make_exception);
    ADD_SYMBOL(eshkol_make_exception_with_header);
    ADD_SYMBOL(eshkol_value_has_type_tag);
    ADD_SYMBOL(eshkol_push_exception_handler);
    ADD_SYMBOL(eshkol_raise_allocation_failure);
    ADD_SYMBOL(eshkol_pop_exception_handler);
    ADD_SYMBOL(eshkol_exception_handler_depth);          // SW-58
    ADD_SYMBOL(eshkol_exception_handlers_unwind_to);     // SW-58
    ADD_SYMBOL(eshkol_guard_replay_snapshot);            // SW-58
    ADD_SYMBOL(eshkol_guard_replay_restore);             // SW-58
    ADD_SYMBOL(eshkol_exception_type_matches);
    ADD_SYMBOL(eshkol_unwind_dynamic_wind);
    ADD_SYMBOL(eshkol_reroot_dynamic_wind);
    ADD_SYMBOL(eshkol_continuation_capture_stack);
    ADD_SYMBOL(eshkol_continuation_resume);
    ADD_SYMBOL(eshkol_set_stack_base_hook);
    ADD_SYMBOL(get_global_arena_shared);
    ADD_SYMBOL(eshkol_check_recursion_depth);
    ADD_SYMBOL(eshkol_decrement_recursion_depth);
    // ESH-0101: emitted at the entry of every user function body, so `-r`
    // fails to link any program at all if the JIT cannot resolve it.
    ADD_SYMBOL(eshkol_stack_guard_check);
    // SW-10: emitted on every tail-call loop back-edge, so the JIT must be able
    // to resolve it or `-r` fails to link any program containing a TCO loop.
    ADD_SYMBOL(eshkol_limit_poll_interrupt);
    ADD_SYMBOL(eshkol_enforce_tensor_elements);
    ADD_DATA_SYMBOL(g_current_exception);
    ADD_DATA_SYMBOL(g_exception_handler_stack);

    // ===== PLATFORM RUNTIME EXPORTS =====
    ADD_SYMBOL(eshkol_stdout_stream);
    ADD_SYMBOL(eshkol_drand48);
    ADD_SYMBOL(eshkol_lrand48);
    ADD_SYMBOL(eshkol_srand48);
#ifdef _WIN32
    ADD_SYMBOL(drand48);
    ADD_SYMBOL(clock_gettime);
#endif
    ADD_SYMBOL(eshkol_getenv);
    ADD_SYMBOL(eshkol_setenv);
    ADD_SYMBOL(eshkol_unsetenv);
    ADD_SYMBOL(eshkol_usleep);
    ADD_SYMBOL(eshkol_fopen);
    ADD_SYMBOL(eshkol_fputs);
    ADD_SYMBOL(eshkol_access);
    ADD_SYMBOL(eshkol_remove);
    ADD_SYMBOL(eshkol_rename);
    ADD_SYMBOL(eshkol_capability_runtime_clear);
    ADD_SYMBOL(eshkol_capability_runtime_host_reset);
    ADD_SYMBOL(eshkol_capability_runtime_begin_install);
    ADD_SYMBOL(eshkol_capability_runtime_end_install);
    ADD_SYMBOL(eshkol_capability_runtime_install);
    ADD_SYMBOL(eshkol_capability_runtime_allow);
    // core.curvature: the ADR-0018 signed-curvature chart (lib/core/curvature_runtime.c)
    ADD_SYMBOL(eshkol_curvature_last_error);
    ADD_SYMBOL(eshkol_curvature_convention_id);
    ADD_SYMBOL(eshkol_curvature_alpha);
    ADD_SYMBOL(eshkol_curvature_check_header);
    ADD_SYMBOL(eshkol_curvature_distance);
    ADD_SYMBOL(eshkol_curvature_sq_distance);
    ADD_SYMBOL(eshkol_curvature_conformal_factor);
    ADD_SYMBOL(eshkol_curvature_distance_jet);
    ADD_SYMBOL(eshkol_curvature_sq_distance_jet);
    ADD_SYMBOL(eshkol_curvature_sq_distance_grad);
    ADD_SYMBOL(eshkol_curvature_exp_map);
    ADD_SYMBOL(eshkol_curvature_log_map);
    ADD_SYMBOL(eshkol_curvature_transport);
    ADD_SYMBOL(eshkol_curvature_mobius_add);
    ADD_SYMBOL(eshkol_curvature_mobius_scalar);
    ADD_SYMBOL(eshkol_curvature_project);
    ADD_SYMBOL(eshkol_curvature_riemannian_grad);
    ADD_SYMBOL(eshkol_curvature_attention);
    ADD_SYMBOL(eshkol_curvature_sphere_to_chart);
    ADD_SYMBOL(eshkol_curvature_chart_to_sphere);
    ADD_SYMBOL(eshkol_curvature_migrate_point);
    ADD_SYMBOL(eshkol_curvature_migrate_tangent);
    ADD_SYMBOL(eshkol_curvature_migrate_temperature);
    ADD_SYMBOL(eshkol_keychain_size);
    ADD_SYMBOL(eshkol_keychain_get_into);
    ADD_SYMBOL(eshkol_keychain_set);
    ADD_SYMBOL(eshkol_keychain_delete);
    ADD_SYMBOL(eshkol_keychain_has);
    ADD_SYMBOL(eshkol_capability_runtime_is_active);
    ADD_SYMBOL(eshkol_capability_runtime_allows);
    ADD_SYMBOL(eshkol_capability_runtime_allows_file_mode);
    ADD_SYMBOL(eshkol_capability_runtime_file_mode_missing);
    ADD_SYMBOL(eshkol_capability_runtime_deny);
    ADD_SYMBOL(eshkol_capability_require);
    ADD_SYMBOL(eshkol_capability_enforce);
    ADD_SYMBOL(eshkol_shell_command);
    ADD_SYMBOL(eshkol_mkdir);
    ADD_SYMBOL(eshkol_rmdir);
    ADD_SYMBOL(eshkol_chdir);
    ADD_SYMBOL(eshkol_stat);
    ADD_SYMBOL(eshkol_opendir);
    symbols[ES.intern("snprintf")] = {
        orc::ExecutorAddr::fromPtr((void*)&::snprintf),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

#ifdef _WIN32
    // LLVM's optimizer can fuse adjacent sin()/cos() calls in JIT-compiled
    // stdlib bitcode into a single `sincos` libcall. On UCRT `sincos` lives in
    // libucrt but is not pulled into the host exe (no host C++ code calls it),
    // so it is absent from the PE export table and GetForCurrentProcess cannot
    // find it — JIT fails with "Symbols not found: [ sincos ]". Register the
    // CRT implementation directly so the JIT resolves it.
    {
        // Provide `sincos` ourselves rather than depending on the platform CRT
        // exporting it: `sincos` is a nonstandard GNU/BSD extension that UCRT64
        // (MSYS2/clang) declares in <math.h> but MSVC / windows-arm64 does NOT
        // (`&::sincos` failed to compile there — no global `sincos`). A local
        // shim resolves the JIT's fused sin+cos libcall on every Windows
        // toolchain without relying on a nonstandard CRT symbol.
        static void (*const jit_sincos)(double, double*, double*) =
            [](double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); };
        symbols[ES.intern("sincos")] = {
            orc::ExecutorAddr::fromPtr(reinterpret_cast<void*>(jit_sincos)),
            JITSymbolFlags::Callable | JITSymbolFlags::Exported
        };
    }
#endif

#if !defined(_WIN32) && defined(ESHKOL_AGENT_FFI_LINKED)
    // ===== OPTIONAL AGENT FFI EXPORTS =====
    // Agent FFI modules are optional at configure time and their symbols
    // are not referenced by C++ code. When linked into eshkol-run/repl,
    // register them explicitly so JIT extern declarations do not depend on
    // platform-specific executable dynamic-symbol export behavior.
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_init);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_shutdown);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_raw_mode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cooked_mode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_width);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_height);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_resized);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_read_key);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_read_key_timeout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_clear);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_move_to);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cursor_row);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cursor_col);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_show_cursor);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_hide_cursor);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_write);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_flush);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_set_title);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_hmac_sha256);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sha256);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_random_bytes);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_random_hex);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_compile);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_all);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_replace);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_groups);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_groups_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_named_group_number);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_open);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_exec);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_prepare);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_step);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_reset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_finalize);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_double);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_null);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_double);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_name);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_type);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_last_insert_rowid);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_changes);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_state_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_state_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_num_qubits);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_hadamard);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_x);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_y);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_z);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_cnot);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_rx);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_ry);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_rz);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_measure);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_expectation_z);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_bell_chsh);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_h2_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_lih_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_h2o_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_hamiltonian_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_hamiltonian_exact_ground_energy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_optimize);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_energy_from_tagged);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_add_gate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_add_term);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_parameter_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepare);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_energy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_inputs);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_input_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_vjp);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_context_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_context_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_parameter_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_set_parameter);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_compute);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_get);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_keygen);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_encaps);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_decaps);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_nist_kat);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_shell);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_argv);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_argv_flags);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_write_stdin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_close_stdin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_stdout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_stderr);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_all_stdout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_all_stderr);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_wait);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_running);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_exit_code);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_kill);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_free_buffer);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_open);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_read_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_exit_code);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_cancel);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_next);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_status);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_drain);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_consume);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_runtime_shutdown);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_listen);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_accept);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_connect_begin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_connect_finish);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_read_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_write_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cancel);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_close_request);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_result_packed);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_retry);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_release);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_detach);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_ticket);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_last_os_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_last_path_error);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_weight);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_get_weight);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_input);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_target);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_forward);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_pred);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_loss);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_backward);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_grad);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_sgd_step);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_train_step);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_port);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_accept);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_respond);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_begin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_id);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_cleanup_ticket);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_send);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_send_bytes);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_finish);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_progress);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_deadline);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_socket_connect);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_wrap_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_send_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_send_binary);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_receive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_close);

    // Bulk agent FFI symbols (compression, concurrency, kb-io, platform,
    // poll, signal, tensor-io, treesitter, watch, yoga).  See bulk
    // declaration block above for naming convention.
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_compression_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_deflate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_inflate_data);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_gzip);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_gunzip);

    // (agent_concurrency.c symbols intentionally omitted — see decl block.)

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_save_json);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_load_json);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_clear);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_add);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_field);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_value);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_has_value);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkdir_recursive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_rmdir_recursive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_directory_walk);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_copy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_chmod);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields_v2);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_lock);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_unlock);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_mmap);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_munmap);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mmap_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mmap_length);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_symlink_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_symlink_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_realpath_resolve);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_glob_match);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_glob_expand);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_temp_directory);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkstemp_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkdtemp_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_executable_exists);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_executable_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_home_directory);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_hostname);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_username);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_os_type);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_os_arch);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_getpid_val);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_pid);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stdout_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stderr_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_kill_tree);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_current_time_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_monotonic_time_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sleep_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_format_iso8601);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_parse_iso8601);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_format_relative);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_local_timezone_offset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_uuid_v4);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_base64url_encode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_base64url_decode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_constant_time_equal);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sha256_file);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_shell_quote);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_shell_split);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_string_display_width);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_string_truncate_display);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_eprint);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_poll_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_set_nonblocking);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_set_blocking);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_read_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_write_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_make_pipe);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_next);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_eof);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_buffered);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_handler_install);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_handler_reset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_ignore);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_check);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_total_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_atexit_init);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_save);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_load);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_file_info);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_free_loaded);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parser_new);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parser_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parse);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_root);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_sexp);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_node_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_node_children);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_new);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_matches);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_start);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_stop);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_poll);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_float);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_add_child);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_calculate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_get_computed);
#endif

    // ===== TYPE ERRORS (R7RS Compliance) =====
    // Use global scope since these are declared extern "C" in global namespace
    symbols[ES.intern("eshkol_type_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_type_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("eshkol_type_error_with_value")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_type_error_with_value),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // Source-span error location (v1.3): set right before a type error is
    // raised so the formatter can prefix "file:line:col:".
    symbols[ES.intern("eshkol_set_error_location")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_set_error_location),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // Element-wise shape refusal: the JIT must resolve this or an `-r` run of
    // any program whose arithmetic can reach the broadcast path fails to link
    // that path's error branch.
    symbols[ES.intern("eshkol_shape_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_shape_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // FFI pointer-argument guard (ESH-0363): the JIT must resolve this or an
    // `-r` run of any program that calls an extern with a `ptr` parameter fails
    // to link the guard branch.
    symbols[ES.intern("eshkol_ffi_pointer_arg_type_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_ffi_pointer_arg_type_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

    // ===== AUTOMATIC DIFFERENTIATION =====
    ADD_SYMBOL(arena_allocate_dual_number);
    ADD_SYMBOL(arena_allocate_dual_batch);
    ADD_SYMBOL(arena_allocate_ad_node);
    ADD_SYMBOL(arena_allocate_ad_node_with_header);
    ADD_SYMBOL(arena_allocate_ad_batch);
    ADD_SYMBOL(arena_allocate_tape);
    ADD_SYMBOL(arena_tape_add_node);
    ADD_SYMBOL(arena_tape_reset);
    ADD_SYMBOL(arena_tape_release);
    ADD_SYMBOL(arena_tape_get_node);
    ADD_SYMBOL(arena_tape_get_node_count);
    // ESH-0093: mixed-mode AD (reverse tape over inner forward derivative)
    ADD_SYMBOL(eshkol_ad_divisor_pullback);
    ADD_SYMBOL(eshkol_ad_seed_swap);
    ADD_SYMBOL(eshkol_ad_seed_flag);
    ADD_SYMBOL(eshkol_ad_mixed_record);
    ADD_SYMBOL(debug_print_ad_mode);
    ADD_SYMBOL(debug_print_ptr);

    // ===== CLOSURE MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_closure_env);
    ADD_SYMBOL(arena_allocate_closure);
    ADD_SYMBOL(arena_allocate_closure_with_header);

    // ===== TENSOR MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_tensor_with_header);
    ADD_SYMBOL(arena_allocate_tensor_full);
    ADD_SYMBOL(eshkol_tensor_save_tagged);
    ADD_SYMBOL(eshkol_tensor_load_tagged);
    ADD_SYMBOL(eshkol_model_save_tagged);
    ADD_SYMBOL(eshkol_model_load_tagged);
    ADD_SYMBOL(eshkol_tensor_normalize_apply);
    ADD_SYMBOL(eshkol_tensor_pow_scalar);
    ADD_SYMBOL(eshkol_tensor_map_libm);
    ADD_SYMBOL(eshkol_tensor_inverse_checked_abi);
    // Keep native solver ABI reachable independently of the portable VM path.
    ADD_SYMBOL(eshkol_linear_solve);
    ADD_SYMBOL(eshkol_linear_solve_with_options);
    ADD_SYMBOL(eshkol_linear_solve_raise);
    ADD_SYMBOL(eshkol_linear_solve_query_options);
    ADD_SYMBOL(eshkol_shapes_equal);
    ADD_SYMBOL(eshkol_broadcast_elementwise_f64);
    ADD_SYMBOL(eshkol_batch_matmul_f64);

    // ===== BIGNUM / RATIONAL NUMERICS =====
    ADD_SYMBOL(eshkol_bignum_from_overflow);
    ADD_SYMBOL(eshkol_bignum_from_int64);
    ADD_SYMBOL(eshkol_is_bignum_tagged);
    ADD_SYMBOL(eshkol_bignum_binary_tagged);
    ADD_SYMBOL(eshkol_bignum_neg);
    ADD_SYMBOL(eshkol_bignum_pow_tagged);
    ADD_SYMBOL(eshkol_bignum_to_double);
    ADD_SYMBOL(eshkol_bignum_to_string);
    ADD_SYMBOL(eshkol_bignum_is_zero);
    ADD_SYMBOL(eshkol_bignum_is_even);
    ADD_SYMBOL(eshkol_bignum_is_odd);

    // ===== NATIVE 128-BIT INTEGER (i128) =====
    ADD_SYMBOL(eshkol_i128_from_int_tagged);
    ADD_SYMBOL(eshkol_i128_from_string_tagged);
    ADD_SYMBOL(eshkol_i128_predicate_tagged);
    ADD_SYMBOL(eshkol_is_i128_tagged);
    ADD_SYMBOL(eshkol_i128_binary_tagged);
    ADD_SYMBOL(eshkol_i128_neg_tagged);
    ADD_SYMBOL(eshkol_i128_shift_tagged);
    ADD_SYMBOL(eshkol_i128_compare_tagged);
    ADD_SYMBOL(eshkol_i128_to_string_tagged);
    ADD_SYMBOL(eshkol_i128_to_int_tagged);
    ADD_SYMBOL(eshkol_i128_display);
    ADD_SYMBOL(eshkol_string_to_number_tagged);
    ADD_SYMBOL(eshkol_string_to_number_radix_tagged);
    ADD_SYMBOL(eshkol_rational_create);
    ADD_SYMBOL(eshkol_rational_to_double);
    ADD_SYMBOL(eshkol_rational_to_string);
    ADD_SYMBOL(eshkol_is_rational_tagged_ptr);
    ADD_SYMBOL(eshkol_rational_binary_tagged_ptr);
    ADD_SYMBOL(eshkol_rational_compare_tagged_ptr);
    ADD_SYMBOL(eshkol_bignum_compare_tagged);
    // Bounded numeric-address networking, shared by FFI and native AOT.
    ADD_SYMBOL(eshkol_net_open);
    ADD_SYMBOL(eshkol_net_accept);
    ADD_SYMBOL(eshkol_net_read);
    ADD_SYMBOL(eshkol_net_write);
    ADD_SYMBOL(eshkol_net_sendto);
    ADD_SYMBOL(eshkol_net_recvfrom);
    ADD_SYMBOL(eshkol_net_address);
    ADD_SYMBOL(eshkol_net_port);
    ADD_SYMBOL(eshkol_net_nonblocking);
    ADD_SYMBOL(eshkol_net_close);
#if defined(ESHKOL_PLATFORM_LAYER)
    // Platform layer bridge used by lib/platform/*.esk (ADR-0053).
    ADD_SYMBOL(eshkol_plat_backend);
    ADD_SYMBOL(eshkol_plat_backend_name);
    ADD_SYMBOL(eshkol_plat_select_backend);
    ADD_SYMBOL(eshkol_plat_window_open);
    ADD_SYMBOL(eshkol_plat_window_close);
    ADD_SYMBOL(eshkol_plat_window_query);
    ADD_SYMBOL(eshkol_plat_window_set);
    ADD_SYMBOL(eshkol_plat_window_set_title);
    ADD_SYMBOL(eshkol_plat_window_fill_rect);
    ADD_SYMBOL(eshkol_plat_window_get_pixel);
    ADD_SYMBOL(eshkol_plat_window_present);
    ADD_SYMBOL(eshkol_plat_window_read_presented);
    ADD_SYMBOL(eshkol_plat_window_next_event);
    ADD_SYMBOL(eshkol_plat_window_event_field);
    ADD_SYMBOL(eshkol_plat_window_event_real);
    ADD_SYMBOL(eshkol_plat_window_push_event);
    ADD_SYMBOL(eshkol_plat_audio_open);
    ADD_SYMBOL(eshkol_plat_audio_close);
    ADD_SYMBOL(eshkol_plat_audio_control);
    ADD_SYMBOL(eshkol_plat_audio_write);
    ADD_SYMBOL(eshkol_plat_audio_commit);
    ADD_SYMBOL(eshkol_plat_audio_available);
    ADD_SYMBOL(eshkol_plat_audio_read);
    ADD_SYMBOL(eshkol_plat_audio_stat);
    ADD_SYMBOL(eshkol_plat_midi_open);
    ADD_SYMBOL(eshkol_plat_midi_close);
    ADD_SYMBOL(eshkol_plat_midi_stage);
    ADD_SYMBOL(eshkol_plat_midi_send_staged);
    ADD_SYMBOL(eshkol_plat_midi_receive);
    ADD_SYMBOL(eshkol_plat_midi_byte);
    ADD_SYMBOL(eshkol_plat_midi_timestamp);
    ADD_SYMBOL(eshkol_plat_midi_stat);
    ADD_SYMBOL(eshkol_plat_midi_source_count);
    ADD_SYMBOL(eshkol_plat_midi_source_name);
#endif
    // Optional native TLS context construction.
    ADD_SYMBOL(eshkol_tls_available);
    ADD_SYMBOL(eshkol_tls_client_context);
    ADD_SYMBOL(eshkol_tls_server_context);
    ADD_SYMBOL(eshkol_tls_context_close);
    ADD_SYMBOL(eshkol_tls_listen);
    ADD_SYMBOL(eshkol_tls_accept);
    ADD_SYMBOL(eshkol_tls_connect);
    ADD_SYMBOL(eshkol_tls_listener_port);
    ADD_SYMBOL(eshkol_tls_read);
    ADD_SYMBOL(eshkol_tls_write);
    ADD_SYMBOL(eshkol_tls_session_close);
    ADD_SYMBOL(eshkol_tls_listener_close);
    ADD_SYMBOL(eshkol_resident_open);
    ADD_SYMBOL(eshkol_resident_close);
    ADD_SYMBOL(eshkol_resident_enter);
    ADD_SYMBOL(eshkol_resident_leave);
    ADD_SYMBOL(eshkol_resident_hold);
    ADD_SYMBOL(eshkol_resident_get);
    ADD_SYMBOL(eshkol_resident_export);
    ADD_SYMBOL(eshkol_resident_release);
    ADD_SYMBOL(eshkol_resident_compact);
    ADD_SYMBOL(eshkol_resident_stat);
    ADD_SYMBOL(eshkol_utf8_strlen);
    ADD_SYMBOL(eshkol_utf8_byte_offset);
    ADD_SYMBOL(eshkol_utf8_copy_bang);
    ADD_SYMBOL(eshkol_string_byte_length);
    ADD_SYMBOL(eshkol_utf8_ref);
    ADD_SYMBOL(eshkol_runtime_string_to_list);
    ADD_SYMBOL(eshkol_utf8_substring);
    ADD_SYMBOL(eshkol_utf8_is_valid);
    ADD_SYMBOL(eshkol_unwrap_list_index);
    ADD_SYMBOL(eshkol_tensor_linear_from_index_arg);
    ADD_SYMBOL(eshkol_tensor_slice_offset_from_index_arg);
    ADD_SYMBOL(eshkol_tensor_index_arg_count);
    ADD_SYMBOL(eshkol_vref_unwrap_index);
    ADD_SYMBOL(eshkol_tensor_rect_fill);
    ADD_SYMBOL(eshkol_tensor_disk_fill);

    // ===== BLAS ACCELERATION =====
    // Runtime matmul with automatic BLAS/scalar dispatch
    ADD_SYMBOL(eshkol_matmul_f64);
    ADD_SYMBOL(eshkol_blas_available);
    ADD_SYMBOL(eshkol_blas_get_threshold);
    ADD_SYMBOL(eshkol_blas_set_threshold);

    // ===== HASH TABLE MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_hash_table);
    ADD_SYMBOL(arena_hash_table_create);
    ADD_SYMBOL(arena_hash_table_create_with_header);
    ADD_SYMBOL(hash_table_set);
    ADD_SYMBOL(hash_table_get);
    ADD_SYMBOL(hash_table_has_key);
    ADD_SYMBOL(hash_table_remove);
    ADD_SYMBOL(hash_table_clear);
    ADD_SYMBOL(hash_table_count);
    ADD_SYMBOL(hash_table_keys);
    ADD_SYMBOL(hash_table_values);
    ADD_SYMBOL(hash_tagged_value);
    ADD_SYMBOL(hash_keys_equal);

    // ===== REGION (OALR) MEMORY MANAGEMENT =====
    ADD_SYMBOL(region_create);
    ADD_SYMBOL(region_destroy);
    ADD_SYMBOL(region_push);
    ADD_SYMBOL(region_pop);
    ADD_SYMBOL(region_current);
    ADD_SYMBOL(eshkol_region_enter);   // thread-safe with-region arena routing
    ADD_SYMBOL(eshkol_region_leave);
    ADD_SYMBOL(eshkol_current_arena);  // OALR Phase A allocation accessor
    ADD_SYMBOL(eshkol_memctx_current); // OALR Phase A thread memory context
    ADD_SYMBOL(region_allocate);
    ADD_SYMBOL(region_allocate_aligned);
    ADD_SYMBOL(region_allocate_zeroed);
    ADD_SYMBOL(region_allocate_tagged_cons_cell);
    ADD_SYMBOL(region_get_used_memory);
    ADD_SYMBOL(region_get_total_memory);
    ADD_SYMBOL(region_get_name);
    ADD_SYMBOL(region_get_depth);

    // ===== SHARED (REF-COUNTED) MEMORY MANAGEMENT =====
    ADD_SYMBOL(shared_allocate);
    ADD_SYMBOL(shared_allocate_typed);
    ADD_SYMBOL(shared_retain);
    ADD_SYMBOL(shared_release);
    ADD_SYMBOL(shared_ref_count);
    ADD_SYMBOL(shared_get_header);
    ADD_SYMBOL(weak_ref_create);
    ADD_SYMBOL(weak_ref_upgrade);
    ADD_SYMBOL(weak_ref_release);
    ADD_SYMBOL(weak_ref_is_alive);

    // Standard library functions (printf, malloc, etc.)
    // Need to explicitly cast math functions to resolve overloading
    typedef double (*MathFunc1)(double);
    typedef double (*MathFunc2)(double, double);

    symbols[ES.intern("printf")] = {
        orc::ExecutorAddr::fromPtr((void*)&printf),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("malloc")] = {
        orc::ExecutorAddr::fromPtr((void*)&malloc),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("sin")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::sin),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("cos")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::cos),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("sqrt")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::sqrt),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("pow")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc2)&std::pow),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

    // ===== GLOBAL DATA SYMBOLS =====
    // These are shared across all JIT modules

    // AD tape pointer (for gradient/jacobian operations)
    ADD_DATA_SYMBOL(__current_ad_tape);

    // AD mode flag (shared so lambdas see AD mode set by other modules)
    ADD_DATA_SYMBOL(__ad_mode_active);

    // Taylor-tower differentiation context. Windows PE hosts do not expose
    // arbitrary executable data symbols to DynamicLibrarySearchGenerator, so
    // register these explicitly just like the tape/mode globals above.
    ADD_DATA_SYMBOL(__ad_tower_active);
    ADD_DATA_SYMBOL(__ad_tower_order);

    // Double-backward / higher-order AD globals (tape stack, outer AD state)
    // These are thread_local — must use ADD_TLS_SYMBOL (mangled name) so the JIT can resolve them.
    ADD_TLS_SYMBOL(__ad_tape_stack);
    ADD_TLS_SYMBOL(__ad_tape_depth);
    ADD_TLS_SYMBOL(__ad_pert_level);  // ESH-0070 forward-mode perturbation level
    ADD_TLS_SYMBOL(__outer_ad_node_storage);
    ADD_TLS_SYMBOL(__outer_ad_node_to_inner);
    ADD_TLS_SYMBOL(__outer_grad_accumulator);
    ADD_TLS_SYMBOL(__inner_var_node_ptr);
    ADD_TLS_SYMBOL(__gradient_x_degree);
    ADD_TLS_SYMBOL(__outer_ad_node_stack);
    ADD_TLS_SYMBOL(__outer_ad_node_depth);

    // Shared arena pointer (persistent across REPL evaluations)
    ADD_DATA_SYMBOL(__repl_shared_arena);

    // Region stack (for OALR memory management)
    ADD_DATA_SYMBOL(__region_stack);
    ADD_DATA_SYMBOL(__region_stack_depth);

    // Command-line arguments (for (command-line) procedure)
    ADD_DATA_SYMBOL(__eshkol_argc);
    ADD_DATA_SYMBOL(__eshkol_argv);

    // Global arena (default allocation target)
    ADD_DATA_SYMBOL(__global_arena);

    // ===== PARALLEL EXECUTION RUNTIME =====
    ADD_SYMBOL(eshkol_parallel_map);
    ADD_SYMBOL(eshkol_parallel_fold);
    ADD_SYMBOL(eshkol_parallel_filter);
    ADD_SYMBOL(eshkol_parallel_for_each);
    ADD_SYMBOL(eshkol_thread_pool_num_threads);
    ADD_SYMBOL(eshkol_thread_pool_print_stats);
    ADD_SYMBOL(__eshkol_register_parallel_workers);
    ADD_SYMBOL(eshkol_parallel_workers_registered);

    #undef ADD_SYMBOL
#if !defined(_WIN32)
    #undef ADD_OPTIONAL_AGENT_FFI_SYMBOL
#endif
    #undef ADD_DATA_SYMBOL
    #undef ADD_TLS_SYMBOL

    // Add all symbols to the main dylib
    auto& main_dylib = jit_->getMainJITDylib();
    auto err = main_dylib.define(orc::absoluteSymbols(symbols));
    if (err) {
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Failed to register runtime symbols: " << err_msg << std::endl;
        std::exit(1);
    }

    // Debug output disabled for cleaner REPL experience
    // std::cout << "Registered " << symbols.size() << " runtime symbols" << std::endl;
}

// Stub function called when a forward-referenced function hasn't been defined yet
/**
 * @brief Placeholder callee for a forward-referenced function that was never actually defined; raises a catchable exception when invoked.
 *
 * This is the legacy fallback path: most call sites are now guarded by
 * eshkol_check_forward_ref, which reports a named error before reaching this
 * stub. It still runs if a pointer to an unresolved forward reference
 * escapes through another route (apply, function-as-value, REPL eval).
 */
static eshkol_tagged_value __repl_forward_ref_stub() {
    // Raise an exception so that (guard ...) can catch it in user code.
    // This is the LEGACY path — the call-site guard added for Bug W (see
    // eshkol_check_forward_ref) preempts most calls with a named error.
    // This stub still runs if a forward-ref-bearing pointer escapes
    // through other paths (apply, function-as-value, REPL eval).
    eshkol_exception_t* exc = eshkol_make_exception(
        ESHKOL_EXCEPTION_ERROR,
        "called a forward-referenced function that was never defined "
        "(name unknown — direct invocation through a captured pointer; "
        "use the named call site for a clearer error)");
    if (exc) {
        eshkol_raise(exc);
    }
    eshkol_tagged_value result = {};
    return result;
}

// Bug W: published stub address used by the call-site guard to detect
// unresolved forward refs. Codegen loads this via the symbol
// `eshkol_repl_forward_ref_stub_addr` and passes it to
// eshkol_check_forward_ref so the helper can compare without needing
// link-time access to the C++ static.
/**
 * @brief Returns the address of __repl_forward_ref_stub() so generated code can compare a callee pointer against it.
 * @return Opaque function pointer identifying the unresolved-forward-reference stub.
 */
extern "C" void* eshkol_repl_forward_ref_stub_addr(void) {
    return reinterpret_cast<void*>(&__repl_forward_ref_stub);
}

/**
 * @brief Tests whether @p global_var is one of the host-provided REPL runtime globals (argc/argv/shared-arena pointer).
 */
static bool is_repl_runtime_global(const llvm::GlobalVariable& global_var) {
    auto name = global_var.getName();
    return name == "__eshkol_argc" ||
           name == "__eshkol_argv" ||
           name == "__repl_shared_arena";
}

// REPL HOT RELOAD: derive the user-visible name from a versioned LLVM symbol
// emitted by createFunctionDeclaration. Top-level user functions are emitted
// as "<name>__rv<N>" so each redefinition is a unique JIT symbol — this helper
// recovers the original "<name>" so we can register both forms in the REPL
// registries (versioned for direct JIT lookup, unversioned for code that uses
// the function as a value, e.g. (map sq lst)). Returns "" if `vname` is not
// in versioned form.
/**
 * @brief Recovers the original user-visible function name from a hot-reload versioned symbol like "name__rv3".
 * @return The unversioned name, or "" if @p vname is not in `<name>__rv<digits>` form.
 */
static std::string strip_repl_version_suffix(const std::string& vname) {
    auto pos = vname.rfind("__rv");
    if (pos == std::string::npos || pos == 0) return "";
    if (pos + 4 >= vname.size()) return "";
    for (size_t i = pos + 4; i < vname.size(); i++) {
        if (vname[i] < '0' || vname[i] > '9') return "";
    }
    return vname.substr(0, pos);
}

/**
 * @brief Derives a stable JIT symbol name for a top-level variable's persistent storage slot from its Scheme @p name.
 *
 * Prefixes with "__repl_storage_" and percent-escapes (as "_XX" hex) any
 * byte that is not alphanumeric, so identifiers containing characters like
 * `-`, `!`, or `?` still produce a valid, collision-resistant symbol name.
 */
static std::string repl_var_storage_symbol_name(const std::string& name) {
    std::string out = "__repl_storage_";
    char encoded[4];
    for (unsigned char ch : name) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(ch));
        } else {
            std::snprintf(encoded, sizeof(encoded), "_%02X", ch);
            out += encoded;
        }
    }
    return out;
}

/**
 * @brief Compiles-in and hot-reload-links one freshly generated LLVM @p module into the running JIT session.
 *
 * This is the central per-eval linking routine and performs, in order:
 * (1) rewrites REPL host-provided globals (argc/argv/shared-arena) to
 * external declarations so they resolve against the single host-registered
 * definition instead of duplicating it per module; (2) processes
 * `__repl_fwd_<X>` forward-reference markers, remapping any privatized
 * variable-storage globals and recording which markers should later be
 * pointed at real function addresses; (3) processes `__repl_var_<X>`
 * top-level-variable markers, lazily allocating a persistent 16-byte tagged
 * value storage slot per variable name (reused across redefinitions) and
 * registering it as an absolute JIT symbol under a private, collision-free
 * storage name; (4) creates forward-reference pointer-slot stubs for any
 * externally referenced `__repl_fwd_<X>` symbol not yet resolvable; (5)
 * evicts any previously JIT-linked module that defined a symbol this module
 * is about to redefine, via ResourceTracker::remove(), enabling hot-reload
 * without duplicate-symbol errors; (6) verifies the module and optionally
 * dumps its IR/DataLayout for debugging; (7) wraps @p module with
 * @p module_context in a ThreadSafeModule and adds it to the JIT under a
 * fresh ResourceTracker; (8) if the module defines
 * `__eshkol_init_parallel_workers`, invokes it immediately since ORC does
 * not reliably run it as an initializer for REPL snippets; and (9) resolves
 * every collected forward-reference update to the real function address now
 * materialized in the JIT, allocating the pointer slot if this is the
 * symbol's first definition. Lazily calls initializeJIT() if the JIT has not
 * been created yet. Throws std::runtime_error on module verification failure
 * or if addIRModule fails.
 */
void ReplJITContext::addModule(std::unique_ptr<Module> module, std::unique_ptr<LLVMContext> module_context) {
    // THE JIT-EXECUTION GATE.
    //
    // This is the one door through which compiled code becomes reachable by
    // execution: `-r`, `-e`, the REPL and every require/import module load all
    // reach the JIT through here. If compiling this unit reported an error, the
    // module does not go in, so the erroneous program never begins to run —
    // the counterpart of the artifact-emission gate on the AOT side, and for
    // the same reason: a program the compiler has already objected to produces
    // a wrong answer, not a diagnosed failure, once it is allowed to execute.
    //
    // Throwing is the right shape for both callers. The driver's existing
    // handlers turn it into a non-zero exit, and an interactive REPL reports
    // the failed form and keeps the session — in both cases without running
    // the code.
    //
    // TEARDOWN ORDER IS LOAD-BEARING. `module` and `module_context` are both
    // parameters of this frame, and the order in which an exception unwind
    // destroys function parameters is unspecified. An `llvm::Module` holds a
    // bare reference to its `LLVMContext` and calls `Context.removeModule(this)`
    // from its destructor, so if the context is torn down first the refusal
    // path dereferences freed memory — observed as SIGSEGV at address 0x0 in
    // `LLVMContext::removeModule`, i.e. the compiler crashing while *rejecting*
    // a program it had already diagnosed correctly. That turned a clean
    // "exit 1 + diagnostic" into exit 139 on exactly the axes that reach the
    // in-process JIT (`ESHKOL_JIT_CACHE=0 -r`), which is how a plain
    // "Undefined variable" read as a memory-safety defect. Destroy them here,
    // explicitly, module first, so the refusal is deterministic on every axis.
    if (eshkol_diagnostic_error_count() != diagnostics_at_unit_start_) {
        const unsigned long reported =
            eshkol_diagnostic_error_count() - diagnostics_at_unit_start_;
        module.reset();
        module_context.reset();
        throw std::runtime_error(
            "refusing to execute: compilation reported " +
            std::to_string(reported) + " error(s)");
    }

    if (!jit_) {
        initializeJIT();
    }

    // These globals are provided by the host process and registered into the
    // JIT dylib explicitly. Leaving definitions in each REPL module causes
    // duplicate-definition failures on Windows when the first module is added.
    for (auto& gv : module->globals()) {
        if (is_repl_runtime_global(gv) && gv.hasInitializer()) {
            gv.setInitializer(nullptr);
            gv.setLinkage(GlobalValue::ExternalLinkage);
            gv.setExternallyInitialized(false);
        }
    }

    // Collect forward references and definitions to handle
    std::vector<std::pair<std::string, std::string>> forward_ref_updates;  // (ptr_name, func_name)

    // STEP 1: Scan for __repl_fwd_<X> globals with initializers — these are
    // codegen-emitted markers that say "the slot named X should now point at
    // function Y". This is the universal hot-reload mechanism: every REPL user
    // function definition emits one of these, and we strip the IR-level global
    // so the absolute heap slot defined in STEP 2 owns the symbol. STEP 3
    // updates the slot once the new function has been materialized in the JIT.
    for (auto& gv : module->globals()) {
        if (gv.hasInitializer()) {
            std::string name = gv.getName().str();
            if (name.find("__repl_fwd_") == 0) {
                if (auto* func = dyn_cast<Function>(gv.getInitializer())) {
                    forward_ref_updates.push_back({name, func->getName().str()});
                }
                // Strip the initializer and force ExternalLinkage so the symbol
                // is resolved against the absolute heap slot, not defined inline.
                gv.setInitializer(nullptr);
                gv.setLinkage(GlobalValue::ExternalLinkage);
                gv.setExternallyInitialized(false);
            }
        }
    }

    auto remap_repl_var_global = [&](const std::string& var_name,
                                     const std::string& storage_symbol) {
        if (storage_symbol == var_name) return;
        if (auto* gv = module->getNamedGlobal(var_name)) {
            if (gv->isDeclaration()) {
                gv->setName(storage_symbol);
            }
        }
    };

    // Any later module that references a REPL variable whose backing storage
    // had to be privatized must link against the private storage symbol, not
    // the user-visible Scheme name that may still name a stdlib function.
    for (const auto& [var_name, storage_symbol] : repl_var_storage_symbols_) {
        remap_repl_var_global(var_name, storage_symbol);
    }

    // STEP 1B: Scan for __repl_var_<X> markers — codegen emits these whenever
    // a top-level user variable @X is declared as an external in this module.
    // For each marker we (1) ensure a 16-byte tagged_value heap slot exists for
    // X (allocated lazily on first definition; reused on redefinition), (2)
    // register an absolute JIT symbol pointing at that slot, so all present
    // and future modules' load/store of `@X` go through shared host
    // storage, and (3) drop the marker from IR so the JIT does not materialize
    // it. If X shadows an existing JIT symbol, the storage symbol is private
    // and the module's external @X declaration is renamed to it before
    // materialization. The marker itself carries no data — its sole purpose is
    // to identify host-managed variable externals so we don't accidentally
    // back random unresolved externals (runtime symbols, builtin globals, etc.).
    {
        std::vector<std::string> var_markers;
        for (auto& gv : module->globals()) {
            std::string name = gv.getName().str();
            if (gv.hasInitializer() && name.find("__repl_var_") == 0) {
                var_markers.push_back(name);
            }
        }
        for (const std::string& marker : var_markers) {
            std::string var_name = marker.substr(strlen("__repl_var_"));
            eshkol_repl_mark_user_variable(var_name.c_str());

            std::string storage_symbol;
            auto storage_symbol_it = repl_var_storage_symbols_.find(var_name);
            if (storage_symbol_it != repl_var_storage_symbols_.end()) {
                storage_symbol = storage_symbol_it->second;
            } else {
                // Keep all REPL variable storage in a private symbol namespace.
                // LLVM has one module-level namespace for functions and globals,
                // so user variables named like host/math functions (`log2`, etc.)
                // can be auto-renamed if we try to materialize them as @<name>.
                // Codegen emits the same storage name for first-definition
                // modules; later modules are remapped through
                // repl_var_storage_symbols_ below.
                storage_symbol = repl_var_storage_symbol_name(var_name);
                repl_var_storage_symbols_[var_name] = storage_symbol;
            }
            remap_repl_var_global(var_name, storage_symbol);

            if (repl_var_storage_.count(var_name) == 0) {
                // First definition: allocate a 16-byte aligned tagged_value
                // slot, zero-initialize it, and register the storage symbol
                // as an absolute symbol pointing at the slot. Subsequent
                // definitions reuse the same address, so a store from any
                // module's entry function writes to shared storage.
#ifdef _WIN32
                void* storage = _aligned_malloc(16, 16);
#else
                void* storage = nullptr;
                if (posix_memalign(&storage, 16, 16) != 0) storage = nullptr;
#endif
                if (!storage) {
                    std::cerr << "REPL: failed to allocate storage for variable " << var_name << std::endl;
                    continue;
                }
                std::memset(storage, 0, 16);
                repl_var_storage_[var_name] = storage;

                orc::SymbolMap sym;
                sym[jit_->mangleAndIntern(storage_symbol)] = {
                    orc::ExecutorAddr::fromPtr(storage),
                    JITSymbolFlags::Exported
                };
                auto& main_dylib = jit_->getMainJITDylib();
                if (auto err = main_dylib.define(orc::absoluteSymbols(sym))) {
                    std::string err_msg;
                    raw_string_ostream err_stream(err_msg);
                    err_stream << err;
                    consumeError(std::move(err));
                    std::cerr << "REPL: failed to register absolute symbol for "
                              << storage_symbol << ": " << err_msg << std::endl;
                }

                // Register in the codegen-visible symbol map so future
                // modules' variable read paths see this name and emit an
                // external @<name> declaration that we remap to the storage
                // symbol above before handing the module to ORC.
                defined_globals_.insert(var_name);
                symbol_table_.erase(var_name);
                defined_lambdas_.erase(var_name);
                registered_lambdas_.erase(var_name);
                eshkol_repl_register_symbol(
                    var_name.c_str(),
                    reinterpret_cast<uint64_t>(storage));
            }

            if (auto* gv = module->getNamedGlobal(marker)) {
                gv->eraseFromParent();
            }
        }
    }

    // STEP 2: Scan for external references to __repl_fwd_* symbols and create stubs
    for (auto& gv : module->globals()) {
        if (gv.hasExternalLinkage() && !gv.hasInitializer()) {
            std::string name = gv.getName().str();
            if (name.find("__repl_fwd_") == 0) {
                // Check if we already have this symbol
                auto symbol = jit_->lookup(name);
                if (!symbol) {
                    consumeError(symbol.takeError());

                    // Reuse this name's existing slot if we already made one.
                    //
                    // The jit_->lookup() above is the wrong question to ask on
                    // its own: it reports whether the JIT can currently
                    // RESOLVE the symbol, which is false both when the slot
                    // has never existed and when it exists but the defining
                    // module's ResourceTracker was evicted by the hot-reload
                    // path below. In the second case this used to allocate a
                    // second slot and overwrite the map entry, dropping the
                    // first pointer with nothing left holding it: one leaked
                    // 8-byte slot per top-level variable definition, measured
                    // at exactly n+1 allocations for n definitions.
                    //
                    // Reusing the slot is also the semantically correct
                    // answer, independent of the leak. The address of a
                    // __repl_fwd_ slot is baked into every module already
                    // linked against it, and the entire mechanism depends on
                    // that address staying put so a later redefinition is
                    // seen by earlier code. Handing out a NEW address for a
                    // name that older modules still read through would point
                    // updates at a slot nobody reads.
                    void** ptr_slot = nullptr;
                    auto existing = forward_ref_slots_.find(name);
                    if (existing != forward_ref_slots_.end()) {
                        ptr_slot = existing->second;
                    } else {
                        // Allocate actual memory for the function pointer
                        // This allows us to update it when the real function is defined
                        ptr_slot = new void*;
                        *ptr_slot = reinterpret_cast<void*>(&__repl_forward_ref_stub);
                        forward_ref_slots_[name] = ptr_slot;
                    }

                    // Register the pointer slot address as the symbol
                    // When the module loads __repl_fwd_X, it gets this address,
                    // and loading from it gives the function pointer
                    orc::SymbolMap stub_symbol;
                    stub_symbol[jit_->mangleAndIntern(name)] = {
                        orc::ExecutorAddr::fromPtr(ptr_slot),
                        JITSymbolFlags::Exported
                    };

                    auto& main_dylib = jit_->getMainJITDylib();
                    auto err = main_dylib.define(orc::absoluteSymbols(stub_symbol));
                    if (err) {
                        consumeError(std::move(err));
                    }

                    pending_forward_refs_.insert(name);
                }
            }
        }
    }

    // HOT RELOAD: Collect the set of user-defined top-level symbols this new
    // module is about to (re)define. For each one that was previously defined,
    // remove its ResourceTracker so the old module (containing the stale
    // definition) is fully evicted from the JIT — this frees JIT memory AND
    // invalidates the dylib's cached symbol resolution, so the new module can
    // register a fresh definition without hitting a duplicate-symbol error.
    //
    // Previous approach: call JITDylib::remove(SymbolNameSet) directly. This
    // is unreliable across LLVM versions — on Windows ARM64 (LLVM 21) the
    // dylib's internal symbol-resolution cache would still serve the old
    // address after a subsequent definition, and on Linux/macOS the new
    // module's addIRModule sometimes saw the old symbol as still-defined and
    // failed with "duplicate definition of symbol". ResourceTracker is the
    // LLVM-recommended canonical API for incremental hot-reload.
    std::vector<std::string> redefined_symbol_names;
    {
        for (auto& func : *module) {
            if (func.isDeclaration() || func.hasLocalLinkage()) continue;
            if (func.getName().starts_with("llvm.")) continue;
            if (func.getLinkage() == GlobalValue::LinkOnceODRLinkage) continue;
            std::string fname = func.getName().str();
            if (fname.starts_with("__repl_") || fname.starts_with("lambda_")) continue;
            redefined_symbol_names.push_back(fname);
        }
        for (auto& gv : module->globals()) {
            if (!gv.hasInitializer() || gv.hasLocalLinkage()) continue;
            if (gv.getName().starts_with("llvm.")) continue;
            if (gv.getLinkage() == GlobalValue::LinkOnceODRLinkage) continue;
            std::string gvname = gv.getName().str();
            if (gvname.starts_with("__repl_") || gvname.starts_with("lambda_")) continue;
            redefined_symbol_names.push_back(gvname);
        }

        // For each previously-defined symbol, remove its tracker so the old
        // module is fully evicted. If the symbol was never defined before,
        // there's no tracker to remove (it'll get one when we add the module
        // below).
        for (const auto& name : redefined_symbol_names) {
            auto it = symbol_trackers_.find(name);
            if (it == symbol_trackers_.end()) continue;
            if (auto err = it->second->remove()) {
                consumeError(std::move(err));
            }
            symbol_trackers_.erase(it);
            // Also clear the cached lookup address / registration state so
            // subsequent lookups re-resolve to the new definition.
            symbol_table_.erase(name);
            defined_lambdas_.erase(name);
            registered_lambdas_.erase(name);
        }
    }

    // Windows ARM64 Small-model code must reach data exported by the host
    // executable through RuntimeDyld's nearby COFF import cells. Apply this to
    // every live REPL module before validation and ConcurrentIRCompiler.
    eshkol::prepare_jit_module_for_target(*module, jit_->getTargetTriple());

    const std::string parallel_initializer =
        eshkol::expose_jit_parallel_initializer(
            *module, "__repl_init_parallel_workers_" +
                         std::to_string(parallel_initializer_counter_++));

    // Verify the module
    std::string error_msg;
    raw_string_ostream error_stream(error_msg);
    if (verifyModule(*module, &error_stream)) {
        std::cerr << "Module verification failed: " << error_msg << std::endl;
        module->print(errs(), nullptr);
        throw std::runtime_error("Invalid LLVM module");
    }

    // Apply LLVM IR optimization passes when -O1/-O2/-O3 is requested.
    // Default is -O0 so interactive REPL / -e stays fast.
    const int jit_opt_level = eshkol_get_optimization_level();
    if (jit_opt_level > 0) {
        if (module->getDataLayout().isDefault()) {
            module->setDataLayout(jit_->getDataLayout());
        }
        llvm::OptimizationLevel opt_level = llvm::OptimizationLevel::O2;
        if (jit_opt_level == 1) {
            opt_level = llvm::OptimizationLevel::O1;
        } else if (jit_opt_level >= 3) {
            opt_level = llvm::OptimizationLevel::O3;
        }

        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;

        llvm::PassInstrumentationCallbacks PIC;
        llvm::StandardInstrumentations SI(module->getContext(), /*DebugLogging=*/false);
        SI.registerCallbacks(PIC, &MAM);

        llvm::PassBuilder PB(nullptr, llvm::PipelineTuningOptions(), std::nullopt, &PIC);
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

        llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(opt_level);
        MPM.run(*module, MAM);
    }

    // DEBUG: Dump module IR or DataLayout info
    if (getenv("ESHKOL_DUMP_REPL_IR")) {
        module->print(errs(), nullptr);
    }
    if (getenv("ESHKOL_DEBUG_DL")) {
        std::cerr << "[REPL] Module DataLayout: " << module->getDataLayoutStr() << std::endl;
#if LLVM_VERSION_MAJOR >= 21
        std::cerr << "[REPL] Module Triple: " << module->getTargetTriple().str() << std::endl;
#else
        std::cerr << "[REPL] Module Triple: " << module->getTargetTriple() << std::endl;
#endif
        std::cerr << "[REPL] LLJIT DataLayout: " << jit_->getDataLayout().getStringRepresentation() << std::endl;
    }

    // Wrap module with its OWN context (each module gets its own ThreadSafeContext).
    // This is LLVM's recommended ORC JIT pattern — module and context must match.
    auto ts_ctx = orc::ThreadSafeContext(std::move(module_context));
    auto tsm = ThreadSafeModule(std::move(module), ts_ctx);

    // Create a fresh ResourceTracker for this module so that if any of the
    // symbols it defines get redefined in a future REPL eval, we can cleanly
    // evict this entire module via tracker->remove(). Without a tracker,
    // addIRModule uses the JITDylib's default resource set and we lose the
    // ability to unload.
    auto& main_jd_for_tracker = jit_->getMainJITDylib();
    auto module_tracker = main_jd_for_tracker.createResourceTracker();

    auto err = jit_->addIRModule(module_tracker, std::move(tsm));
    if (err) {
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Failed to add module to JIT: " << err_msg << std::endl;
        throw std::runtime_error("Failed to add module to JIT");
    }

    // ORC does not reliably run this Eshkol-specific worker-registration
    // initializer for REPL snippets. If the just-added module generated
    // parallel-map workers, register them before the entry function runs.
    if (!parallel_initializer.empty()) {
        if (auto pw_init = jit_->lookup(parallel_initializer)) {
            using PWInitFn = void (*)(void);
            auto fn = reinterpret_cast<PWInitFn>(pw_init->getValue());
            fn();
        } else {
            const std::string detail = toString(pw_init.takeError());
            if (auto remove_error = module_tracker->remove()) {
                consumeError(std::move(remove_error));
            }
            throw std::runtime_error(
                "failed to resolve JIT parallel worker initializer " +
                parallel_initializer + ": " + detail);
        }
    }

    // Register the tracker for every top-level symbol this module defines so
    // future redefinitions can cleanly evict it.
    for (const auto& name : redefined_symbol_names) {
        symbol_trackers_[name] = module_tracker;
    }

    // STEP 3: Update (or create) forward reference pointer slots so they point
    // at the real function addresses we just materialized in the JIT.
    //
    // For first-time definitions, the slot doesn't exist yet — STEP 2 only
    // creates slots for *external* references. So we may need to allocate the
    // slot here and register it as an absolute symbol (so future modules that
    // reference __repl_fwd_<X> can resolve against this address).
    for (const auto& [ptr_name, func_name] : forward_ref_updates) {
        auto func_symbol = jit_->lookup(func_name);
        if (!func_symbol) {
            consumeError(func_symbol.takeError());
            std::cerr << "Warning: Could not resolve forward reference to " << func_name << std::endl;
            continue;
        }

        void* func_addr = func_symbol->toPtr<void*>();

        auto it = forward_ref_slots_.find(ptr_name);
        if (it != forward_ref_slots_.end()) {
            // Slot already exists (created earlier by STEP 2 for this or a prior
            // module). Update in place — any prior caller that loaded the slot
            // address gets the new function pointer on its next call.
            *it->second = func_addr;
        } else {
            // First definition of this REPL user function. Allocate the slot,
            // initialise it with the new function, and define the slot's address
            // as an absolute JIT symbol. This satisfies both the current module's
            // freshly-stripped external reference and any future module's
            // external reference to __repl_fwd_<X>.
            void** ptr_slot = new void*;
            *ptr_slot = func_addr;
            forward_ref_slots_[ptr_name] = ptr_slot;

            orc::SymbolMap stub_symbol;
            stub_symbol[jit_->mangleAndIntern(ptr_name)] = {
                orc::ExecutorAddr::fromPtr(ptr_slot),
                JITSymbolFlags::Exported
            };
            auto& main_dylib = jit_->getMainJITDylib();
            if (auto err = main_dylib.define(orc::absoluteSymbols(stub_symbol))) {
                consumeError(std::move(err));
            }
        }
        pending_forward_refs_.erase(ptr_name);
    }
}

/**
 * @brief Resolves @p name to its runtime address, checking the local symbol-table cache before falling back to a JIT lookup.
 * @return The symbol's address, or 0 if @p name could not be resolved (not an error — callers handle this case).
 */
uint64_t ReplJITContext::lookupSymbol(const std::string& name) {
    if (!jit_) {
        initializeJIT();
    }

    // First check our local symbol table
    auto it = symbol_table_.find(name);
    if (it != symbol_table_.end()) {
        return it->second;
    }

    // Look up in JIT
    auto symbol = jit_->lookup(name);
    if (!symbol) {
        // Symbol not found - this is OK, caller will handle
        consumeError(symbol.takeError());
        return 0;
    }

    uint64_t address = symbol->getValue();

    // Cache in symbol table
    symbol_table_[name] = address;

    return address;
}

/**
 * @brief Checks whether @p name is already known to the REPL, searching the local symbol table, pending-lambda/global registries, and finally the live JIT.
 */
bool ReplJITContext::isSymbolDefined(const std::string& name) {
    if (!jit_) {
        initializeJIT();
    }

    // Check our local symbol table first
    if (symbol_table_.find(name) != symbol_table_.end()) {
        return true;
    }

    // Check defined lambdas (these are pre-registered before JIT compilation)
    if (defined_lambdas_.find(name) != defined_lambdas_.end()) {
        return true;
    }

    // Check defined globals
    if (defined_globals_.find(name) != defined_globals_.end()) {
        return true;
    }

    // Try looking up in JIT (this covers symbols that might have been
    // registered via other means)
    auto symbol = jit_->lookup(name);
    if (symbol) {
        return true;
    }
    consumeError(symbol.takeError());

    return false;
}

/**
 * @brief Registers @p name -> @p address in both the local symbol-table cache and the JIT's main dylib, so later modules can link against it.
 *
 * Applies the target's global symbol-name mangling (e.g. a leading `_` on
 * Darwin) before defining the absolute symbol in the JIT.
 */
void ReplJITContext::registerSymbol(const std::string& name, uint64_t address) {
    if (!jit_) {
        initializeJIT();
    }

    symbol_table_[name] = address;

    // Also register in JIT dylib so subsequent modules can link against it
    orc::SymbolMap symbols;
    auto& ES = jit_->getExecutionSession();

    // Get the platform-specific mangled name
    // On macOS/Darwin, this adds a leading underscore
    auto& DL = jit_->getDataLayout();
    std::string mangled = name;
    if (DL.getGlobalPrefix()) {
        mangled = std::string(1, DL.getGlobalPrefix()) + name;
    }

    auto mangled_symbol = ES.intern(mangled);
    symbols[mangled_symbol] = {
        orc::ExecutorAddr::fromPtr(reinterpret_cast<void*>(address)),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

    auto& main_dylib = jit_->getMainJITDylib();
    auto err = main_dylib.define(orc::absoluteSymbols(symbols));
    if (err) {
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Warning: Failed to register symbol " << mangled << " in JIT: " << err_msg << std::endl;
    }
}

/**
 * @brief Marks @p var_name as pending a lambda binding, before the lambda's compiled name/arity are known.
 *
 * Records a placeholder entry ("" name, 0 arity) in defined_lambdas_; the
 * real function name and arity are filled in once the corresponding module
 * has been compiled and inspected.
 */
void ReplJITContext::registerLambdaVar(const std::string& var_name) {
    // Mark that this variable will hold a lambda
    // The actual lambda function name and arity will be discovered after compilation
    // For now, just mark it as pending - we'll fill in the details after seeing the module
    defined_lambdas_[var_name] = {"", 0};  // Empty name and 0 arity means "pending"
}

/**
 * @brief Locates the precompiled stdlib.o object file.
 *
 * Resolution goes through the shared, location-major install roots
 * (platform::install_library_roots): $ESHKOL_LIB_DIR, then the directory
 * holding this executable's real path and its ../lib{,/eshkol}, then the
 * working directory's build trees, then the system prefixes. The driver's
 * run-cache key fingerprints the same resolution (eshkol-run.cpp
 * findBuildArtifact), so the cache can never be keyed on a different copy
 * than the one loaded here.
 *
 * @return The resolved path, or an empty string if no root carries it.
 */
static std::string findStdlibObject() {
    return eshkol::stdlib_identity::resolve_artifact(
        platform::install_library_roots(), "stdlib.o").path;
}

/**
 * @brief Checks that a precompiled object was built against this object ABI.
 *
 * The link-time guard in inc/eshkol/abi_fingerprint.h catches a mixed *link*.
 * It cannot catch a mixed *load*: an object added to a running JIT that already
 * defines the runtime's guard symbol resolves against whatever is in the
 * process, and ORC materialises lazily, so an object built against the other
 * header layout can sit in the dylib and only misbehave later — or, worse,
 * never fail loudly at all, because the sites that read a header do not consult
 * a symbol. Reading the object's own symbol table is the one check available
 * before any of its code runs.
 *
 * Every module the compiler emits carries a reference to the guard symbol,
 * whose name spells the layout it was built for. So the object states its ABI,
 * and disagreement is decidable here rather than being discovered as wrong
 * arithmetic somewhere downstream.
 *
 * @param buffer The object file's bytes.
 * @param foreign Set to the guard symbol the object actually names, when it
 *        names one that is not ours.
 * @return true if the object may be loaded by the ABI check: it either names
 *         this build's guard symbol or names none. The stdlib identity check
 *         runs separately and rejects unstamped stdlib objects before load.
 */
static bool objectMatchesRunningAbi(llvm::MemoryBufferRef buffer,
                                    std::string& foreign) {
    static constexpr llvm::StringRef kGuardPrefix = "eshkol_object_abi_v";
    const llvm::StringRef expected(static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));

    auto obj_or_err = llvm::object::ObjectFile::createObjectFile(buffer);
    if (!obj_or_err) {
        // Not a readable object; the loader below will report its own error.
        consumeError(obj_or_err.takeError());
        return true;
    }

    for (const llvm::object::SymbolRef& sym : (*obj_or_err)->symbols()) {
        auto name_or_err = sym.getName();
        if (!name_or_err) {
            consumeError(name_or_err.takeError());
            continue;
        }
        llvm::StringRef name = *name_or_err;
        // Mach-O prefixes global symbols with an underscore; compare on the
        // payload rather than requiring the caller to know the platform.
        name.consume_front("_");
        if (!name.starts_with(kGuardPrefix)) {
            continue;
        }
        if (name == expected) {
            return true;
        }
        foreign = name.str();
        return false;
    }
    return true;
}

/**
 * @brief Locates the precompiled stdlib.bc bitcode file.
 *
 * Same shared, location-major roots as findStdlibObject() — the JIT must load
 * the bitcode belonging to the install whose compiler is running, not a copy
 * left in a system prefix by an older one.
 *
 * @return The resolved path, or an empty string if no root carries it.
 */
static std::string findStdlibBitcode() {
    return eshkol::stdlib_identity::resolve_artifact(
        platform::install_library_roots(), "stdlib.bc").path;
}

// Discover and register stdlib symbols dynamically from .bc metadata.
// No hardcoded function lists — iterates the bitcode module's IR to find
// all exported functions (names + arities) and _sexpr globals.
/**
 * @brief Discovers all stdlib functions and data globals by parsing stdlib.bc's IR, and registers them with the REPL's compiler-visible symbol tables.
 *
 * When stdlib.bc is available, iterates every non-declaration,
 * non-internal-linkage function to register
 * its name/arity (via eshkol_repl_register_function() and
 * defined_lambdas_/registered_lambdas_), reading back the `eshkol-variadic`
 * function attribute where present so REPL callers know how many trailing
 * arguments to cons into a rest list. It also registers `_sexpr` metadata
 * globals and externally linked `eshkol_tagged_value`-typed data globals
 * (top-level `(define name expr)` bindings) so codegen does not attempt to
 * redefine them and so closures capturing those names can resolve them. Uses
 * bitcode (not the precompiled object) specifically because it preserves
 * original (unscalarized) IR types, giving accurate arities. Falls back to a
 * warning if stdlib.bc is unavailable, in which case stdlib symbol discovery
 * is disabled.
 */
namespace {

struct StdlibSymbolManifest {
    std::vector<std::pair<std::string, size_t>> functions;
    std::vector<std::pair<std::string, size_t>> variadics;
    std::vector<std::string> globals;
};

static std::filesystem::path stdlibJitCacheBasePath(
    const std::string& bc_path, uint64_t content_hash) {
    std::string triple = llvm::sys::getProcessTriple();
    for (char& c : triple) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    std::filesystem::path bc_fs(bc_path);
    return bc_fs.parent_path() /
           ("stdlib-jit-v5-" + llvm::utohexstr(content_hash) + "-" +
            triple + "-" + ESHKOL_OBJECT_ABI_CACHE_TAG);
}

static bool readStdlibSymbolManifest(const std::filesystem::path& cache_path,
                                     StdlibSymbolManifest& out) {
    std::ifstream in(cache_path);
    if (!in.is_open()) return false;

    std::string header;
    if (!std::getline(in, header)) return false;
    const std::string expected_header =
        std::string("ESHKOL_STDLIB_SYMS_V1 ") + ESHKOL_STDLIB_IDENTITY_SYMBOL;
    if (header != expected_header) return false;

    out.functions.clear();
    out.variadics.clear();
    out.globals.clear();

    bool saw_end = false;
    size_t expected_funcs = 0, expected_globals = 0, expected_variadics = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line.size() > 2 && line[0] == 'F' && line[1] == ' ') {
            size_t sp = line.find(' ', 2);
            if (sp == std::string::npos || sp + 1 >= line.size()) return false;
            try {
                size_t arity = std::stoull(line.substr(2, sp - 2));
                out.functions.emplace_back(line.substr(sp + 1), arity);
            } catch (...) {
                return false;
            }
        } else if (line.size() > 2 && line[0] == 'V' && line[1] == ' ') {
            size_t sp = line.find(' ', 2);
            if (sp == std::string::npos || sp + 1 >= line.size()) return false;
            try {
                size_t fixed_params = std::stoull(line.substr(2, sp - 2));
                out.variadics.emplace_back(line.substr(sp + 1), fixed_params);
            } catch (...) {
                return false;
            }
        } else if (line.size() > 2 && line[0] == 'G' && line[1] == ' ') {
            out.globals.push_back(line.substr(2));
        } else if (line.rfind("END ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            if (!(iss >> expected_funcs >> expected_globals >> expected_variadics)) {
                return false;
            }
            saw_end = true;
            break;
        } else {
            return false;
        }
    }

    return saw_end &&
           out.functions.size() == expected_funcs &&
           out.globals.size() == expected_globals &&
           out.variadics.size() == expected_variadics;
}

static void writeStdlibSymbolManifest(const std::filesystem::path& cache_path,
                                      const StdlibSymbolManifest& manifest) {
    SmallString<256> tmp_path;
    int tmp_fd = -1;
    if (sys::fs::createUniqueFile(cache_path.string() + ".%%%%%%.tmp", tmp_fd, tmp_path)) {
        return;
    }
    {
        raw_fd_ostream os(tmp_fd, true);
        os << "ESHKOL_STDLIB_SYMS_V1 " << ESHKOL_STDLIB_IDENTITY_SYMBOL << "\n";
        for (const auto& [name, arity] : manifest.functions) {
            os << "F " << arity << " " << name << "\n";
        }
        for (const auto& [name, fixed_params] : manifest.variadics) {
            os << "V " << fixed_params << " " << name << "\n";
        }
        for (const auto& name : manifest.globals) {
            os << "G " << name << "\n";
        }
        os << "END " << manifest.functions.size() << " "
           << manifest.globals.size() << " " << manifest.variadics.size() << "\n";
        os.flush();
        if (!os.has_error()) {
            os.close();
            std::error_code ec;
            std::filesystem::rename(tmp_path.c_str(), cache_path, ec);
        } else {
            os.clear_error();
            os.close();
        }
    }
    sys::fs::remove(tmp_path);
}

} // namespace

void ReplJITContext::registerStdlibSymbols() {
    auto apply_manifest = [this](const StdlibSymbolManifest& manifest) {
        for (const auto& [name, arity] : manifest.functions) {
            eshkol_repl_register_function(name.c_str(), 0, arity);
            defined_lambdas_[name] = {name, arity};
            registered_lambdas_.insert(name);
        }
        for (const auto& [name, fixed_params] : manifest.variadics) {
            eshkol_repl_register_variadic_function(name.c_str(), fixed_params, true);
        }
        for (const auto& name : manifest.globals) {
            eshkol_repl_register_symbol(name.c_str(), 0);
            defined_globals_.insert(name);
        }
    };

    // Dynamic discovery: use sidecar symbol-manifest cache keyed by stdlib.bc
    // content hash + target triple + ABI tag so cached JIT startups skip
    // parsing stdlib.bc completely. On cache miss, lazily parse stdlib.bc
    // (headers/declarations/globals only — no function body materialization)
    // and populate the sidecar manifest atomically.
    std::string bc_path = findStdlibBitcode();
    if (!bc_path.empty()) {
        auto buf_or_err = MemoryBuffer::getFile(bc_path);
        if (buf_or_err) {
            const uint64_t content_hash = llvm::xxh3_64bits((*buf_or_err)->getBuffer());
            std::filesystem::path syms_cache =
                stdlibJitCacheBasePath(bc_path, content_hash).string() + "-syms.cache";

            StdlibSymbolManifest manifest;
            std::error_code ec;
            if (std::filesystem::exists(syms_cache, ec) &&
                readStdlibSymbolManifest(syms_cache, manifest)) {
                apply_manifest(manifest);
                std::cerr << "[REPL] Discovered " << manifest.functions.size()
                          << " functions, " << manifest.globals.size()
                          << " globals, " << manifest.variadics.size()
                          << " variadic entries from stdlib symbol cache"
                          << std::endl;
                return;
            }

            auto ctx = std::make_unique<LLVMContext>();
            auto mod_or_err = getLazyBitcodeModule(
                buf_or_err->get()->getMemBufferRef(), *ctx,
                /*ShouldLazyLoadMetadata=*/true);
            if (mod_or_err) {
                Module& mod = **mod_or_err;

                for (auto& F : mod) {
                    if (F.isDeclaration()) continue;
                    if (F.hasInternalLinkage()) continue;
                    std::string name = F.getName().str();
                    // Skip internal compiler-generated names
                    if (name.rfind("__eshkol_", 0) == 0) continue;
                    if (name.rfind("lambda_", 0) == 0) continue;
                    if (name == "main") continue;

                    size_t arity = F.arg_size();
                    manifest.functions.emplace_back(name, arity);

                    // Scheme-level variadic signature is erased from the IR
                    // (make-list, partial, log-info, etc. all lower to a single
                    // tagged_value arg — indistinguishable from a 1-arg fixed
                    // function at the bitcode level). The compiler writes
                    // fixed-param count into the "eshkol-variadic" string
                    // attribute when the define lowers; read it back here so a
                    // REPL caller crossing from user code into precompiled
                    // stdlib knows to cons surplus args into a rest list. Skip
                    // this step and e.g. `(make-list 3 'x)` silently packs the
                    // second arg as the whole args list and `(cdr args)` in
                    // the stdlib body reads garbage.
                    if (F.hasFnAttribute("eshkol-variadic")) {
                        auto attr = F.getFnAttribute("eshkol-variadic");
                        size_t fixed_params = 0;
                        try {
                            fixed_params = std::stoul(attr.getValueAsString().str());
                        } catch (...) {
                            fixed_params = 0;
                        }
                        manifest.variadics.emplace_back(name, fixed_params);
                    }
                }

                for (auto& G : mod.globals()) {
                    std::string name = G.getName().str();
                    if (name.empty()) continue;

                    // _sexpr globals: int64 alias to S-expression metadata.
                    // Registered so codegen doesn't redefine them.
                    if (name.size() > 6 && name.compare(name.size() - 6, 6, "_sexpr") == 0) {
                        manifest.globals.push_back(name);
                        continue;
                    }

                    // Tagged-value data globals: top-level `(define name expr)`
                    // where `expr` is a value (not a lambda) lowers to a
                    // GlobalVariable of type `eshkol_tagged_value`. Without
                    // this registration, references to such names from inside
                    // a `delay`-generated lambda or any free-var-captured
                    // closure body fall through to the "Undefined variable"
                    // error in lib/backend/llvm_codegen.cpp:7518 — the codegen
                    // path that emits an external GlobalVariable load (~7480)
                    // is gated on g_repl_symbol_addresses containing the name.
                    //
                    // Discovered while implementing SRFI 41 streams (#174):
                    // `stream-null` is the empty stream, defined as a plain
                    // value at module top level. `(stream-cons head (delay
                    // stream-null))` failed because `stream-null` inside the
                    // delay's lambda was not findable.
                    if (G.hasInternalLinkage() || G.hasPrivateLinkage()) continue;
                    if (name.rfind("__eshkol_", 0) == 0) continue;
                    if (name.rfind("llvm.", 0) == 0) continue;

                    llvm::Type* gt = G.getValueType();
                    if (gt && gt->isStructTy()) {
                        auto* st = llvm::cast<llvm::StructType>(gt);
                        if (st->hasName() && st->getName() == "eshkol_tagged_value") {
                            manifest.globals.push_back(name);
                        }
                    }
                }

                apply_manifest(manifest);
                writeStdlibSymbolManifest(syms_cache, manifest);

                std::cerr << "[REPL] Discovered " << manifest.functions.size() << " functions, "
                          << manifest.globals.size() << " globals, "
                          << manifest.variadics.size() << " variadic entries "
                          << "from stdlib.bc" << std::endl;
                return;
            } else {
                consumeError(mod_or_err.takeError());
            }
        }
    }

    // Fallback: if .bc not available, we can't discover symbols dynamically.
    // This means tryResolveReplFunction won't find stdlib symbols.
    std::cerr << "Warning: stdlib.bc not found — stdlib symbol discovery unavailable" << std::endl;
}

/**
 * @brief Loads the Eshkol standard library into the JIT session, trying progressively slower fallback paths until one succeeds.
 *
 * Idempotent (returns true immediately if already loaded). Tries, in order:
 * (1) a cached, JIT-ABI-matched stdlib object file keyed on a content hash of
 * stdlib.bc plus the target triple — emitted once with the exact
 * TargetMachine configuration (host CPU, PIC, platform-correct code model,
 * CodeGenOptLevel::None, and per-function/data sections where Branch26 range
 * extension requires them) the JIT itself uses, then added via addObjectFile() on every
 * subsequent run to skip SelectionDAG entirely; (2) parsing stdlib.bc
 * directly and adding it as an ORC IR module, keeping stdlib in the same
 * compilation pipeline as REPL-compiled code so aggregate tagged-value
 * arguments use a consistent ABI; (3) the legacy precompiled stdlib.o via
 * addObjectFile() for installations that have not shipped stdlib.bc; and
 * (4) JIT-compiling the stdlib from source via loadModule() only when no
 * precompiled artifact was found. A found incompatible or unreadable artifact
 * returns an LLVM error instead of falling through to source. On success,
 * registers stdlib symbols
 * (registerStdlibSymbols()) and explicitly invokes
 * `__eshkol_lib_init__`/`__eshkol_init_parallel_workers` since ORC does not
 * reliably run Eshkol's library/global-ctor initializers for REPL preloads.
 * @return success if loaded (or already loaded); an LLVM error for an
 *         incompatible/unreadable artifact or failed source fallback.
 */
llvm::Error ReplJITContext::loadStdlib() {
    if (stdlib_loaded_) {
        return llvm::Error::success();  // Already loaded — idempotent.
    }

    if (!jit_) {
        initializeJIT();
    }

    auto run_stdlib_initializers = [this](const std::string& source_path) {
        // Run the stdlib module-level initializer. Compiled binaries call
        // __eshkol_lib_init__(arena) from main() to populate every module-local
        // define (e.g. core.data.base64's base64-chars alphabet, core.json's
        // JSON_SPACE, core.testing's counters). ORC does not call this Eshkol
        // library initializer for REPL preloads, so invoke it explicitly with
        // the shared REPL arena.
        if (auto lib_init = jit_->lookup("__eshkol_lib_init__")) {
            using LibInitFn = void (*)(void*);
            auto fn = reinterpret_cast<LibInitFn>(lib_init->getValue());
            fn(shared_arena_);
        } else {
            consumeError(lib_init.takeError());
            std::cerr << "[REPL] Warning: stdlib loaded from " << source_path
                      << " but __eshkol_lib_init__ was not found — module "
                         "constants remain zero-initialised."
                      << std::endl;
        }

        // __eshkol_init_parallel_workers is emitted into llvm.global_ctors,
        // but REPL stdlib loading has historically not relied on ORC ctor
        // execution. Call it explicitly so the parallel runtime sees the same
        // worker registrations regardless of whether stdlib came from bitcode,
        // an object file, or a future loader path.
        auto pw_init = jit_->lookup(eshkol::kJitStdlibParallelInitializer);
        if (!pw_init) {
            consumeError(pw_init.takeError());
            // Legacy AOT objects on ELF/Mach-O expose the original name.
            pw_init = jit_->lookup("__eshkol_init_parallel_workers");
        }
        if (pw_init) {
            using PWInitFn = void (*)(void);
            auto fn = reinterpret_cast<PWInitFn>(pw_init->getValue());
            fn();
        } else {
            consumeError(pw_init.takeError());
        }
    };

    // === Fast path #0: cached, JIT-ABI-matched stdlib OBJECT ===
    // SelectionDAG codegen of the ~55 MB stdlib IR dominates every COLD `-r` run
    // (~58 s, profiler-confirmed) and is repeated whenever the per-program
    // run-cache is forfeited — e.g. any program that `(require ...)`s an edited
    // user module. We emit the stdlib object ONCE (keyed on stdlib.bc content +
    // target triple) and `addObjectFile` it on every later run: no IR parse, no
    // cross-context clone, no SelectionDAG.
    //
    // Why this is ABI-safe where the legacy AOT stdlib.o was not: we emit with
    // the EXACT TargetMachine config the JIT uses for user code (host CPU, PIC,
    // the platform-correct code model, and CodeGenOptLevel::None). The historic 3-arg corruption
    // came from an OptLevel/scalarization mismatch vs the JIT — matching it here
    // removes that boundary. And addObjectFile -> JITLink inserts AArch64
    // Branch26 range-extension stubs, the cross-platform fix (Mach-O/ELF/COFF)
    // for "relocation target out of range" once stdlib outgrows ±128 MB.
    {
        std::string bc_path = findStdlibBitcode();
        if (!bc_path.empty()) {
            if (auto bc_buf = MemoryBuffer::getFile(bc_path)) {
                // A cache entry is derived from this bitcode, so reject foreign
                // bitcode before either creating or reusing its object cache.
                // Use lazy bitcode loading: the identity global lives at module
                // level, so no function bodies need to be materialized.
                auto identity_ctx = std::make_unique<LLVMContext>();
                auto identity_mod = getLazyBitcodeModule(
                    (*bc_buf)->getMemBufferRef(), *identity_ctx,
                    /*ShouldLazyLoadMetadata=*/true);
                std::string bc_identity;
                const bool bc_identity_ok = identity_mod &&
                    eshkol::stdlib_identity::matches_module(
                        **identity_mod, bc_identity);
                if (!bc_identity_ok) {
                    std::string reason = bc_identity;
                    if (!identity_mod) reason = toString(identity_mod.takeError());
                    return llvm::createStringError(
                        llvm::errc::invalid_argument,
                        "rejecting stdlib.bc %s: %s; expected %s",
                        bc_path.c_str(),
                        reason.empty() ? "unreadable bitcode" : reason.c_str(),
                        static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                } else {
                    uint64_t content_hash = llvm::xxh3_64bits((*bc_buf)->getBuffer());
                    std::string triple = llvm::sys::getProcessTriple();
                    for (char& c : triple)
                        if (c == '/' || c == '\\' || c == ':') c = '_';
                    std::filesystem::path bc_fs(bc_path);
                    // Bump the version tag whenever the emit config below changes
                    // (code model, sections, opt level, or external-data import
                    // lowering) so an existing cached object built with a different
                    // contract is not reused.
                    //
                    // The object ABI is part of that contract and is named
                    // explicitly. It is tempting to argue it is already covered:
                    // flipping the layout rebuilds stdlib.bc, whose content hash is
                    // in the key. But that only holds where stdlib.bc is rebuilt.
                    // An installation that ships a prebuilt stdlib.bc and changes
                    // only the runtime keeps the same content hash and the same
                    // triple, and would be handed back an object compiled for the
                    // other header layout — which links, runs, and reads the wrong
                    // bytes. The tag comes from the same four numbers as the link
                    // guard, so it renames itself when the layout moves.
                    // v5 exports the JIT worker initializer; a v4 Windows object
                    // cannot satisfy LLJIT's explicit registration lookup.
                    std::filesystem::path cache_o =
                        bc_fs.parent_path() /
                        ("stdlib-jit-v5-" + llvm::utohexstr(content_hash) + "-" +
                         triple + "-" + ESHKOL_OBJECT_ABI_CACHE_TAG + ".o");

                    std::error_code ec;
                    bool have_obj = std::filesystem::exists(cache_o, ec);
                    if (!have_obj) {
                        auto emit_ctx = std::make_unique<LLVMContext>();
                        auto emit_mod =
                            parseBitcodeFile((*bc_buf)->getMemBufferRef(), *emit_ctx);
                        if (emit_mod) {
                            auto emit_jtmb = orc::JITTargetMachineBuilder::detectHost();
                            if (emit_jtmb) {
                                configure_jit_target_machine_builder(*emit_jtmb);
                                if (auto emit_tm = emit_jtmb->createTargetMachine()) {
                                    (*emit_mod)->setDataLayout(
                                        (*emit_tm)->createDataLayout());
                                    (*emit_mod)->setTargetTriple(
                                        (*emit_tm)->getTargetTriple());
                                    eshkol::prepare_jit_module_for_target(
                                        **emit_mod, (*emit_tm)->getTargetTriple());
                                    eshkol::expose_jit_parallel_initializer(
                                        **emit_mod,
                                        eshkol::kJitStdlibParallelInitializer);
                                    // Each process owns its temporary inode. A shared
                                    // .tmp lets another writer truncate a published object.
                                    SmallString<256> tmp_o;
                                    int tmp_fd = -1;
                                    std::error_code wec = sys::fs::createUniqueFile(
                                        cache_o.string() + ".%%%%%%.tmp", tmp_fd, tmp_o);
                                    if (!wec) {
                                        raw_fd_ostream os(tmp_fd, true);
                                        legacy::PassManager pm;
                                        bool emitted = !(*emit_tm)->addPassesToEmitFile(
                                                pm, os, nullptr,
                                                CodeGenFileType::ObjectFile);
                                        if (emitted) {
                                            pm.run(**emit_mod);
                                            os.flush();
                                        }
                                        os.close();
                                        if (emitted && !os.has_error()) {
                                                std::filesystem::rename(
                                                    tmp_o.c_str(), cache_o, ec);
                                                // Another process may have published first.
                                                have_obj = std::filesystem::exists(cache_o, ec);
                                        } else if (os.has_error()) {
                                            os.clear_error();
                                        }
                                        sys::fs::remove(tmp_o);
                                    }
                                } else {
                                    consumeError(emit_tm.takeError());
                                }
                            } else {
                                consumeError(emit_jtmb.takeError());
                            }
                        } else {
                            consumeError(emit_mod.takeError());
                        }
                    }

                    if (have_obj) {
                        auto obj_buf = MemoryBuffer::getFile(cache_o.string());
                        if (!obj_buf) {
                            return llvm::createStringError(
                                obj_buf.getError(),
                                "rejecting cached stdlib object %s: could not read object",
                                cache_o.string().c_str());
                        }
                        {
                            // Belt to the key's braces. The tag above keeps a
                            // foreign-ABI object from being *named*; this keeps one
                            // from being *loaded* if it is reached by any other
                            // route (a hand-copied cache dir, a partially upgraded
                            // install). Cheap, and the failure it prevents is
                            // silent.
                            std::string foreign;
                            std::string cached_identity;
                            const bool identity_ok =
                                eshkol::stdlib_identity::matches_object(
                                    (*obj_buf)->getMemBufferRef(), cached_identity);
                            if (!identity_ok) {
                                return llvm::createStringError(
                                    llvm::errc::invalid_argument,
                                    "rejecting cached stdlib object %s: %s; expected %s",
                                    cache_o.string().c_str(), cached_identity.c_str(),
                                    static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                            }
                            if (!objectMatchesRunningAbi(
                                    (*obj_buf)->getMemBufferRef(), foreign)) {
                                return llvm::createStringError(
                                    llvm::errc::invalid_argument,
                                    "rejecting cached stdlib object %s built for a different object ABI (%s, this build is %s)",
                                    cache_o.string().c_str(), foreign.c_str(),
                                    static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));
                            }
                        }
                        {
                            auto& dylib = jit_->getMainJITDylib();
                            if (auto err =
                                    jit_->addObjectFile(dylib, std::move(*obj_buf))) {
                                consumeError(std::move(err));  // fall through to IR path
                            } else {
                                registerStdlibSymbols();
                                run_stdlib_initializers(cache_o.string());
                                std::cerr << "[REPL] Loaded stdlib from cached object: "
                                          << cache_o.string() << std::endl;
                                stdlib_loaded_ = true;
                                return llvm::Error::success();
                            }
                        }
                    }
                }
            }
        }
    }

    // Preferred fast path: load precompiled stdlib.bc as an ORC IR module.
    // Eshkol's internal function ABI passes tagged values by LLVM aggregate
    // value. Keeping stdlib in the same ORC IR compilation pipeline as later
    // REPL batches avoids the object-file ABI boundary that corrupts 3-arg
    // stdlib calls such as `(fold + 0 xs)` on arm64.
    std::string stdlib_bc_path = findStdlibBitcode();
    if (!stdlib_bc_path.empty()) {
        auto buffer_or_err = MemoryBuffer::getFile(stdlib_bc_path);
        if (!buffer_or_err) {
            return llvm::createStringError(
                buffer_or_err.getError(), "cannot read stdlib.bc %s",
                stdlib_bc_path.c_str());
        }
        {
            auto module_context = std::make_unique<LLVMContext>();
            auto mod_or_err = parseBitcodeFile(
                buffer_or_err->get()->getMemBufferRef(), *module_context);
            if (!mod_or_err) {
                return llvm::createStringError(
                    llvm::errc::invalid_argument, "cannot parse stdlib.bc %s: %s",
                    stdlib_bc_path.c_str(), toString(mod_or_err.takeError()).c_str());
            }
            {
                std::unique_ptr<Module> stdlib_module = std::move(*mod_or_err);
                std::string found_identity;
                if (!eshkol::stdlib_identity::matches_module(
                        *stdlib_module, found_identity)) {
                    return llvm::createStringError(
                        llvm::errc::invalid_argument,
                        "rejecting stdlib.bc %s: %s; expected %s",
                        stdlib_bc_path.c_str(), found_identity.c_str(),
                        static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                } else {
                    if (stdlib_module->getDataLayout().isDefault()) {
                        stdlib_module->setDataLayout(jit_->getDataLayout());
                    }
                    eshkol::prepare_jit_module_for_target(
                        *stdlib_module, jit_->getTargetTriple());
                    eshkol::expose_jit_parallel_initializer(
                        *stdlib_module, eshkol::kJitStdlibParallelInitializer);

                    auto ts_ctx = orc::ThreadSafeContext(std::move(module_context));
                    auto tsm = ThreadSafeModule(std::move(stdlib_module), ts_ctx);
                    if (auto err = jit_->addIRModule(std::move(tsm))) {
                        std::string err_msg;
                        raw_string_ostream err_stream(err_msg);
                        err_stream << err;
                        std::cerr << "Warning: Failed to load stdlib.bc (" << err_msg
                                  << "), falling back to stdlib.o" << std::endl;
                    } else {
                        registerStdlibSymbols();
                        run_stdlib_initializers(stdlib_bc_path);
                        std::cerr << "[REPL] Loaded stdlib bitcode from: "
                                  << stdlib_bc_path << std::endl;
                        stdlib_loaded_ = true;
                        return llvm::Error::success();
                    }
                }
            }
        }
    }

    // Object fallback: load a matching precompiled stdlib.o when a package
    // carries the identity marker but omits stdlib.bc. A found incompatible or
    // unreadable object is fatal; source compilation is used only when no
    // precompiled artifact exists.
    std::string stdlib_obj_path = findStdlibObject();
    if (!stdlib_obj_path.empty()) {
        auto buffer_or_err = MemoryBuffer::getFile(stdlib_obj_path);
        if (!buffer_or_err) {
            return llvm::createStringError(
                buffer_or_err.getError(), "cannot read stdlib.o %s",
                stdlib_obj_path.c_str());
        }
        // This path has no cache key to carry the ABI: it loads whatever
        // stdlib.o the install roots resolve to. That is precisely the
        // arrangement in which a stale artifact survives an ABI change — the
        // file name says nothing about the layout it was compiled for, and
        // nothing else on this path checks. So the object is asked directly,
        // and a mismatch returns an error before loading.
        std::string foreign;
        std::string found_identity;
        if (!eshkol::stdlib_identity::matches_object(
                (*buffer_or_err)->getMemBufferRef(), found_identity)) {
            return llvm::createStringError(
                llvm::errc::invalid_argument,
                "rejecting stdlib.o %s: %s; expected %s",
                stdlib_obj_path.c_str(), found_identity.c_str(),
                static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
        }
        if (!objectMatchesRunningAbi((*buffer_or_err)->getMemBufferRef(), foreign)) {
            return llvm::createStringError(
                llvm::errc::invalid_argument,
                "rejecting stdlib.o %s built for a different object ABI (%s, this build is %s)",
                stdlib_obj_path.c_str(), foreign.c_str(),
                static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));
        }
        {
            auto& main_dylib = jit_->getMainJITDylib();
            auto err = jit_->addObjectFile(main_dylib, std::move(*buffer_or_err));
            if (!err) {
                registerStdlibSymbols();
                run_stdlib_initializers(stdlib_obj_path);
                std::cerr << "[REPL] Loaded stdlib from: " << stdlib_obj_path << std::endl;
                stdlib_loaded_ = true;
                return llvm::Error::success();
            } else consumeError(std::move(err));
        }
    }

    // Fallback: JIT compile from source (slowest but always correct)
    const bool was_loading_stdlib_from_source = loading_stdlib_from_source_;
    loading_stdlib_from_source_ = true;
    const bool loaded = loadModule("stdlib", false);
    loading_stdlib_from_source_ = was_loading_stdlib_from_source;
    if (loaded) {
        stdlib_loaded_ = true;
    }
    if (!loaded) {
        return llvm::createStringError(llvm::errc::invalid_argument,
                                       "could not load stdlib from source");
    }
    return llvm::Error::success();
}

/**
 * @brief Loads @p module_name (a stdlib module or a user `(require ...)`-resolved file), preferring precompiled stdlib when available.
 *
 * Convenience overload equivalent to loadModule(module_name, true).
 */
bool ReplJITContext::loadModule(const std::string& module_name) {
    return loadModule(module_name, true);
}

/**
 * @brief Loads @p module_name into the REPL, parsing and batch-compiling its source unless it can be satisfied from the precompiled stdlib.
 *
 * If @p allow_precompiled_stdlib is set, the build manifest determines
 * which requests the precompiled image satisfies. Import modifiers recover
 * the provider's exports from its verified source. For a source module,
 * the resolver selects its canonical path and the loader reads and parses
 * it into ASTs, and processes it in two passes: `(provide ...)` and
 * `(define ...)` forms determine each module's exported vs. private symbol
 * surface (recorded into module_exports_) and qualifies private names in the
 * module AST before compilation so intra-module forward references remain
 * valid without a process-wide private-name registry; then
 * `(require/import ...)` dependency forms are executed immediately
 * (continuing past a failed dependency with a warning rather than aborting
 * the whole module), while all remaining top-level forms are collected and
 * compiled together in one executeBatch() call so later definitions can
 * forward-reference earlier ones. The loaded_modules set tracks canonical paths.
 * @return true on success; false if the module cannot be found/opened.
 */
bool ReplJITContext::loadModule(const std::string& module_name,
                               bool allow_precompiled_stdlib,
                               bool enforce_visibility, bool need_exports) {
    bool precompiled = false;
    if (allow_precompiled_stdlib && !loading_stdlib_from_source_ &&
        eshkol_stdlib_module_path(module_name.c_str())) {
        if (llvm::Error error = loadStdlib()) {
            throw std::runtime_error(toString(std::move(error)));
        }
        precompiled = eshkol_module_is_precompiled(module_name.c_str());
        if (precompiled && !need_exports) return true;
    }

    std::string module_path = resolveModulePath(module_name);

    if (module_path.empty()) {
        std::cerr << "Module not found: " << module_name << std::endl;
        return false;
    }

    // Check if already loaded by PATH
    if (loaded_modules.count(module_path)) {
        auto known = module_exports_.find(module_path);
        if (known != module_exports_.end()) module_exports_[module_name] = known->second;
        return true;
    }
    loaded_modules.insert(module_path);

    // Read the module file
    std::ifstream module_file(module_path);
    if (!module_file.is_open()) {
        std::cerr << "Cannot open module: " << module_path << std::endl;
        return false;
    }

    std::stringstream buffer;
    buffer << module_file.rdbuf();
    std::string content = buffer.str();
    module_file.close();

    // Attribute parser, codegen, diagnostics, and opt-in runtime coverage to
    // the module itself. The guard restores the requiring file, including
    // across recursive dependency loads.
    ScopedSourceContext source_context(module_path, content);

    // Parse all ASTs from the module
    std::vector<eshkol_ast_t> module_asts = parseAllAstsFromString(content);

    // MODULE VISIBILITY: First pass - collect exported symbols from provide statements
    std::unordered_set<std::string> exported_symbols;
    std::unordered_set<std::string> defined_symbols;
    bool has_provide = false;

    for (auto& ast_item : module_asts) {
        // A module file may itself contain `define-library` forms. Splicing the
        // file into this compilation unit brings those libraries with it, so
        // record them — the AOT lane does the same when process_requires()
        // recurses into a required module, and the two lanes have to agree on
        // what an `import` can resolve to.
        eshkol::library_registry::defineFromForm(ast_item);

        if (ast_item.type == ESHKOL_OP) {
            // Collect exported symbols from provide
            if (ast_item.operation.op == ESHKOL_PROVIDE_OP) {
                has_provide = true;
                for (size_t i = 0; i < ast_item.operation.provide_op.num_exports; i++) {
                    if (ast_item.operation.provide_op.export_names[i]) {
                        exported_symbols.insert(ast_item.operation.provide_op.export_names[i]);
                    }
                }
            }
            // Collect defined symbols (functions and variables)
            else if (ast_item.operation.op == ESHKOL_DEFINE_OP) {
                if (ast_item.operation.define_op.name) {
                    defined_symbols.insert(ast_item.operation.define_op.name);
                }
            }
        }
    }

    // Store the importable surface for deferred R7RS prefix aliases.
    // Modules without provide keep historical REPL visibility: defined
    // symbols are importable.
    module_exports_[module_name] = has_provide ? exported_symbols : defined_symbols;
    module_exports_[module_path] = module_exports_[module_name];
    if (precompiled) {
        for (auto& form : module_asts) eshkol_ast_clean(&form);
        return true;
    }

    // Establish the module boundary in the module's own AST before it is
    // compiled. Private names become module-qualified, while lexical binders
    // and quoted data remain untouched. This keeps each module's private
    // namespace separate without a process-wide spelling registry.
    if (enforce_visibility && has_provide) {
        const std::set<std::string> exported_for_rename(
            exported_symbols.begin(), exported_symbols.end());
        eshkol::rename_private_symbols(module_asts, module_name,
                                       exported_for_rename);
    }

    // SINGLE-PASS MODULE LOADING with deferred batch compilation:
    // - Process require/import immediately (load dependencies)
    // - Collect other ASTs for batch compilation (allows forward references)
    std::vector<eshkol_ast_t> batch_asts;
    batch_asts.reserve(module_asts.size());  // Pre-allocate for efficiency

    for (auto& ast_item : module_asts) {
        if (ast_item.type == ESHKOL_OP) {
            if (ast_item.operation.op == ESHKOL_REQUIRE_OP ||
                ast_item.operation.op == ESHKOL_IMPORT_OP) {
                // Process dependencies immediately.  Continue past failures
                // so a single bad require doesn't take down the whole
                // module load — but WARN so users see why later symbol
                // lookups are failing.  Pre-fix this was silent and
                // produced confusing "undefined function" errors at
                // unrelated call sites.
                try {
                    execute(&ast_item);
                } catch (const OwnershipRefusal&) {
                    throw;
                } catch (const std::exception& e) {
                    std::cerr << "[WARN] dependency load failed during module init: "
                              << e.what()
                              << " (downstream lookups for symbols from this "
                                 "dependency will fail)" << std::endl;
                }
                continue;
            }
            if (ast_item.operation.op == ESHKOL_PROVIDE_OP) {
                // Already processed above, skip
                continue;
            }
        }
        batch_asts.push_back(ast_item);
    }

    // Batch-compile all definitions together (allows forward references)
    if (!batch_asts.empty()) {
        try {
            // Caller-owned heap result; this load path has no use for it.
            delete static_cast<int64_t*>(
                executeBatch(batch_asts, true, module_path, content));
        } catch (const OwnershipRefusal&) {
            for (auto& ast_item : module_asts) eshkol_ast_clean(&ast_item);
            throw;
        } catch (const std::exception& e) {
            std::cerr << "     error: " << e.what() << std::endl;
        }
    }

    // Clean up ASTs
    for (auto& ast_item : module_asts) {
        eshkol_ast_clean(&ast_item);
    }

    return true;
}

/**
 * @brief Adds external declarations to @p module for every previously REPL-defined lambda and global variable it does not already contain.
 *
 * For each entry in defined_lambdas_ with a resolved (non-pending) name,
 * declares an external function of the standard all-tagged-value signature
 * matching its recorded arity if @p module does not already define/declare
 * it. For each name in defined_globals_, declares an external i64 global if
 * not already present. This lets newly compiled REPL code call/reference
 * symbols that were defined in earlier evaluations without needing to
 * recompile them.
 */
void ReplJITContext::injectPreviousSymbols(Module* module) {
    // Inject external function declarations for all previously defined lambdas
    // This allows new code to reference functions defined in previous REPL evaluations

    for (const auto& [var_name, lambda_info] : defined_lambdas_) {
        const auto& [lambda_name, arity] = lambda_info;
        // Skip pending (empty) lambda names
        if (lambda_name.empty()) {
            continue;
        }

        // Check if this function already exists in the module
        Function* lambda_func = module->getFunction(lambda_name);
        if (!lambda_func) {
            // Create external declaration for the lambda function
            // All lambdas have signature: eshkol_tagged_value(*)(eshkol_tagged_value, eshkol_tagged_value, ...)
            Type* tagged_value_type = StructType::getTypeByName(module->getContext(), "eshkol_tagged_value");
            if (!tagged_value_type) {
                // Reported through the logger rather than straight to cerr so
                // it reaches the error tally and the gate in addModule() below
                // refuses the module. This is the same fail-open shape the gate
                // exists to remove: skipping the injection leaves the batch
                // referring to a lambda it never declared, and "ERROR" followed
                // by a module that still executes is how a diagnosed program
                // ends up returning a wrong answer.
                eshkol_error("eshkol_tagged_value type not found; cannot declare "
                             "lambda '%s' for JIT module '%s'",
                             lambda_name.c_str(), module->getName().str().c_str());
                continue;
            }

            // Create parameter types based on arity (all parameters are tagged_value)
            std::vector<Type*> param_types(arity, tagged_value_type);
            FunctionType* func_type = FunctionType::get(
                tagged_value_type,
                param_types,
                false  // NOT varargs - use exact arity
            );

            lambda_func = Function::Create(
                func_type,
                Function::ExternalLinkage,
                lambda_name,
                module
            );
        }
    }

    // Inject external global variable declarations for all previously defined globals
    // This allows new code to reference variables defined in previous REPL evaluations
    for (const auto& global_name : defined_globals_) {
        // Check if this global already exists in the module
        GlobalVariable* existing = module->getGlobalVariable(global_name);
        if (!existing) {
            // Create external declaration for the global variable
            // Use i64 as the default type (we can refine this later if needed)
            Type* global_type = Type::getInt64Ty(module->getContext());

            GlobalVariable* global_var = new GlobalVariable(
                *module,
                global_type,
                false,  // not constant
                GlobalValue::ExternalLinkage,
                nullptr,  // no initializer for external declaration
                global_name
            );
        }
    }
}

/**
 * @brief Records every `(define-syntax ...)` form in @p asts into persistent_macro_asts_ so later MacroExpander instances can still see them, replacing any prior definition of the same macro name.
 *
 * Non-macro ASTs in @p asts are ignored. Only a shallow copy of each macro
 * AST is stored, which is safe because the parser allocates macro
 * definitions for the process lifetime and eshkol_ast_clean() does not free
 * them.
 */
void ReplJITContext::rememberPersistentMacros(const std::vector<eshkol_ast_t>& asts) {
    for (const auto& ast_item : asts) {
        if (ast_item.type != ESHKOL_OP ||
            ast_item.operation.op != ESHKOL_DEFINE_SYNTAX_OP ||
            !ast_item.operation.define_syntax_op.macro ||
            !ast_item.operation.define_syntax_op.macro->name) {
            continue;
        }

        const std::string macro_name = ast_item.operation.define_syntax_op.macro->name;
        persistent_macro_asts_.erase(
            std::remove_if(persistent_macro_asts_.begin(), persistent_macro_asts_.end(),
                [&](const eshkol_ast_t& existing) {
                    return existing.type == ESHKOL_OP &&
                           existing.operation.op == ESHKOL_DEFINE_SYNTAX_OP &&
                           existing.operation.define_syntax_op.macro &&
                           existing.operation.define_syntax_op.macro->name &&
                           macro_name == existing.operation.define_syntax_op.macro->name;
                }),
            persistent_macro_asts_.end());

        // eshkol_ast_clean does not free macro definitions; the parser allocates
        // them for process lifetime. A shallow AST copy is enough to keep the
        // macro pointer available for future MacroExpander instances.
        persistent_macro_asts_.push_back(ast_item);
    }
}

std::set<std::string> ReplJITContext::persistentMacroNames() const {
    std::set<std::string> names;
    for (const auto& ast_item : persistent_macro_asts_) {
        if (ast_item.type == ESHKOL_OP &&
            ast_item.operation.op == ESHKOL_DEFINE_SYNTAX_OP &&
            ast_item.operation.define_syntax_op.macro &&
            ast_item.operation.define_syntax_op.macro->name) {
            names.insert(ast_item.operation.define_syntax_op.macro->name);
        }
    }
    return names;
}

void ReplJITContext::seedParserMacroNames(std::istream& stream) const {
    eshkol_parser_seed_macro_names(stream, persistentMacroNames());
}

/**
 * @brief Parses every top-level form in @p content into a vector of ASTs, skipping blank lines and `;`-comments.
 *
 * Resets the parser's cumulative line counter first so the first form in
 * @p content is reported as starting at line 1. Stops at end of stream or on
 * the first ESHKOL_INVALID parse result.
 */
// Helper to parse all ASTs from a string content
// Returns a vector of parsed ASTs
// Note: Uses ::eshkol_parse_next_ast_from_stream from global namespace (declared in eshkol.h)
static std::vector<eshkol_ast_t> parseAllAstsFromString(const std::string& content) {
    std::vector<eshkol_ast_t> results;
    std::istringstream stream(content);

    // Fresh parse session — reset cumulative line counter so the first
    // form starts at line 1 within `content`.
    ::eshkol_reset_parse_line_counter();

    while (stream.good() && !stream.eof()) {
        // Skip whitespace and comments
        while (stream.good()) {
            int c = stream.peek();
            if (c == EOF) break;
            if (std::isspace(c)) {
                stream.get();
            } else if (c == ';') {
                // Skip comment line
                std::string discarded_line;
                std::getline(stream, discarded_line);
            } else {
                break;
            }
        }

        if (stream.eof() || stream.peek() == EOF) break;

        // Use global namespace function (declared in eshkol.h)
        eshkol_ast_t ast = ::eshkol_parse_next_ast_from_stream(stream);
        if (ast.type == ESHKOL_INVALID) break;
        results.push_back(ast);
    }

    return results;
}

/**
 * @brief Resolves a `(require ...)` module name (or a literal `(load ...)` /
 *        `(import "...")` path) to a canonical, existing `.esk` file path.
 *
 * Delegates in full to platform::resolve_module_source_path(), the resolver
 * the AOT driver also uses; see its declaration for the search order. @p
 * base_dir defaults to the directory of the file currently being compiled
 * (platform::current_requiring_directory()), which every ScopedSourceContext
 * establishes.
 * @return The canonicalized absolute path of the first match, or "" if the
 * module is not on any tier of the search path.
 */
static std::string resolveModulePath(const std::string& module_name, const std::string& base_dir) {
    return platform::resolve_module_source_path(module_name, base_dir);
}

/**
 * @brief Compiles and runs a batch of top-level forms as a single LLVM module, allowing forward references between them.
 *
 * Pre-registers every top-level lambda `(define ...)` in @p asts via
 * registerLambdaVar() (clearing any stale hot-reload registration first),
 * then generates one LLVM module for the whole batch (prepending any
 * persistent macro definitions collected via rememberPersistentMacros()) by
 * calling eshkol_generate_llvm_ir(). Injects declarations for previously
 * defined REPL symbols (injectPreviousSymbols()), scans the generated
 * functions to update defined_lambdas_ arities, locates the batch's entry
 * function (exactly named "main" or "__top_level" — matched by whole name,
 * not substring, per historical Bug U — falling back to the first
 * non-internal, non-locally-linked function), and renames it to a unique
 * `__repl_batch_eval_<N>` symbol before handing the module to addModule()
 * for JIT linking. After linking, resolves and registers every exported
 * function's address and arity with the REPL's function registry (including
 * the unversioned user-visible name for hot-reloaded `__rv<N>` symbols) and
 * every top-level global variable's address, then invokes the entry
 * function (if one was found) with empty argv.
 * @param asts Top-level forms to compile together; if empty, this is a no-op.
 * @param silent If true, suppresses diagnostic stderr output on internal
 * codegen anomalies (used for module loading).
 * @return A heap-allocated int64_t holding the entry function's return value
 * (caller-owned), or nullptr if there was no entry function (define-only
 * batch).
 */
void* ReplJITContext::executeBatch(std::vector<eshkol_ast_t>& asts, bool silent,
                                   const std::string& source_path,
                                   const std::string& source_text) {
    if (asts.empty()) {
        return nullptr;
    }

    // Module/import callers pass provenance explicitly so codegen cannot
    // inherit a requiring file's ambient source context. Keep the guard alive
    // through IR generation and entry execution; ordinary REPL/file batches
    // continue using the context established by their host.
    std::unique_ptr<ScopedSourceContext> explicit_source_context;
    if (!source_path.empty()) {
        explicit_source_context = std::make_unique<ScopedSourceContext>(
            source_path, source_text);
        // The ambient context holds the DISPLAY spelling of the path
        // (ADR-0021), so compare like with like rather than against the host
        // path this caller happens to hold.
        const char* expected = eshkol_source_path_display(source_path.c_str());
        if (!expected || source_path_context_differs(expected)) {
            throw std::runtime_error(
                "failed to establish explicit JIT batch source context");
        }
    }

    // File evaluation uses batches after processing its imports. Resolve the
    // same provider spellings used by single-form execution before codegen.
    for (auto& ast_item : asts) {
        rewrite_repl_import_bindings(&ast_item, import_bindings_);
    }

    // Pre-register all lambda variables so they're tracked
    for (auto& ast_item : asts) {
        if (ast_item.type == ESHKOL_OP && ast_item.operation.op == ESHKOL_DEFINE_OP) {
            const char* name = ast_item.operation.define_op.name;
            bool is_lambda = ast_item.operation.define_op.is_function ||
                (ast_item.operation.define_op.value &&
                 ast_item.operation.define_op.value->type == ESHKOL_OP &&
                 ast_item.operation.define_op.value->operation.op == ESHKOL_LAMBDA_OP);
            if (name && is_lambda) {
                // HOT RELOAD: Clear old lambda registration so the new lambda can be tracked.
                // See execute() for detailed explanation.
                auto old_lambda_it = defined_lambdas_.find(name);
                if (old_lambda_it != defined_lambdas_.end()) {
                    const auto& old_lambda_name = old_lambda_it->second.first;
                    if (!old_lambda_name.empty()) {
                        registered_lambdas_.erase(old_lambda_name);
                    }
                }
                symbol_table_.erase(std::string(name));
                registerLambdaVar(name);
            }
        }
    }

    // Generate LLVM IR for ALL ASTs together using the existing Eshkol compiler
    // This allows forward references between functions in the same batch
    std::string module_name = "__repl_batch_" + std::to_string(eval_counter_);

    std::vector<eshkol_ast_t> codegen_asts;
    const eshkol_ast_t* asts_for_codegen = asts.data();
    size_t num_asts_for_codegen = asts.size();
    if (!persistent_macro_asts_.empty()) {
        codegen_asts.reserve(persistent_macro_asts_.size() + asts.size());
        codegen_asts.insert(codegen_asts.end(),
                            persistent_macro_asts_.begin(),
                            persistent_macro_asts_.end());
        codegen_asts.insert(codegen_asts.end(), asts.begin(), asts.end());
        asts_for_codegen = codegen_asts.data();
        num_asts_for_codegen = codegen_asts.size();
    }

    // The whole batch is codegen'd as one module, so this one span covers every
    // form in it: an error reported for any of them stops the batch from
    // executing, which is the only safe answer when later forms depend on the
    // definitions of earlier ones. The span opens here rather than at function
    // entry so that it measures compilation only — module loads performed
    // earlier in this call have already *run* code, and a run-time diagnostic
    // from code that legitimately executed must not be mistaken for a
    // compile-time objection to this batch.
    CompilationUnit compilation_unit(*this);
    OwnershipTransaction ownership(ownership_bindings_);
    takeOwnershipRefusal();

    LLVMModuleRef c_module = source_path.empty()
        ? eshkol_generate_llvm_ir(
              asts_for_codegen, num_asts_for_codegen, module_name.c_str())
        : eshkol_generate_llvm_ir_with_source(
              asts_for_codegen, num_asts_for_codegen, module_name.c_str(),
              source_path.c_str(), source_text.c_str());

    if (!c_module) {
        // Quirk #6 (2026-04-23): throw on codegen/verify failure so the
        // -r / -e caller propagates a non-zero exit status. Previously
        // this returned nullptr and the CLI's try/catch swallowed the
        // failure, exiting 0 with only a stderr notice — which made
        // failing LLVM verifies (Bug T before fix, Bug U, misplaced
        // allocas, cross-file dominance bugs) look like "no output"
        // rather than "your program never ran." The message on stderr
        // is still emitted via eshkol_error inside generateLLVMIR; this
        // additionally ensures the exit status communicates the error.
        if (!silent) {
            std::cerr << "Failed to generate LLVM IR from batch" << std::endl;
        }
        if (takeOwnershipRefusal())
            throw OwnershipRefusal("ownership analysis refused " +
                                   (source_path.empty() ? module_name : source_path));
        throw std::runtime_error("LLVM IR generation failed for REPL batch");
    }

    rememberPersistentMacros(asts);

    Module* cpp_module = module_from_ref(c_module);

    if (!cpp_module) {
        if (!silent) {
            std::cerr << "Failed to unwrap LLVM module" << std::endl;
        }
        throw std::runtime_error("Failed to unwrap LLVM module for REPL batch");
    }

    // REPL SYMBOL PERSISTENCE: Inject declarations for previously-defined symbols
    injectPreviousSymbols(cpp_module);

    // REPL SYMBOL TRACKING: Extract lambda/function definitions from this module
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();

        // Track lambda functions (they start with "lambda_")
        if (fname.find("lambda_") == 0) {
            size_t arity = func.arg_size();
            for (auto& [var_name, lambda_info] : defined_lambdas_) {
                if (lambda_info.first.empty()) {
                    defined_lambdas_[var_name] = {fname, arity};
                    break;
                }
            }
        }
        // Track user-defined functions
        else if (defined_lambdas_.find(
                     func.hasFnAttribute("eshkol.user-entry-main") ? "main" : fname)
                 != defined_lambdas_.end()) {
            const std::string source_name =
                func.hasFnAttribute("eshkol.user-entry-main") ? "main" : fname;
            auto& lambda_info = defined_lambdas_[source_name];
            if (lambda_info.first.empty() ||
                func.hasFnAttribute("eshkol.user-entry-main")) {
                size_t arity = func.arg_size();
                defined_lambdas_[source_name] = {fname, arity};
            }
        }
    }

    // Find entry function
    Function* entry_func = nullptr;
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();
        // Bug U (2026-04-23): match "main" and "__top_level" as WHOLE
        // names, not substrings. A substring find() matched any user
        // function containing "main" or "__top_level" anywhere in its
        // identifier — "remaining" (has "main" at index 2), "main-menu"
        // (prefix), "run-main" (suffix), etc. — and picked the user's
        // function as the batch entry, renaming it to
        // __repl_batch_eval_0 and erasing the rest of the batch. The
        // REPL entry is always exactly "main" (generated by the batch
        // wrapper); use == here.
        if (fname == "__top_level" || fname == "main") {
            entry_func = &func;
            break;
        }
    }

    if (!entry_func) {
        for (auto& func : cpp_module->functions()) {
            if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
                continue;
            }
            std::string fname = func.getName().str();
            // Bug U lesson: substring matches are dangerous for names.
            // The first-pass path (above) already hardened to exact name
            // equality. The fallback is for generators that don't emit
            // a canonical "main" — we skip known non-entry patterns by
            // exact name where possible, or by the underscore-prefix
            // convention for internal helpers. Anything else is a
            // legitimate entry-point candidate.
            if (fname == "display" || fname == "print" || fname == "newline" ||
                fname == "write" || fname == "write-char" ||
                fname.starts_with("__internal") ||
                func.hasLocalLinkage()) {
                continue;
            }
            entry_func = &func;
            break;
        }
    }

    std::string func_name;
    if (entry_func) {
        func_name = entry_func->getName().str();
        // Bug U safeguard (2026-04-24): if we're about to rename a user-
        // defined function to __repl_batch_eval_N, something upstream is
        // wrong — the module should always contain an explicit "main"
        // wrapper, and the fallback path should not pick a user-define.
        // Renaming would destroy the user's function body and leave the
        // REPL with no actual entry point. Fail fast with a diagnostic
        // instead of silently producing a broken batch.
        const bool canonical_main_wrapper =
            func_name == "main" && entry_func->getReturnType()->isIntegerTy(32) &&
            !entry_func->isVarArg() &&
            entry_func->arg_size() == 2 &&
            entry_func->getFunctionType()->getParamType(0)->isIntegerTy(32) &&
            entry_func->getFunctionType()->getParamType(1)->isPointerTy() &&
            !entry_func->hasFnAttribute("eshkol.user-entry-main");
        bool looks_like_user_define =
            (!canonical_main_wrapper &&
             defined_lambdas_.find(func_name) != defined_lambdas_.end()) ||
            func_name.find("__rv") != std::string::npos ||
            (entry_func->hasExternalLinkage() &&
             func_name.find("__repl_") != 0 &&
             func_name != "main" && func_name != "__top_level");
        if (looks_like_user_define && !silent) {
            std::cerr << "Internal error: REPL batch has no 'main' entry — "
                      << "about to rename user function '" << func_name
                      << "' as the batch entry, which would lose its body. "
                      << "Aborting. Please file as an Eshkol compiler bug."
                      << std::endl;
            throw std::runtime_error(
                "REPL batch has no 'main' entry; refusing to rename user '" +
                func_name + "' to __repl_batch_eval_N");
        }
        std::string unique_func_name = "__repl_batch_eval_" + std::to_string(eval_counter_);
        entry_func->setName(unique_func_name);
        func_name = unique_func_name;
    }

    // Extract global variable names before adding module
    std::vector<std::string> global_var_names;
    for (auto& global_var : cpp_module->globals()) {
        std::string var_name = global_var.getName().str();
        if (global_var.isDeclaration() || global_var.getName().starts_with("llvm.")) {
            continue;
        }
        if (var_name.find("__") == 0 || var_name.find("_func") != std::string::npos) {
            continue;
        }
        global_var_names.push_back(var_name);
    }

    // Capture named top-level functions so later REPL evaluations can import them
    // even when the pre-registration path misses a module-loaded definition.
    std::vector<std::tuple<std::string, std::string, size_t>> exported_function_infos;
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.hasLocalLinkage() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();
        if (fname.find("__") == 0 || fname.find("lambda_") == 0) {
            continue;
        }
        const std::string source_name =
            func.hasFnAttribute("eshkol.user-entry-main") ? "main" : fname;
        exported_function_infos.push_back({source_name, fname, func.arg_size()});
    }

    // Release module + extract its context for proper ThreadSafeModule pairing
    auto module_context = eshkol_extract_module_context_for_jit(c_module);
    addModule(std::unique_ptr<Module>(cpp_module), std::move(module_context));
    ownership.commit();

    for (const auto& [source_name, func_name_export, arity] : exported_function_infos) {
        uint64_t func_addr_export = lookupSymbol(func_name_export);
        if (func_addr_export == 0) {
            continue;
        }

        defined_lambdas_[source_name] = {func_name_export, arity};
        eshkol_repl_register_function(source_name.c_str(), func_addr_export, arity);
        registered_lambdas_.insert(func_name_export);

        // REPL HOT RELOAD: also register under the unversioned user name so
        // function-as-value paths (e.g. (map sq lst)) can resolve "sq" to the
        // current __rv<N> definition. The lambda_names mapping tells codegen
        // which JIT symbol the user name actually points at. On redefinition
        // these are overwritten so the latest version wins.
        std::string user_name = strip_repl_version_suffix(source_name);
        if (!user_name.empty()) {
            eshkol_repl_register_function(user_name.c_str(), func_addr_export, arity);
            eshkol_repl_register_lambda_name(user_name.c_str(), func_name_export.c_str());
        }
    }

    // Register all lambda functions
    for (const auto& [var_name, lambda_info] : defined_lambdas_) {
        const auto& [lambda_name, arity] = lambda_info;
        if (!lambda_name.empty()) {
            if (registered_lambdas_.find(lambda_name) != registered_lambdas_.end()) {
                continue;
            }
            uint64_t lambda_addr = lookupSymbol(lambda_name);
            if (lambda_addr != 0) {
                eshkol_repl_register_function(lambda_name.c_str(), lambda_addr, arity);
                eshkol_repl_register_function((var_name + "_func").c_str(), lambda_addr, arity);
                eshkol_repl_register_lambda_name(var_name.c_str(), lambda_name.c_str());
                registered_lambdas_.insert(lambda_name);
            }
        }
    }

    // Register all global variables
    for (const auto& var_name : global_var_names) {
        uint64_t var_addr = lookupSymbol(var_name);
        if (var_addr != 0) {
            defined_globals_.insert(var_name);
            eshkol_repl_register_symbol(var_name.c_str(), var_addr);
        }
    }

    // Execute if we found an entry function
    void* result = nullptr;
    if (entry_func && !func_name.empty()) {
        uint64_t func_addr = lookupSymbol(func_name);
        if (func_addr == 0) {
            // `silent == false` is the batch/file CLI path (`eshkol-run -r`).
            // ORC can report a missing external while materializing the entry
            // lookup; lookupSymbol consumes that Error and returns zero, so
            // without this check executeBatch returned nullptr and the driver
            // mistook a failed file for a successful no-result batch. Module
            // loads use silent batches and keep their established warning /
            // recovery behavior, as does the interactive REPL.
            if (!silent) {
                throw std::runtime_error(
                    "failed to resolve JIT batch entry function: " + func_name);
            }
        } else {
            incrementEvalCounter();
            typedef int32_t (*EvalFunc)(int32_t, char**);
            EvalFunc eval_func = reinterpret_cast<EvalFunc>(func_addr);
            // Bracket the evaluation so a continuation captured in it is
            // resumed only while it is live (see runtime_continuations.cpp).
            ContinuationExtentGuard extent(__builtin_frame_address(0));
            const int64_t handler_depth = eshkol_exception_handler_depth();
            int32_t result_value = 0;
            int signal_number = 0;
            const int status = eshkol_repl_invoke_native(
                eval_func, &result_value, &signal_number);
            if (status != 0) {
                eshkol_exception_handlers_unwind_to(handler_depth);
                if (status == 1) throw ReplEvalError("interrupted", SIGINT);
                if (status == 2) throw ReplEvalError("crash", signal_number);
                if (status == 3) throw ReplEvalError("exception");
                throw std::runtime_error("native REPL evaluation failed");
            }
            result = new int64_t(result_value);
        }
    } else {
        // No entry function - just increment counter (defines only)
        incrementEvalCounter();
    }

    return result;
}

/**
 * @brief Compiles and JIT-executes a single top-level form as its own LLVM module, the primary single-form REPL evaluation entry point.
 *
 * Handles several AST shapes specially before falling into the general
 * single-module compile path: an ESHKOL_SEQUENCE_OP (as emitted by macro
 * expansions like define-record-type) is flattened by recursively calling
 * execute() on each inner expression so each `define` becomes its own
 * top-level binding rather than a local one, returning the last
 * sub-expression's result; `(import "path")` reads, parses, and
 * batch-compiles the target file (rejecting `..`-traversal paths, skipping
 * already-loaded files); `(require module ...)` delegates to loadModule()
 * per module and executes any generated R7RS import-prefix aliases; and
 * `(provide ...)` is a no-op (exports are implicit in the REPL). For an
 * ordinary top-level form, pre-registers any lambda `(define ...)` for
 * hot-reload tracking, generates a single-form LLVM module via
 * eshkol_generate_llvm_ir(), injects previously defined REPL symbols
 * (injectPreviousSymbols()), locates the entry function (matching
 * "__top_level"/"main" as a substring, or falling back to the first
 * non-internal function), renames it to a unique `__repl_eval_<N>` symbol,
 * hands the module to addModule() for JIT linking, registers the resulting
 * exported functions/globals with the REPL's symbol registry (mirroring
 * executeBatch()), invokes the entry function, and — for any `_sexpr`
 * globals the entry function just initialized — captures their values via
 * eshkol_repl_register_sexpr() after execution completes.
 * @return A heap-allocated int64_t holding the raw (untyped) result value
 * promoted from the entry function's i32 return (caller-owned); use
 * executeTagged() instead when a properly typed tagged value is needed.
 * Throws std::runtime_error on codegen, module-unwrap, or entry-function
 * lookup failure.
 */
void* ReplJITContext::execute(eshkol_ast_t* ast) {
    if (!ast) {
        throw std::runtime_error("Cannot execute null AST");
    }

    // Interactive evaluations compile one AST at a time (unlike module
    // batches), so retain a define-syntax form here as well.  This makes the
    // persisted macro-name set available when the next fresh input stream is
    // seeded before parsing.
    if (ast->type == ESHKOL_OP &&
        ast->operation.op == ESHKOL_DEFINE_SYNTAX_OP) {
        std::vector<eshkol_ast_t> macro_form{*ast};
        rememberPersistentMacros(macro_form);
    }

    // TOP-LEVEL SEQUENCE FLATTENING (Noesis#3 / v1.2.1-hardened)
    //
    // define-record-type, make-parameter, and other macro-style parser
    // expansions emit a SEQUENCE_OP wrapping multiple DEFINE_OPs. The
    // single-module codegen path below treats SEQUENCE_OP as a function-
    // body sequence, which makes inner DEFINEs behave like let-bindings
    // (local) rather than top-level definitions. Symbols like `mk`, `p?`,
    // `px` then fail to resolve in subsequent top-level expressions with
    // the "called a forward-referenced function" diagnostic.
    //
    // Fix: when execute() sees SEQUENCE_OP at top level, recursively call
    // execute() on each inner expression. This gives each DEFINE_OP its
    // own module and registers the symbol in the shared JIT dylib as a
    // first-class top-level binding. Returns the result of the last
    // sub-expression (sequence-of-expressions semantics).
    if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_SEQUENCE_OP) {
        // execute() returns a caller-owned heap int64_t per sub-expression.
        // Only the LAST one is returned to our caller, so every earlier one
        // must be freed here — assigning over last_result used to drop it,
        // leaking 8 bytes per sub-expression of every top-level sequence.
        void* last_result = nullptr;
        for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
            eshkol_ast_t* sub = &ast->operation.sequence_op.expressions[i];
            if (sub->type == ESHKOL_INVALID) continue;
            delete static_cast<int64_t*>(last_result);
            last_result = execute(sub);
        }
        return last_result;
    }

    // IMPORT/REQUIRE HANDLING: Load and execute imported files
    if (ast->type == ESHKOL_OP) {
        // Handle (import "path/to/file.esk")
        if (ast->operation.op == ESHKOL_IMPORT_OP && ast->operation.import_op.path) {
            std::string import_path = ast->operation.import_op.path;

            // A path-form `import` asks the same question as `require` and
            // `load`, so it gets the same answer from the same resolver —
            // rooted at the importing file, then the working directory, then
            // $ESHKOL_PATH, then the install. The private cwd-plus-"lib/"
            // rule this replaced was a third dialect of the search path.
            std::string canonical_path = resolveModulePath(import_path);
            if (canonical_path.empty()) {
                std::cerr << "Import file not found: " << import_path << std::endl;
                return nullptr;
            }

            if (loaded_modules.count(canonical_path)) {
                // Already loaded, return nil
                return nullptr;
            }
            loaded_modules.insert(canonical_path);

            // Read the file
            std::ifstream file(canonical_path);
            if (!file.is_open()) {
                std::cerr << "Cannot open import file: " << canonical_path << std::endl;
                return nullptr;
            }

            std::stringstream buffer;
            buffer << file.rdbuf();
            std::string content = buffer.str();
            file.close();

            // Imports compile synchronously inside the caller's execute().
            // Preserve the caller while attributing this imported file.
            ScopedSourceContext source_context(canonical_path, content);

            // Parse all ASTs from the file
            std::vector<eshkol_ast_t> file_asts = parseAllAstsFromString(content);
            if (file_asts.empty()) {
                // Empty file or parse failed - this is okay for modules that just define things
                return nullptr;
            }

            // SINGLE-PASS IMPORT LOADING with deferred batch compilation
            std::vector<eshkol_ast_t> batch_asts;
            batch_asts.reserve(file_asts.size());

            for (auto& ast_item : file_asts) {
                if (ast_item.type == ESHKOL_OP) {
                    if (ast_item.operation.op == ESHKOL_REQUIRE_OP ||
                        ast_item.operation.op == ESHKOL_IMPORT_OP) {
                        try {
                            execute(&ast_item);
                        } catch (const OwnershipRefusal&) {
                            throw;
                        } catch (const std::exception& e) {
                            // See companion site at executeFile() — warn so
                            // dependency-load failures don't surface as
                            // unrelated "undefined symbol" errors later.
                            std::cerr << "[WARN] nested dependency load failed: "
                                      << e.what()
                                      << " (downstream lookups for symbols from "
                                         "this dependency will fail)" << std::endl;
                        }
                        continue;
                    }
                    if (ast_item.operation.op == ESHKOL_PROVIDE_OP) {
                        continue;
                    }
                }
                batch_asts.push_back(ast_item);
            }

            void* last_result = nullptr;
            if (!batch_asts.empty()) {
                try {
                    last_result = executeBatch(batch_asts, true,
                                               canonical_path, content);
                } catch (const OwnershipRefusal&) {
                    for (auto& ast_item : file_asts) eshkol_ast_clean(&ast_item);
                    throw;
                } catch (const std::exception& e) {
                    // Loaded-file batch failed.  Warn so the user knows the
                    // file partially failed to load — silent failure here
                    // surfaces later as confusing "undefined function"
                    // errors against symbols the file was meant to provide.
                    std::cerr << "[WARN] file load failed during batch compile: "
                              << e.what()
                              << " (symbols from this file may be unavailable)"
                              << std::endl;
                }
            }

            // Clean up ASTs
            for (auto& ast_item : file_asts) {
                eshkol_ast_clean(&ast_item);
            }

            return last_result;
        }

        // Handle (require module.name ...)
        // Use loadModule which now does proper two-pass batch loading
        if (ast->operation.op == ESHKOL_REQUIRE_OP) {
            const bool inline_load = ast->operation.require_op.is_load != 0;
            std::vector<eshkol_ast_t> alias_asts;
            for (size_t i = 0; i < ast->operation.require_op.num_modules; i++) {
                std::string module_name = ast->operation.require_op.module_names[i];

                // Resolution order, step 1: a library defined by a
                // `define-library` already executed in this session/compilation
                // unit. Its bindings are in the top-level environment already,
                // so importing it loads nothing (R7RS-small 5.6.1).
                if (const std::set<std::string>* unit_exports =
                        eshkol_stdlib_module_path(module_name.c_str()) ? nullptr :
                        eshkol::library_registry::exports(module_name)) {
                    auto& known = module_exports_[module_name];
                    known.insert(unit_exports->begin(), unit_exports->end());
                    register_repl_r7rs_import_bindings(*ast, i, known, import_bindings_);
                    continue;
                }

                const auto& request = ast->operation.require_op;
                const bool need_exports = (request.import_prefixes && request.import_prefixes[i] &&
                                           *request.import_prefixes[i]) ||
                                          (request.num_import_renames && request.num_import_renames[i]);
                if (!loadModule(module_name, true, !inline_load, need_exports)) {
                    uint32_t defined_at = 0;
                    if (eshkol::library_registry::plannedLater(module_name, &defined_at)) {
                        throw std::runtime_error(
                            "library '" + module_name + "' is imported above its "
                            "define-library form (line " + std::to_string(defined_at) +
                            "); a library must be defined before it is imported "
                            "(R7RS-small 5.6.1)");
                    }
                    throw std::runtime_error("required module could not be loaded: " +
                                             module_name);
                }
                auto exports_it = module_exports_.find(module_name);
                if (exports_it != module_exports_.end()) {
                    register_repl_r7rs_import_bindings(*ast, i, exports_it->second, import_bindings_);
                }
            }
            return nullptr;
        }

        // Handle (provide ...) - just return nil, exports are implicit in REPL.
        // A lowered `define-library` ends in a marker provide carrying the
        // library name; reaching it establishes the library for every import
        // evaluated after this point.
        if (ast->operation.op == ESHKOL_PROVIDE_OP) {
            eshkol::library_registry::define(*ast);
            return nullptr;
        }
    }

    // Resolve imported spellings to their provider bindings before codegen.
    // This preserves the one-binding identity across repeated REPL modules.
    rewrite_repl_import_bindings(ast, import_bindings_);

    // Pre-register function/lambda variables so they're tracked for REPL cross-evaluation
    // This mirrors what executeBatch does for batch compilations
    if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_DEFINE_OP) {
        const char* name = ast->operation.define_op.name;
        bool is_lambda = ast->operation.define_op.is_function ||
            (ast->operation.define_op.value &&
             ast->operation.define_op.value->type == ESHKOL_OP &&
             ast->operation.define_op.value->operation.op == ESHKOL_LAMBDA_OP);
        if (name && is_lambda) {
            // HOT RELOAD: Clear old lambda registration so the new lambda can be tracked.
            // Each codegen invocation creates a new lambda_N, so the new definition gets
            // a fresh name. We clear the old entry from registered_lambdas_ to allow
            // the new lambda to be registered, and clear symbol_table_ cache to force
            // JIT re-lookup with the updated address maps.
            auto old_lambda_it = defined_lambdas_.find(name);
            if (old_lambda_it != defined_lambdas_.end()) {
                const auto& old_lambda_name = old_lambda_it->second.first;
                if (!old_lambda_name.empty()) {
                    registered_lambdas_.erase(old_lambda_name);
                }
            }
            symbol_table_.erase(std::string(name));
            registerLambdaVar(name);
        }
    }

    // Reserve a unique module/eval id up front so failed evaluations do not
    // reuse the same COFF init symbol names on the next attempt.
    const std::uint64_t eval_id = eval_counter_++;

    // Compilation span for the addModule() gate; see executeBatch() for why it
    // opens immediately before codegen rather than at function entry.
    CompilationUnit compilation_unit(*this);
    OwnershipTransaction ownership(ownership_bindings_);

    // Generate LLVM IR using the existing Eshkol compiler
    std::string module_name = "__repl_module_" + std::to_string(eval_id);

    // Carry persistent macro definitions into single-form interactive
    // compilations as well as executeBatch().  Without this, stream seeding
    // lets the parser preserve a later keyword call, but the expander has no
    // definition to apply to that AST.
    std::vector<eshkol_ast_t> codegen_asts;
    if (!persistent_macro_asts_.empty()) {
        codegen_asts.reserve(persistent_macro_asts_.size() + 1);
        codegen_asts.insert(codegen_asts.end(), persistent_macro_asts_.begin(),
                            persistent_macro_asts_.end());
    }
    codegen_asts.push_back(*ast);
    takeOwnershipRefusal();
    // Optional host test rendezvous. It is a no-op in production and lets the
    // EREPL self-test deterministically request SIGINT while this C++ compile
    // path is active, before generated code can be entered.
    eshkol_repl_run_compile_hook();
    // Call the existing compiler to generate LLVM IR from the complete
    // interactive macro environment plus the current form.
    LLVMModuleRef c_module = eshkol_generate_llvm_ir(
        codegen_asts.data(), codegen_asts.size(), module_name.c_str());

    if (!c_module) {
        if (takeOwnershipRefusal()) throw OwnershipRefusal("ownership analysis refused the input");
        throw std::runtime_error("Failed to generate LLVM IR from AST");
    }

    Module* cpp_module = module_from_ref(c_module);

    if (!cpp_module) {
        throw std::runtime_error("Failed to unwrap LLVM module");
    }

    // REPL SYMBOL PERSISTENCE: Inject declarations for previously-defined symbols
    // This allows the current module to reference functions/variables from previous evaluations
    injectPreviousSymbols(cpp_module);

    // REPL SYMBOL TRACKING: Extract lambda/function definitions from this module
    // Fill in names for variables that were pre-registered
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();

        // Track lambda functions (they start with "lambda_")
        if (fname.find("lambda_") == 0) {
            // Fill in pending lambda variables with this lambda name and arity
            size_t arity = func.arg_size();
            for (auto& [var_name, lambda_info] : defined_lambdas_) {
                if (lambda_info.first.empty()) {
                    // This was a pending lambda registration - fill it in
                    defined_lambdas_[var_name] = {fname, arity};
                    break;  // Only fill one pending slot per lambda
                }
            }
        }
        // Track user-defined functions (e.g., squared-sum from "(define (squared-sum x) ...)")
        // These have the same name as the pre-registered variable
        else if (defined_lambdas_.find(fname) != defined_lambdas_.end()) {
            auto& lambda_info = defined_lambdas_[fname];
            if (lambda_info.first.empty()) {
                // This was a pending registration - fill it in
                // For user-defined functions, the function name IS the variable name
                size_t arity = func.arg_size();
                defined_lambdas_[fname] = {fname, arity};
            }
        }
    }

    // Debug: Print function list (disabled for cleaner output)
    // std::cout << "=== Module Functions ===" << std::endl;
    // for (auto& func : cpp_module->functions()) {
    //     std::cout << "  " << func.getName().str()
    //               << " (decl=" << func.isDeclaration()
    //               << ", local=" << func.hasLocalLinkage()
    //               << ")" << std::endl;
    // }
    // std::cout << "========================" << std::endl;

    // The compiler generates a module with potentially multiple functions
    // For a simple expression like (+ 1 2), it generates a top-level expression
    // We need to find the entry point function

    // Look for the main entry point - prioritize __top_level_expr__ or similar
    // Skip internal helper functions (prefixed with @ or containing "display", "print", etc.)
    Function* entry_func = nullptr;

    // First pass: look for explicit top-level entry points
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();
        if (fname.find("__top_level") != std::string::npos ||
            fname.find("main") != std::string::npos) {
            entry_func = &func;
            // std::cout << "Found entry function: " << fname << std::endl;
            break;
        }
    }

    // Second pass: if no explicit entry point, find any non-internal function
    if (!entry_func) {
        for (auto& func : cpp_module->functions()) {
            if (func.isDeclaration() || func.getName().starts_with("llvm.")) {
                continue;
            }
            std::string fname = func.getName().str();
            // Skip internal helpers
            if (fname.find("display") != std::string::npos ||
                fname.find("print") != std::string::npos ||
                fname.find("__internal") != std::string::npos ||
                func.hasLocalLinkage()) {
                continue;
            }
            entry_func = &func;
            // std::cout << "Found candidate function: " << fname << std::endl;
            break;
        }
    }

    if (!entry_func) {
        cpp_module->print(errs(), nullptr);
        throw std::runtime_error("No entry function found in generated module");
    }

    std::string func_name = entry_func->getName().str();

    // Rename the entry function to avoid symbol conflicts across evaluations
    std::string unique_func_name = "__repl_eval_" + std::to_string(eval_id);
    entry_func->setName(unique_func_name);
    func_name = unique_func_name;

    // Display is now handled at AST level via eshkol_wrap_with_display()
    // No IR modification needed

    // REPL SYMBOL TRACKING: Extract global variables before adding module
    // Collect global variable names so we can register them after JIT compilation
    std::vector<std::string> global_var_names;
    for (auto& global_var : cpp_module->globals()) {
        std::string var_name = global_var.getName().str();

        if (global_var.isDeclaration() || global_var.getName().starts_with("llvm.")) {
            continue;
        }
        // Skip internal variables and function references
        if (var_name.find("__") == 0 || var_name.find("_func") != std::string::npos) {
            continue;
        }
        global_var_names.push_back(var_name);
    }

    std::vector<std::pair<std::string, size_t>> exported_function_infos;
    for (auto& func : cpp_module->functions()) {
        if (func.isDeclaration() || func.hasLocalLinkage() || func.getName().starts_with("llvm.")) {
            continue;
        }
        std::string fname = func.getName().str();
        if (fname.find("__") == 0 || fname.find("lambda_") == 0) {
            continue;
        }
        exported_function_infos.push_back({fname, func.arg_size()});
    }

    // Release module + extract its context for proper ThreadSafeModule pairing
    auto module_context = eshkol_extract_module_context_for_jit(c_module);
    addModule(std::unique_ptr<Module>(cpp_module), std::move(module_context));
    ownership.commit();

    for (const auto& [func_name_export, arity] : exported_function_infos) {
        uint64_t func_addr_export = lookupSymbol(func_name_export);
        if (func_addr_export == 0) {
            continue;
        }

        defined_lambdas_[func_name_export] = {func_name_export, arity};
        eshkol_repl_register_function(func_name_export.c_str(), func_addr_export, arity);
        registered_lambdas_.insert(func_name_export);

        // REPL HOT RELOAD: also register under the unversioned user name (see
        // executeBatch comment) so function-as-value paths and cross-module
        // first-class function references resolve to the latest definition.
        std::string user_name = strip_repl_version_suffix(func_name_export);
        if (!user_name.empty()) {
            eshkol_repl_register_function(user_name.c_str(), func_addr_export, arity);
            eshkol_repl_register_lambda_name(user_name.c_str(), func_name_export.c_str());
        }
    }

    // REPL MODE: Register all lambda functions from this module with global REPL context
    // This enables cross-evaluation function calls
    for (const auto& [var_name, lambda_info] : defined_lambdas_) {
        const auto& [lambda_name, arity] = lambda_info;
        if (!lambda_name.empty()) {
            // Skip if already registered
            if (registered_lambdas_.find(lambda_name) != registered_lambdas_.end()) {
                continue;
            }

            // Look up the JIT address of this lambda
            uint64_t lambda_addr = lookupSymbol(lambda_name);
            if (lambda_addr != 0) {
                // The compiler already creates var_name and var_name_func globals in the module,
                // so they're already in the JIT. Just register them in the REPL context.

                // Register in global REPL context for compiler to check (with arity)
                // IMPORTANT: Only register the actual lambda function name (e.g., "lambda_0")
                // Do NOT register var_name as a function - it's a GlobalVariable!
                eshkol_repl_register_function(lambda_name.c_str(), lambda_addr, arity);
                eshkol_repl_register_function((var_name + "_func").c_str(), lambda_addr, arity);
                // NOTE: Removed var_name registration - it's handled as a global variable below

                // Register variable -> lambda name mapping for s-expression lookup
                eshkol_repl_register_lambda_name(var_name.c_str(), lambda_name.c_str());

                // Mark this lambda as registered
                registered_lambdas_.insert(lambda_name);

                // Debug output disabled for cleaner REPL experience
                // std::cout << "REPL: Registered " << var_name << " -> " << lambda_name << " (arity " << arity << ")" << std::endl;
            }
        }
    }

    // REPL MODE: Register all global variables from this module
    // This enables cross-evaluation variable access (e.g., (define x 10) then x)
    std::vector<std::pair<std::string, uint64_t>> sexpr_globals_to_capture;  // Defer s-expression capture until after execution

    for (const auto& var_name : global_var_names) {
        // NOTE: Do NOT skip lambda variables - they need to be registered as globals too!
        // Lambda variables are GlobalVariables that store function pointers (i64)
        // Skipping them causes link failures when referenced from other modules

        // Look up the JIT address of this global variable
        // (It already exists in the JIT from the module we just compiled)
        uint64_t var_addr = lookupSymbol(var_name);
        if (var_addr != 0) {
            // Track this global for future symbol injection
            defined_globals_.insert(var_name);

            // Register in global REPL context for compiler to check
            // (No need to call registerSymbol - it's already in the JIT)
            eshkol_repl_register_symbol(var_name.c_str(), var_addr);

            // Debug output disabled for cleaner REPL experience
            // if (!var_name.starts_with(".str")) {
            //     std::cout << "REPL: Registered variable " << var_name << " @ 0x" << std::hex << var_addr << std::dec << std::endl;
            // }

            // DEFER s-expression value capture until AFTER function execution
            // (s-expressions are initialized inside the entry function)
            if (var_name.find("_sexpr") != std::string::npos) {
                sexpr_globals_to_capture.push_back({var_name, var_addr});
            }
        }
    }

    // Look up the function we just compiled
    uint64_t func_addr = lookupSymbol(func_name);
    if (func_addr == 0) {
        throw std::runtime_error("Failed to find JIT-compiled function: " + func_name);
    }

    // Cast to function pointer and call it
    // The compiler generates main as i32(i32, char**), so match the ABI
    typedef int32_t (*EvalFunc)(int32_t, char**);
    EvalFunc eval_func = reinterpret_cast<EvalFunc>(func_addr);

    // Bracket the evaluation so a continuation captured in it is resumed only
    // while it is live (see runtime_continuations.cpp).
    ContinuationExtentGuard extent(__builtin_frame_address(0));
    const int64_t handler_depth = eshkol_exception_handler_depth();
    int32_t result_value = 0;
    int signal_number = 0;
    const int status = eshkol_repl_invoke_native(
        eval_func, &result_value, &signal_number);
    if (status != 0) {
        eshkol_exception_handlers_unwind_to(handler_depth);
        if (status == 1) throw ReplEvalError("interrupted", SIGINT);
        if (status == 2) throw ReplEvalError("crash", signal_number);
        if (status == 3) throw ReplEvalError("exception");
        throw std::runtime_error("native REPL evaluation failed");
    }

    // CRITICAL: NOW capture s-expression values AFTER execution
    // The entry function has initialized these globals, so now they contain valid values
    for (const auto& [var_name, var_addr] : sexpr_globals_to_capture) {
        // Read the current value from the global's memory
        uint64_t* global_ptr = reinterpret_cast<uint64_t*>(var_addr);
        uint64_t sexpr_value = *global_ptr;
        // Register the s-expression value with the compiler
        eshkol_repl_register_sexpr(var_name.c_str(), sexpr_value);
    }

    // Return result as heap-allocated int64_t (promoted from i32 main return).
    // For typed return value handling, use executeTagged() instead.
    int64_t* result_ptr = new int64_t(result_value);

    return result_ptr;
}

/**
 * @brief Evaluates @p ast via execute() and returns a properly typed eshkol_tagged_value_t rather than a raw promoted-i32 result.
 *
 * Clears the thread-local "last value" capture slot first so a parse/codegen
 * failure cannot surface a stale tagged value from a previous evaluation.
 * After calling execute(), prefers whatever typed value the JIT-compiled
 * code itself captured via eshkol_repl_get_last_value() (the fix for
 * evaluations that previously always read back as `{type=INT64, val=0}`
 * because `main` unconditionally returns `ret i32 0`); the raw legacy
 * pointer result is freed and discarded in that case. If no captured value
 * is available, falls back to reinterpreting the raw int64 result according
 * to @p ast's inferred HoTT type (`ast->inferred_hott_type`, unpacked into a
 * TypeId and exactness/flag bits), mapping each numeric/text/collection/
 * function/resource/autodiff BuiltinTypes case to its corresponding
 * ESHKOL_VALUE_* tag; if no type was inferred (packed_type == 0), falls back
 * further to a coarser classification based on the raw AST node's own type
 * (ESHKOL_INT64, ESHKOL_DOUBLE, ESHKOL_STRING, etc.).
 * @return A fully tagged eshkol_tagged_value_t; ESHKOL_VALUE_NULL if @p ast
 * is null or execution produced no result.
 */
eshkol_tagged_value_t ReplJITContext::executeTagged(eshkol_ast_t* ast) {
    eshkol_tagged_value_t result;
    result.type = ESHKOL_VALUE_NULL;
    result.flags = 0;
    result.reserved = 0;
    result.data.raw_val = 0;

    if (!ast) {
        return result;
    }

    /* REPL LAST-VALUE CAPTURE (2026-05-08, qLLM bridge fix):
     * Clear the thread-local capture slot before evaluation so a parse or
     * codegen failure on this AST cannot accidentally surface a stale
     * value from the previous successful evaluation. */
    eshkol_repl_clear_last_value();

    // Execute the AST and get raw result
    void* raw_result = execute(ast);

    /* REPL LAST-VALUE CAPTURE (2026-05-08, qLLM bridge fix):
     * If the JIT-compiled top-level expression captured a typed result,
     * use it directly. This is the fix for the bug where every literal /
     * arithmetic eval came back as {type=INT64, int_val=0} — the host
     * reads back the actual tagged value here instead of relying on the
     * truncated i32 return of `main` (which always emitted `ret i32 0`).
     *
     * The legacy raw-pointer path below still runs as a fallback for
     * paths that don't yet route through the capture (e.g. evaluations
     * outside REPL mode, or future codegen variants). */
    eshkol_tagged_value_t captured;
    bool have_captured = eshkol_repl_get_last_value(&captured);
    if (have_captured) {
        if (raw_result) {
            // Free the legacy heap-allocated int — we don't need it.
            delete static_cast<int64_t*>(raw_result);
        }
        return captured;
    }

    if (!raw_result) {
        // Execution returned null - return null tagged value
        return result;
    }

    // Get the raw result value (currently JIT returns int32 promoted to int64)
    int64_t raw_val = *static_cast<int64_t*>(raw_result);
    delete static_cast<int64_t*>(raw_result);

    // Determine the result type from the AST's inferred HoTT type
    // The inferred_hott_type is packed: bits 0-15 = TypeId.id, bits 16-23 = universe, bits 24-31 = flags
    uint32_t packed_type = ast->inferred_hott_type;

    // If type wasn't inferred (value 0), fall back to analyzing AST structure
    if (packed_type == 0) {
        // Analyze the AST node type to determine result type
        switch (ast->type) {
            case ESHKOL_INT8:
            case ESHKOL_INT16:
            case ESHKOL_INT32:
            case ESHKOL_INT64:
            case ESHKOL_UINT8:
            case ESHKOL_UINT16:
            case ESHKOL_UINT32:
            case ESHKOL_UINT64:
                result.type = ESHKOL_VALUE_INT64;
                result.flags = ESHKOL_VALUE_EXACT_FLAG;
                result.data.int_val = raw_val;
                return result;

            case ESHKOL_DOUBLE:
                result.type = ESHKOL_VALUE_DOUBLE;
                result.flags = ESHKOL_VALUE_INEXACT_FLAG;
                result.data.double_val = *reinterpret_cast<double*>(&raw_val);
                return result;

            case ESHKOL_BOOL:
                result.type = ESHKOL_VALUE_BOOL;
                result.data.int_val = (raw_val != 0) ? 1 : 0;
                return result;

            case ESHKOL_CHAR:
                result.type = ESHKOL_VALUE_CHAR;
                result.data.int_val = raw_val;
                return result;

            case ESHKOL_STRING:
            case ESHKOL_BIGNUM_LITERAL:
                result.type = ESHKOL_VALUE_HEAP_PTR;
                result.data.ptr_val = static_cast<uint64_t>(raw_val);
                return result;

            case ESHKOL_CONS:
                result.type = ESHKOL_VALUE_HEAP_PTR;
                result.data.ptr_val = static_cast<uint64_t>(raw_val);
                return result;

            case ESHKOL_FUNC:
                result.type = ESHKOL_VALUE_CALLABLE;
                result.data.ptr_val = static_cast<uint64_t>(raw_val);
                return result;

            case ESHKOL_TENSOR:
                result.type = ESHKOL_VALUE_HEAP_PTR;
                result.data.ptr_val = static_cast<uint64_t>(raw_val);
                return result;

            case ESHKOL_NULL:
                result.type = ESHKOL_VALUE_NULL;
                result.data.raw_val = 0;
                return result;

            case ESHKOL_VAR:
            case ESHKOL_OP:
            default:
                // For VAR, OP, and other complex AST nodes, the JIT function
                // returns the result as an int32 from main(). For expressions
                // that produce numeric results, treat as int64.
                // This handles (+ 1 2), (sin 0.5), variable references, etc.
                if (raw_val != 0) {
                    // Try to interpret as integer result (most common case)
                    result.type = ESHKOL_VALUE_INT64;
                    result.flags = ESHKOL_VALUE_EXACT_FLAG;
                    result.data.int_val = raw_val;
                } else {
                    result.type = ESHKOL_VALUE_INT64;
                    result.flags = ESHKOL_VALUE_EXACT_FLAG;
                    result.data.int_val = 0;
                }
                return result;
        }
    }

    // Unpack the HoTT TypeId from the packed format
    // TypeId.id is in bits 0-15
    uint16_t type_id = static_cast<uint16_t>(packed_type & 0xFFFF);
    uint8_t type_flags = static_cast<uint8_t>((packed_type >> 24) & 0xFF);

    // Map HoTT TypeId to runtime value type using the BuiltinTypes constants
    using namespace eshkol::hott;

    // Numeric types
    if (type_id == BuiltinTypes::Int64.id ||
        type_id == BuiltinTypes::Integer.id ||
        type_id == BuiltinTypes::Natural.id ||
        type_id == BuiltinTypes::Number.id) {
        result.type = ESHKOL_VALUE_INT64;
        result.flags = (type_flags & TYPE_FLAG_EXACT) ? ESHKOL_VALUE_EXACT_FLAG : 0;
        result.data.int_val = raw_val;
        return result;
    }

    if (type_id == BuiltinTypes::Float64.id ||
        type_id == BuiltinTypes::Float32.id ||
        type_id == BuiltinTypes::Real.id) {
        result.type = ESHKOL_VALUE_DOUBLE;
        result.flags = ESHKOL_VALUE_INEXACT_FLAG;
        result.data.double_val = *reinterpret_cast<double*>(&raw_val);
        return result;
    }

    // Complex number types
    if (type_id == BuiltinTypes::Complex.id ||
        type_id == BuiltinTypes::Complex64.id ||
        type_id == BuiltinTypes::Complex128.id) {
        // Complex numbers are stored as heap pointers to (real, imag) pairs
        result.type = ESHKOL_VALUE_COMPLEX;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Boolean type
    if (type_id == BuiltinTypes::Boolean.id) {
        result.type = ESHKOL_VALUE_BOOL;
        result.data.int_val = (raw_val != 0) ? 1 : 0;
        return result;
    }

    // Character type
    if (type_id == BuiltinTypes::Char.id) {
        result.type = ESHKOL_VALUE_CHAR;
        result.data.int_val = raw_val;
        return result;
    }

    // Text/String types
    if (type_id == BuiltinTypes::String.id ||
        type_id == BuiltinTypes::Text.id) {
        result.type = ESHKOL_VALUE_HEAP_PTR;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Symbol type
    if (type_id == BuiltinTypes::Symbol.id) {
        result.type = ESHKOL_VALUE_SYMBOL;
        result.data.int_val = raw_val;
        return result;
    }

    // Null type
    if (type_id == BuiltinTypes::Null.id) {
        result.type = ESHKOL_VALUE_NULL;
        result.data.raw_val = 0;
        return result;
    }

    // Collection types (List, Vector, Pair) - heap allocated
    if (type_id == BuiltinTypes::List.id ||
        type_id == BuiltinTypes::Vector.id ||
        type_id == BuiltinTypes::Pair.id) {
        result.type = ESHKOL_VALUE_HEAP_PTR;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Tensor type
    if (type_id == BuiltinTypes::Tensor.id) {
        result.type = ESHKOL_VALUE_HEAP_PTR;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // HashTable type
    if (type_id == BuiltinTypes::HashTable.id) {
        result.type = ESHKOL_VALUE_HEAP_PTR;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Function/Closure types - callables
    if (type_id == BuiltinTypes::Function.id ||
        type_id == BuiltinTypes::Closure.id) {
        result.type = ESHKOL_VALUE_CALLABLE;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Autodiff types
    if (type_id == BuiltinTypes::DualNumber.id) {
        result.type = ESHKOL_VALUE_DUAL_NUMBER;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    if (type_id == BuiltinTypes::ADNode.id) {
        result.type = ESHKOL_VALUE_CALLABLE;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Resource types (Handle, Buffer, Stream)
    if (type_id == BuiltinTypes::Handle.id) {
        result.type = ESHKOL_VALUE_HANDLE;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    if (type_id == BuiltinTypes::Buffer.id) {
        result.type = ESHKOL_VALUE_BUFFER;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    if (type_id == BuiltinTypes::Stream.id) {
        result.type = ESHKOL_VALUE_STREAM;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Root Value type - treat as generic heap pointer
    if (type_id == BuiltinTypes::Value.id) {
        result.type = ESHKOL_VALUE_HEAP_PTR;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Function types (TypeIds >= 500 are dynamically allocated function types)
    // These are created by makeFunctionType() for specific function signatures
    if (type_id >= 500) {
        result.type = ESHKOL_VALUE_CALLABLE;
        result.data.ptr_val = static_cast<uint64_t>(raw_val);
        return result;
    }

    // Universe types and proof types (runtime-erased)
    if (type_id == BuiltinTypes::TypeU0.id ||
        type_id == BuiltinTypes::TypeU1.id ||
        type_id == BuiltinTypes::TypeU2.id ||
        type_id == BuiltinTypes::Eq.id ||
        type_id == BuiltinTypes::LessThan.id ||
        type_id == BuiltinTypes::Bounded.id ||
        type_id == BuiltinTypes::Subtype.id) {
        // These are type-level values, return as null at runtime
        result.type = ESHKOL_VALUE_NULL;
        result.data.raw_val = 0;
        return result;
    }

    // Invalid or unknown type - return null
    if (type_id == BuiltinTypes::Invalid.id) {
        result.type = ESHKOL_VALUE_NULL;
        result.data.raw_val = 0;
        return result;
    }

    // Fallback for user-defined types (TypeIds 1000+) or unrecognized types
    // Treat as heap pointer since user types are typically allocated
    result.type = ESHKOL_VALUE_HEAP_PTR;
    result.data.ptr_val = static_cast<uint64_t>(raw_val);
    return result;
}

} // namespace eshkol
