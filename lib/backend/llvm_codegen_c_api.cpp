// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#include <eshkol/phase_time.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <eshkol/pkg/subprocess.h>
#include <eshkol/backend/debug_artifact.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#define g_cached_features (::eshkol::llvm_codegen_detail::cachedCpuFeatures())
#define applyEmbeddedTargetOptions ::eshkol::llvm_codegen_detail::applyEmbeddedTargetOptions
#define effectiveEmbeddedTargetFeatures ::eshkol::llvm_codegen_detail::effectiveEmbeddedTargetFeatures
#define g_external_functions (::eshkol::llvm_codegen_detail::externalFunctions())
#define g_external_mutex (::eshkol::llvm_codegen_detail::externalMutex())
#define seedTypeCheckerWithReplFunctions ::eshkol::llvm_codegen_detail::seedTypeCheckerWithReplFunctions
#include <llvm/Support/FileSystem.h>
#include <eshkol/core/execution_profile.h>
#define g_repl_last_value_set (::eshkol::llvm_codegen_detail::replHasLastValue())
#define initializeCachedTargetInfo ::eshkol::llvm_codegen_detail::initializeCachedTargetInfo
#define g_cached_target_triple (::eshkol::llvm_codegen_detail::cachedTargetTriple())
#define g_cached_cpu_name (::eshkol::llvm_codegen_detail::cachedCpuName())
#define g_cached_cpu_features (::eshkol::llvm_codegen_detail::cachedCpuFeatures())
#define embeddedTargetForModule ::eshkol::llvm_codegen_detail::embeddedTargetForModule
#define moduleIsFreestandingKernel ::eshkol::llvm_codegen_detail::moduleIsFreestandingKernel
#include <eshkol/core/runtime.h>
#include <eshkol/backend/link_probe.h>
#define g_freestanding_codegen (::eshkol::llvm_codegen_detail::freestandingCodegen())
#define g_freestanding_kernel_codegen (::eshkol::llvm_codegen_detail::freestandingKernelCodegen())
#define g_shared_library_exports (::eshkol::llvm_codegen_detail::sharedLibraryExports())
#define g_repl_sexpr_values (::eshkol::llvm_codegen_detail::replSexprValues())
#define g_repl_define_counter (::eshkol::llvm_codegen_detail::replDefineCounter())
#define g_repl_has_last_value (::eshkol::llvm_codegen_detail::replHasLastValue())
#define g_repl_last_value (::eshkol::llvm_codegen_detail::replLastValue())
#define g_source_text_by_file (::eshkol::llvm_codegen_detail::sourceTextByFile())

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
using namespace llvm;
using namespace eshkol;
namespace {
using eshkol::llvm_codegen_detail::coerceCallArgIntegerTypes;
using eshkol::llvm_codegen_detail::coerceIntegerBinaryOperandTypes;
using eshkol::llvm_codegen_detail::normalizeDebugLocations;
using eshkol::llvm_codegen_detail::isLambdaName;
using eshkol::llvm_codegen_detail::publicDefinitionLinkage;
using eshkol::llvm_codegen_detail::mangleSchemeFunctionLinkerName;
using eshkol::llvm_codegen_detail::sexprGlobalLinkage;
using eshkol::llvm_codegen_detail::optimizeModule;
using eshkol::llvm_codegen_detail::deadStripWasmModule;
using eshkol::llvm_codegen_detail::getCodeGenOptLevel;
}
#define g_debug_source_filename (::eshkol::llvm_codegen_detail::debugSourceFilename())
#define g_debug_source_directory (::eshkol::llvm_codegen_detail::debugSourceDirectory())
#define g_source_filepath (::eshkol::llvm_codegen_detail::sourceFilepath())
#define g_source_text (::eshkol::llvm_codegen_detail::sourceText())
#define g_source_hostpath (::eshkol::llvm_codegen_detail::sourceHostpath())
#define g_emit_debug_info (::eshkol::llvm_codegen_detail::emitDebugInfo())
#define g_uses_stdlib (::eshkol::llvm_codegen_detail::usesStdlib())
#define g_optimization_level (::eshkol::llvm_codegen_detail::optimizationLevel())
#define pending_lambda_sexprs (::eshkol::llvm_codegen_detail::pendingLambdaSExprs())
#define lambda_sexpr_map (::eshkol::llvm_codegen_detail::lambdaSExprMap())
#define lambda_ast_to_name (::eshkol::llvm_codegen_detail::lambdaAstToName())
#define codegen_error_at ::eshkol::llvm_codegen_detail::codegenErrorAt
#define getModuleTargetTriple eshkolGetModuleTargetTriple

#include <llvm/IR/LegacyPassManager.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Host.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <atomic>
#include <chrono>
#include <condition_variable>
#define link_subprocess_timeout_seconds ::eshkol::llvm_codegen_detail::linkSubprocessTimeoutSeconds
#define append_host_runtime_link_args ::eshkol::llvm_codegen_detail::appendHostRuntimeLinkArgs
#define append_configured_link_args ::eshkol::llvm_codegen_detail::appendConfiguredLinkArgs
#define append_host_agent_ffi_dependency_link_args ::eshkol::llvm_codegen_detail::appendHostAgentFfiDependencyLinkArgs
#define append_host_llvm_link_args ::eshkol::llvm_codegen_detail::appendHostLlvmLinkArgs
#define append_host_tensorcore_link_args ::eshkol::llvm_codegen_detail::appendHostTensorcoreLinkArgs
#define g_repl_mode_enabled (::eshkol::llvm_codegen_detail::replModeEnabled())
#define g_repl_mutex (::eshkol::llvm_codegen_detail::replMutex())
#define g_repl_function_addresses (::eshkol::llvm_codegen_detail::replFunctionAddresses())
#define g_repl_function_arities (::eshkol::llvm_codegen_detail::replFunctionArities())
#define g_repl_lambda_names (::eshkol::llvm_codegen_detail::replLambdaNames())
#define g_repl_private_symbols (::eshkol::llvm_codegen_detail::replPrivateSymbols())
#define g_repl_native_c_functions (::eshkol::llvm_codegen_detail::replNativeCFunctions())
#define g_repl_lambda_captures (::eshkol::llvm_codegen_detail::replLambdaCaptures())
#define g_repl_symbol_addresses (::eshkol::llvm_codegen_detail::replSymbolAddresses())
#define g_repl_variadic_functions (::eshkol::llvm_codegen_detail::replVariadicFunctions())
#define g_repl_user_variable_names (::eshkol::llvm_codegen_detail::replUserVariableNames())
#define g_repl_user_function_names (::eshkol::llvm_codegen_detail::replUserFunctionNames())
#define g_source_file_id_active (::eshkol::llvm_codegen_detail::sourceFileIdActive())

struct ScopedObjectTempFile {
    std::string path;
    bool keep = false;

    explicit ScopedObjectTempFile(std::string temp_path)
        : path(std::move(temp_path)) {}

    ~ScopedObjectTempFile() {
        if (!keep && !path.empty()) {
            (void)sys::fs::remove(path);
        }
    }

    void dismiss() {
        keep = true;
    }
};

// Global storage for LLVM contexts to ensure proper lifetime management
struct EshkolLLVMModule {
    std::unique_ptr<LLVMContext> context;
    std::unique_ptr<Module> module;
    
    EshkolLLVMModule(std::unique_ptr<Module> mod, std::unique_ptr<LLVMContext> ctx) 
        : context(std::move(ctx)), module(std::move(mod)) {}
};

static std::unordered_map<LLVMModuleRef, std::unique_ptr<EshkolLLVMModule>> g_llvm_modules;
static std::mutex g_llvm_modules_mutex;

static Module* lookup_registered_module(LLVMModuleRef module_ref) {
    std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
    auto it = g_llvm_modules.find(module_ref);
    if (it == g_llvm_modules.end() || !it->second || !it->second->module) {
        return nullptr;
    }
    return it->second->module.get();
}

static int atomic_write_file(const char* filename,
                             const char* kind_label,
                             const std::function<void(raw_fd_ostream&)>& writer) {
    SmallString<256> temp_path;
    int temp_fd = -1;
    std::string temp_model = std::string(filename) + ".tmp-%%%%%%";
    std::error_code ec =
        sys::fs::createUniqueFile(temp_model, temp_fd, temp_path, sys::fs::OF_None);
    if (ec) {
        eshkol_error("Failed to open temporary %s file for %s: %s",
                     kind_label, filename, ec.message().c_str());
        return -1;
    }
    std::string temp_filename = temp_path.str().str();
    ScopedObjectTempFile temp_cleanup(temp_filename);
    raw_fd_ostream dest(temp_fd, true);
    temp_fd = -1;
    writer(dest);
    dest.flush();
    dest.close();
    if (dest.has_error()) {
        std::error_code write_ec = dest.error();
        dest.clear_error();
        eshkol_error("Failed to write %s file %s: %s",
                     kind_label, filename, write_ec.message().c_str());
        return -1;
    }
    ec = sys::fs::rename(temp_filename, filename);
    if (ec) {
        eshkol_error("Failed to publish %s file %s: %s",
                     kind_label, filename, ec.message().c_str());
        return -1;
    }
    temp_cleanup.dismiss();
    return 0;
}

// STDLIB LINKAGE: Flag to track whether the program uses stdlib
// When set, the generated code will call __eshkol_lib_init__ for homoiconic display

struct AotModuleStats {
    uint64_t functions = 0;
    uint64_t definitions = 0;
    uint64_t globals = 0;
    uint64_t basic_blocks = 0;
    uint64_t instructions = 0;
};

static bool env_flag_enabled(const char* name) {
    const char* raw = std::getenv(name);
    return raw && raw[0] != '\0' && std::strcmp(raw, "0") != 0 &&
           std::strcmp(raw, "false") != 0 && std::strcmp(raw, "FALSE") != 0;
}

static unsigned int object_emit_timeout_seconds() {
    const char* raw = std::getenv("ESHKOL_OBJECT_EMIT_TIMEOUT_SECONDS");
    if (!raw || raw[0] == '\0') {
        return 0;
    }

    char* end = nullptr;
    long parsed = std::strtol(raw, &end, 10);
    if (end && *end == '\0' && parsed >= 0) {
        return static_cast<unsigned int>(parsed);
    }

    eshkol_warn("Ignoring invalid ESHKOL_OBJECT_EMIT_TIMEOUT_SECONDS=%s", raw);
    return 0;
}

static AotModuleStats collect_aot_module_stats(const Module& module) {
    AotModuleStats stats;
    for (const Function& function : module) {
        stats.functions++;
        if (function.isDeclaration()) {
            continue;
        }
        stats.definitions++;
        for (const BasicBlock& block : function) {
            stats.basic_blocks++;
            stats.instructions += static_cast<uint64_t>(block.size());
        }
    }
    for (auto it = module.global_begin(); it != module.global_end(); ++it) {
        stats.globals++;
    }
    return stats;
}

static void print_object_emit_context(const char* prefix,
                                      const char* phase,
                                      const char* note,
                                      unsigned int timeout_seconds,
                                      const std::string& module_id,
                                      const char* source,
                                      const AotModuleStats& stats,
                                      const char* output_filename,
                                      const std::string& temp_filename,
                                      const std::string& target_triple,
                                      const std::string& cpu_name,
                                      int optimization_level,
                                      long long elapsed_ms = -1) {
    const char* output = output_filename ? output_filename : "unknown";
    const char* temp = temp_filename.empty() ? "none" : temp_filename.c_str();
    const char* target = target_triple.empty() ? "unknown" : target_triple.c_str();
    const char* cpu = cpu_name.empty() ? "unknown" : cpu_name.c_str();

    std::fprintf(stderr,
                 "%s phase=%s timeout_seconds=%u elapsed_ms=%lld source=%s "
                 "module=%s output=%s temp=%s target=%s cpu=%s opt=-O%d "
                 "functions=%llu definitions=%llu globals=%llu "
                 "basic_blocks=%llu instructions=%llu note=%s\n",
                 prefix,
                 phase ? phase : "unknown",
                 timeout_seconds,
                 elapsed_ms,
                 source,
                 module_id.empty() ? "unknown" : module_id.c_str(),
                 output,
                 temp,
                 target,
                 cpu,
                 optimization_level,
                 static_cast<unsigned long long>(stats.functions),
                 static_cast<unsigned long long>(stats.definitions),
                 static_cast<unsigned long long>(stats.globals),
                 static_cast<unsigned long long>(stats.basic_blocks),
                 static_cast<unsigned long long>(stats.instructions),
                 note ? note : "");
    std::fflush(stderr);
}

static void trace_object_emit_phase(const char* phase,
                                    const char* event,
                                    const Module& module,
                                    const char* output_filename,
                                    const std::string& temp_filename,
                                    const std::string& target_triple,
                                    const std::string& cpu_name,
                                    long long elapsed_ms = -1) {
    if (!env_flag_enabled("ESHKOL_AOT_PHASE_TRACE")) {
        return;
    }
    AotModuleStats stats = collect_aot_module_stats(module);
    std::string module_id = module.getModuleIdentifier();
    const char* source = g_source_filepath.empty() ? "unknown" : g_source_filepath.c_str();
    std::string prefix = std::string("ESH-0088: AOT object emission ") +
                         (event ? event : "trace");
    print_object_emit_context(prefix.c_str(),
                              phase,
                              "phase trace",
                              object_emit_timeout_seconds(),
                              module_id,
                              source,
                              stats,
                              output_filename,
                              temp_filename,
                              target_triple,
                              cpu_name,
                              g_optimization_level,
                              elapsed_ms);
}

class ScopedObjectEmitWatchdog {
public:
    ScopedObjectEmitWatchdog(unsigned int timeout_seconds,
                             const Module& module,
                             const char* output_filename,
                             std::string temp_filename,
                             std::string target_triple,
                             std::string cpu_name)
        : timeout_seconds_(timeout_seconds),
          module_id_(module.getModuleIdentifier()),
          source_(g_source_filepath.empty() ? "unknown" : g_source_filepath),
          stats_(collect_aot_module_stats(module)),
          output_filename_(output_filename ? output_filename : ""),
          temp_filename_(std::move(temp_filename)),
          target_triple_(std::move(target_triple)),
          cpu_name_(std::move(cpu_name)),
          optimization_level_(g_optimization_level),
          start_(std::chrono::steady_clock::now()) {
        if (timeout_seconds_ == 0) {
            return;
        }
        thread_ = std::thread([this]() { run(); });
    }

    ~ScopedObjectEmitWatchdog() {
        finish();
    }

    void set_phase(const char* phase, const char* note) {
        if (timeout_seconds_ == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        phase_ = phase ? phase : "unknown";
        note_ = note ? note : "";
    }

    void finish() {
        if (timeout_seconds_ == 0) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        timeout_seconds_ = 0;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        const bool completed = cv_.wait_for(
            lock,
            std::chrono::seconds(timeout_seconds_),
            [this]() { return done_; });
        if (completed) {
            return;
        }

        const std::string phase = phase_;
        const std::string note = note_;
        lock.unlock();

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_);
        print_object_emit_context(
            "ESH-0088: LLVM object emission watchdog timed out",
            phase.c_str(),
            note.empty()
                ? "stalled inside LLVM backend object emission; final object was not published"
                : note.c_str(),
            timeout_seconds_,
            module_id_,
            source_.c_str(),
            stats_,
            output_filename_.c_str(),
            temp_filename_,
            target_triple_,
            cpu_name_,
            optimization_level_,
            elapsed.count());

        if (!temp_filename_.empty()) {
            std::remove(temp_filename_.c_str());
        }
        std::_Exit(124);
    }

    unsigned int timeout_seconds_ = 0;
    std::string module_id_;
    std::string source_;
    AotModuleStats stats_;
    std::string output_filename_;
    std::string temp_filename_;
    std::string target_triple_;
    std::string cpu_name_;
    int optimization_level_ = 0;
    std::chrono::steady_clock::time_point start_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    std::string phase_ = "setup";
    std::string note_ = "";
    std::thread thread_;
};

// Emit a codegen error with source location from an AST node.
// Falls back to plain eshkol_error if no source location available.
__attribute__((format(printf, 2, 3)))

extern "C" {

void eshkol_set_uses_stdlib(int uses_stdlib) {
    eshkol::llvm_codegen_detail::usesStdlib() = (uses_stdlib != 0);
    eshkol_debug("Set uses_stdlib flag to %s", eshkol::llvm_codegen_detail::usesStdlib() ? "true" : "false");
}

void eshkol_enable_debug_info(const char* source_filename) {
    eshkol::llvm_codegen_detail::emitDebugInfo() = true;
    if (source_filename) {
        std::string path(source_filename);
        // Split into directory and filename
        size_t last_slash = path.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            g_debug_source_directory = path.substr(0, last_slash);
            g_debug_source_filename = path.substr(last_slash + 1);
        } else {
            // No directory separator - use current directory
            auto cwd = eshkol::platform::current_directory();
            g_debug_source_directory = cwd.empty() ? "." : cwd.string();
            g_debug_source_filename = path;
        }
    }
    eshkol_info("Debug info enabled for source: %s/%s",
                g_debug_source_directory.c_str(), g_debug_source_filename.c_str());
}

void eshkol_disable_debug_info(void) {
    eshkol::llvm_codegen_detail::emitDebugInfo() = false;
    g_debug_source_filename.clear();
    g_debug_source_directory.clear();
}

void eshkol_set_source_context(const char* filepath, const char* source_text) {
    const char* display = filepath ? eshkol_source_path_display(filepath) : nullptr;
    eshkol::llvm_codegen_detail::sourceFilepath() = display ? display : "";
    g_source_hostpath = filepath ? filepath : "";
    eshkol::llvm_codegen_detail::sourceText() = source_text ? source_text : "";
    /* The ambient path moved without going through ScopedAstProvenance, so its
     * memoised id no longer describes it. 0 never equals a real interned id
     * (they are 1-based), so the next provenance scope re-resolves and
     * re-memoises rather than trusting a stale match. */
    eshkol::llvm_codegen_detail::sourceFileIdActive() = 0;
    eshkol_set_parse_source_context(filepath);
}

const char* eshkol_get_source_context_path(void) {
    return eshkol::llvm_codegen_detail::sourceFilepath().c_str();
}

const char* eshkol_get_source_context_text(void) {
    return eshkol::llvm_codegen_detail::sourceText().c_str();
}

void eshkol_set_optimization_level(int level) {
    if (level < 0) level = 0;
    if (level > 3) level = 3;
    g_optimization_level = level;
    eshkol_info("Optimization level set to -O%d", level);
}

int eshkol_get_optimization_level(void) {
    return g_optimization_level;
}

// Target triple for WASM compilation — set BEFORE codegen
static const char* g_codegen_target_triple = nullptr;

void eshkol_set_target(const char* triple) {
    g_codegen_target_triple = triple;
}

const char* eshkol_get_target(void) {
    return g_codegen_target_triple;
}

void eshkol_set_freestanding_codegen(int enabled) {
    g_freestanding_codegen = (enabled != 0);
}

int eshkol_get_freestanding_codegen(void) {
    return g_freestanding_codegen ? 1 : 0;
}

void eshkol_set_freestanding_kernel_codegen(int enabled) {
    g_freestanding_kernel_codegen = (enabled != 0);
}

int eshkol_get_freestanding_kernel_codegen(void) {
    return g_freestanding_kernel_codegen ? 1 : 0;
}

void eshkol_set_shared_library_exports(int enabled) {
    g_shared_library_exports = (enabled != 0);
}

int eshkol_get_shared_library_exports(void) {
    return g_shared_library_exports ? 1 : 0;
}

LLVMModuleRef eshkol_generate_llvm_ir(const eshkol_ast_t* asts, size_t num_asts, const char* module_name) {
    struct FlushLanguageCoverage {
        ~FlushLanguageCoverage() { eshkol_language_coverage_flush(); }
    } flush_language_coverage;
    try {
        EshkolLLVMCodeGen codegen(module_name, false, g_codegen_target_triple,
                                  g_freestanding_codegen, g_freestanding_kernel_codegen);
        auto result = codegen.generateIR(asts, num_asts);

        if (!result.first || !result.second) {
            return nullptr;
        }

        // Create wrapper and store in global map for lifetime management
        Module* raw_module = result.first.get();
        LLVMModuleRef module_ref = wrap(raw_module);

        auto wrapper = std::make_unique<EshkolLLVMModule>(std::move(result.first), std::move(result.second));
        {
            std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
            g_llvm_modules[module_ref] = std::move(wrapper);
        }

        return module_ref;
    } catch (const std::exception& e) {
        eshkol_error("Failed to generate LLVM IR: %s", e.what());
        return nullptr;
    }
}

LLVMModuleRef eshkol_generate_llvm_ir_with_source(
    const eshkol_ast_t* asts, size_t num_asts, const char* module_name,
    const char* source_path, const char* source_text) {
    struct RestoreSourceContext {
        std::string path = eshkol::llvm_codegen_detail::sourceFilepath();
        std::string host = g_source_hostpath;
        std::string text = eshkol::llvm_codegen_detail::sourceText();
        std::string parse_path = eshkol_get_parse_source_context();

        ~RestoreSourceContext() {
            eshkol::llvm_codegen_detail::sourceFilepath() = path;
            g_source_hostpath = host;
            eshkol::llvm_codegen_detail::sourceText() = text;
            eshkol::llvm_codegen_detail::sourceFileIdActive() = 0;  // see eshkol_set_source_context
            eshkol_set_parse_source_context(parse_path.c_str());
        }
    } restore;
    struct FlushLanguageCoverage {
        ~FlushLanguageCoverage() { eshkol_language_coverage_flush(); }
    } flush_language_coverage;

    const char* source_display = source_path ? eshkol_source_path_display(source_path) : nullptr;
    eshkol::llvm_codegen_detail::sourceFilepath() = source_display ? source_display : "";
    g_source_hostpath = source_path ? source_path : "";
    eshkol::llvm_codegen_detail::sourceText() = source_text ? source_text : "";
    eshkol::llvm_codegen_detail::sourceFileIdActive() = 0;  // see eshkol_set_source_context
    eshkol_set_parse_source_context(source_path);

    try {
        EshkolLLVMCodeGen codegen(module_name, false, g_codegen_target_triple,
                                  g_freestanding_codegen, g_freestanding_kernel_codegen);
        auto result = codegen.generateIR(asts, num_asts);

        if (!result.first || !result.second) {
            return nullptr;
        }

        Module* raw_module = result.first.get();
        LLVMModuleRef module_ref = wrap(raw_module);
        auto wrapper = std::make_unique<EshkolLLVMModule>(
            std::move(result.first), std::move(result.second));
        {
            std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
            g_llvm_modules[module_ref] = std::move(wrapper);
        }
        return module_ref;
    } catch (const std::exception& e) {
        eshkol_error("Failed to generate LLVM IR: %s", e.what());
        return nullptr;
    }
}

LLVMModuleRef eshkol_generate_llvm_ir_library(const eshkol_ast_t* asts, size_t num_asts, const char* module_name) {
    struct FlushLanguageCoverage {
        ~FlushLanguageCoverage() { eshkol_language_coverage_flush(); }
    } flush_language_coverage;
    try {
        EshkolLLVMCodeGen codegen(module_name, true, g_codegen_target_triple,
                                  g_freestanding_codegen, g_freestanding_kernel_codegen);  // library mode
        auto result = codegen.generateIR(asts, num_asts);

        if (!result.first || !result.second) {
            return nullptr;
        }

        // Create wrapper and store in global map for lifetime management
        Module* raw_module = result.first.get();
        LLVMModuleRef module_ref = wrap(raw_module);

        auto wrapper = std::make_unique<EshkolLLVMModule>(std::move(result.first), std::move(result.second));
        {
            std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
            g_llvm_modules[module_ref] = std::move(wrapper);
        }

        return module_ref;
    } catch (const std::exception& e) {
        eshkol_error("Failed to generate LLVM IR (library mode): %s", e.what());
        return nullptr;
    }
}

int eshkol_add_stdlib_identity(LLVMModuleRef module_ref, const char* symbol) {
    if (!module_ref || !symbol || !*symbol) return -1;
    Module* mod_ptr = lookup_registered_module(module_ref);
    if (!mod_ptr) return -1;

    Module& module = *mod_ptr;
    if (module.getNamedValue(symbol)) return -1;
    LLVMContext& context = module.getContext();
    Constant* initializer = ConstantDataArray::getString(context, symbol, true);
    auto* identity = new GlobalVariable(
        module, initializer->getType(), true, GlobalValue::ExternalLinkage,
        initializer, symbol);
    identity->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
    return 0;
}

// REPL MODE API FUNCTIONS

void eshkol_repl_enable() {
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replModeEnabled() = true;
}

void eshkol_repl_disable() {
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replModeEnabled() = false;
    eshkol::llvm_codegen_detail::replSymbolAddresses().clear();
    eshkol::llvm_codegen_detail::replFunctionAddresses().clear();
    eshkol::llvm_codegen_detail::replFunctionArities().clear();
    eshkol::llvm_codegen_detail::replLambdaNames().clear();
    g_repl_sexpr_values.clear();
    eshkol::llvm_codegen_detail::replLambdaCaptures().clear();
    eshkol::llvm_codegen_detail::replVariadicFunctions().clear();
    eshkol::llvm_codegen_detail::replPrivateSymbols().clear();
    eshkol::llvm_codegen_detail::replUserFunctionNames().clear();
    eshkol::llvm_codegen_detail::replUserVariableNames().clear();
    eshkol::llvm_codegen_detail::replNativeCFunctions().clear();
    g_repl_define_counter.store(0, std::memory_order_relaxed);
}

void eshkol_repl_register_symbol(const char* name, uint64_t address) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replSymbolAddresses()[name] = address;
}

void eshkol_repl_register_function(const char* name, uint64_t address, size_t arity) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replFunctionAddresses()[name] = address;
    eshkol::llvm_codegen_detail::replFunctionArities()[name] = arity;
}

/* Register a host C function (compiled by Clang/GCC, NOT by the JIT) as a
 * REPL-callable native primitive.
 *
 * Why this exists separately from eshkol_repl_register_function: the IR
 * struct `{i8,i8,i16,i32,i64}` and the C struct `eshkol_tagged_value_t` are
 * the SAME memory layout (both 16 bytes, fields at offsets 0/1/2/8) — but
 * Clang lowers a 16-byte struct passed by value to `[2 x i64]` for
 * AAPCS / SysV register passing, while LLVM's IR backend lowers the 5-field
 * struct to one register per field. The two register-packings are NOT
 * compatible. Calling a Clang-built C function with the IR struct ABI
 * scrambles the arguments on aarch64 (and SysV-x86_64).
 *
 * Functions registered via this entry point are emitted with a thin
 * coercion thunk inside tryResolveReplFunction(): the thunk has the IR
 * struct ABI on the JIT-facing side, then bitcasts each parameter through
 * memory to `[2 x i64]` and calls the real C symbol declared with the
 * coerced ABI. The return value is bitcast back the same way.
 *
 * Use this for any C function you register with eshkol_repl_register_function
 * whose source is a separately-compiled C/C++ TU. Do NOT use it for
 * JIT-emitted Eshkol functions (lambdas, defines) — those agree on the IR
 * struct layout with their callers.
 *
 * Note: the `name` here MUST match the value registered via
 * `eshkol_repl_register_lambda_name` (i.e. the `lambda_name` argument that
 * names the C symbol the JIT will dlsym), NOT the user-facing Scheme name.
 * Calling this with a Scheme name has no effect since the codegen looks up
 * the JIT symbol name.
 */
void eshkol_repl_register_native_c_function(const char* name) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replNativeCFunctions().insert(name);
}

void eshkol_repl_register_variadic_function(const char* name, size_t fixed_params, bool is_variadic) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    if (!is_variadic) {
        eshkol::llvm_codegen_detail::replVariadicFunctions().erase(name);
        return;
    }
    eshkol::llvm_codegen_detail::replVariadicFunctions()[name] = std::make_pair(fixed_params, true);
}

int64_t eshkol_repl_variadic_fixed_params(const char* name) {
    if (!name) return -1;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    auto it = eshkol::llvm_codegen_detail::replVariadicFunctions().find(name);
    if (it == eshkol::llvm_codegen_detail::replVariadicFunctions().end() || !it->second.second) {
        return -1;
    }
    return static_cast<int64_t>(it->second.first);
}

void eshkol_repl_register_lambda_name(const char* var_name, const char* lambda_name) {
    if (!var_name || !lambda_name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replLambdaNames()[var_name] = lambda_name;
}

void eshkol_repl_register_sexpr(const char* sexpr_name, uint64_t sexpr_value) {
    if (!sexpr_name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    g_repl_sexpr_values[sexpr_name] = sexpr_value;
}

/* REPL LAST-VALUE CAPTURE — see commentary at g_repl_last_value declaration.
 *
 * The JIT-compiled top-level expression body emits a single call to
 * eshkol_repl_capture_last_value(&v), where `v` is the tagged-value form of
 * the last expression's result (raw i64/double values are wrapped via
 * ensureTaggedValue() before the call). The JIT host reads the slot back
 * via eshkol_repl_get_last_value() right after eval_func returns.
 *
 * No mutex: the slot is thread_local, so each REPL worker thread sees only
 * its own value. Clearing happens at the start of every executeTagged()
 * invocation so a parse-only or codegen-error path can't leak a stale
 * value from the previous evaluation.
 */
/* The HoTT type the type checker infers for one REPL form, printed by the
 * shared type relation (TypeEnvironment::getTypeName) -- what `:type`
 * reports. Functions the session has defined are in scope with the same
 * signatures compilation gives them (seedTypeCheckerWithReplFunctions).
 * Returns a malloc'd string the caller frees, or NULL when the checker
 * cannot synthesize a type for the form. */
char* eshkol_repl_infer_type_name(eshkol_ast_t* ast) {
    if (!ast) return nullptr;
    eshkol::hott::TypeEnvironment type_env;
    eshkol::hott::TypeChecker type_checker(type_env, /*strict_types=*/false,
                                           /*unsafe_mode=*/true);
    seedTypeCheckerWithReplFunctions(type_checker, type_env);
    eshkol::hott::TypeCheckResult result = type_checker.synthesize(ast);
    if (!result.success) return nullptr;
    return strdup(type_env.getTypeName(result.inferred_type).c_str());
}

void eshkol_repl_capture_last_value(const eshkol_tagged_value_t* v) {
    if (!v) {
        g_repl_last_value_set = false;
        return;
    }
    g_repl_last_value = *v;
    g_repl_last_value_set = true;
}

bool eshkol_repl_get_last_value(eshkol_tagged_value_t* out) {
    if (!out) return false;
    if (!g_repl_last_value_set) return false;
    *out = g_repl_last_value;
    return true;
}

void eshkol_repl_clear_last_value(void) {
    g_repl_last_value_set = false;
    g_repl_last_value.type = ESHKOL_VALUE_NULL;
    g_repl_last_value.flags = 0;
    g_repl_last_value.reserved = 0;
    g_repl_last_value.data.raw_val = 0;
}

void eshkol_repl_register_private_symbol(const char* name) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replPrivateSymbols().insert(name);
}

bool eshkol_repl_is_private_symbol(const char* name) {
    if (!name) return false;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    return eshkol::llvm_codegen_detail::replPrivateSymbols().find(name) != eshkol::llvm_codegen_detail::replPrivateSymbols().end();
}

void eshkol_repl_mark_user_variable(const char* name) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replUserVariableNames().insert(name);
    // Mutual exclusion: shed any prior function-binding metadata so the
    // latest definition wins (the slot itself is left in place for old
    // compiled code, but lookups for `name` now find a variable).
    eshkol::llvm_codegen_detail::replUserFunctionNames().erase(name);
    eshkol::llvm_codegen_detail::replFunctionAddresses().erase(name);
    eshkol::llvm_codegen_detail::replFunctionArities().erase(name);
    eshkol::llvm_codegen_detail::replLambdaNames().erase(name);
}

void eshkol_repl_mark_user_function(const char* name) {
    if (!name) return;
    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
    eshkol::llvm_codegen_detail::replUserFunctionNames().insert(name);
    eshkol::llvm_codegen_detail::replUserVariableNames().erase(name);
    eshkol::llvm_codegen_detail::replSymbolAddresses().erase(name);
}

void eshkol_register_external_functions(const eshkol_ast_t* asts, size_t num_asts) {
    if (!asts || num_asts == 0) return;

    std::lock_guard<std::mutex> lock(g_external_mutex);

    for (size_t i = 0; i < num_asts; i++) {
        const eshkol_ast_t* ast = &asts[i];

        // Look for define operations that are function definitions
        if (ast->type != ESHKOL_OP) continue;
        if (ast->operation.op != ESHKOL_DEFINE_OP) continue;
        if (!ast->operation.define_op.is_function) continue;
        if (!ast->operation.define_op.name) continue;

        std::string func_name = ast->operation.define_op.name;
        size_t num_params = ast->operation.define_op.num_params;
        bool is_variadic = ast->operation.define_op.is_variadic != 0;

        g_external_functions[func_name] = {num_params, is_variadic};

        eshkol_info("Registered external function: %s (params=%zu, variadic=%s)",
                   func_name.c_str(), num_params, is_variadic ? "yes" : "no");
    }
}

void eshkol_print_llvm_ir(LLVMModuleRef module_ref) {
    if (!module_ref) return;
    
    Module* module = unwrap(module_ref);
    module->print(outs(), nullptr);
}

int eshkol_dump_llvm_ir_to_file(LLVMModuleRef module_ref, const char* filename) {
    if (!module_ref || !filename) return -1;

    Module* module = unwrap(module_ref);
    return atomic_write_file(filename, "LLVM IR", [&](raw_fd_ostream& file) {
        module->print(file, nullptr);
    });
}

int eshkol_compile_llvm_ir_to_object(LLVMModuleRef module_ref, const char* filename) {
    if (!module_ref || !filename) return -1;

    Module* module = lookup_registered_module(module_ref);
    if (!module) {
        eshkol_error("Invalid LLVM module reference");
        return -1;
    }

    try {
        // Verify module before attempting object generation (debug builds only for speed)
        #ifndef NDEBUG
        std::string verify_error;
        raw_string_ostream verify_stream(verify_error);
        if (verifyModule(*module, &verify_stream)) {
            eshkol_error("Module verification failed before object generation: %s", verify_error.c_str());
            return -1;
        }
        #endif

        // Initialize target (use cached values for speed).  Release stdlib
        // subprocesses may select a portable CPU/features pair via the
        // internal environment contract described above.
        initializeCachedTargetInfo();

#if LLVM_VERSION_MAJOR >= 21
        Triple current_module_triple = module->getTargetTriple();
        const bool module_has_target = !current_module_triple.str().empty();
        Triple object_triple = module_has_target
            ? current_module_triple
            : Triple(g_cached_target_triple);
        const std::string object_triple_str = object_triple.str();
        module->setTargetTriple(object_triple);
#else
        std::string current_module_triple = module->getTargetTriple();
        const bool module_has_target = !current_module_triple.empty();
        std::string object_triple_str = module_has_target
            ? current_module_triple
            : g_cached_target_triple;
        Triple object_triple(object_triple_str);
        module->setTargetTriple(object_triple_str);
#endif

        std::string error;
#if LLVM_VERSION_MAJOR >= 21
        const Target* target = TargetRegistry::lookupTarget(object_triple, error);
#else
        const Target* target = TargetRegistry::lookupTarget(object_triple_str, error);
#endif
        if (!target) {
            eshkol_error("Failed to lookup target: %s", error.c_str());
            return -1;
        }

        // Create target machine with configured optimization level.
        //
        // CodeModel selection:
        //   - AArch64: use Large. The default Small/Medium models emit
        //     direct BL/ADRP+ADD calls limited to ±128 MiB; libeshkol-
        //     static.a + user code routinely exceeds that on Linux ARM64
        //     and the linker fails with "R_AARCH64_CALL26: relocation
        //     truncated to fit". Large emits `movk/movz/blr` sequences
        //     that resolve to absolute 64-bit addresses, eliminating
        //     the reach limit at a small per-call code-size cost.
        //   - x86_64 / others: leave at default (nullopt → small/medium
        //     per ABI). Range overflow doesn't bite there.
        std::optional<llvm::CodeModel::Model> code_model;
        // AArch64 Linux/macOS use the Large code model to escape the ±128 MiB
        // BL/ADRP reach limit (libeshkol-static + user code exceed it).
        //
        // windows-arm64 deliberately does NOT: the AArch64-COFF Large model
        // emits prologues whose size the SEH (.seh_*) unwind directives don't
        // match ("Incorrect size for <fn> prologue"), and even if it linked it
        // would corrupt Eshkol's exception handling — `_setjmpex`/`longjmp` on
        // Windows unwind via SEH, so wrong .pdata/.xdata breaks raise/guard.
        // Instead windows-arm64 keeps the small model (correct SEH) and shrinks
        // the binary below the thunk-convergence threshold via function/data
        // sections + /OPT:REF dead-stripping (see the linker flags below).
        const bool object_is_aarch64_windows =
            object_triple.getArch() == Triple::aarch64 && object_triple.isOSWindows();
        // A bare-metal module is one linked image placed by a link script, so
        // it takes the embedded description's static, small-model setup
        // instead (see embeddedTargetForModule).
        const eshkol::profile::EmbeddedTarget* embedded_target =
            embeddedTargetForModule(*module);
        const bool is_kernel_module = moduleIsFreestandingKernel(*module);
        const bool use_large_aarch64_code_model =
            !embedded_target &&
            object_triple.getArch() == Triple::aarch64 && !object_triple.isOSWindows();
        if (use_large_aarch64_code_model) {
            code_model = llvm::CodeModel::Large;
        }

        TargetOptions target_options;
        if (embedded_target) {
            applyEmbeddedTargetOptions(*embedded_target, target_options, is_kernel_module);
            if (embedded_target->code_model == eshkol::profile::CodeModel::Medium) {
                code_model = llvm::CodeModel::Medium;
            }
        }
        if (object_is_aarch64_windows) {
            // Emit each function/datum in its own COFF section so lld-link's
            // /OPT:REF can dead-strip everything the small test binary doesn't
            // transitively reference — keeping it small enough that small-model
            // BL/ADRP thunks converge (no Large model needed → SEH stays valid).
            target_options.FunctionSections = true;
            target_options.DataSections = true;
        }
        auto codegen_opt = getCodeGenOptLevel();
        // B-7: keep per-function optnone+noinline on giant generated functions
        // instead of demoting the entire module to CodeGenOptLevel::None, so
        // normal neighbor functions retain full backend optimization.
        constexpr unsigned kMaxBackendOptInstructions = 50000;
        for (llvm::Function& fn : *module) {
            if (!fn.isDeclaration() && !fn.hasOptNone() &&
                fn.getInstructionCount() > kMaxBackendOptInstructions) {
                fn.removeFnAttr(llvm::Attribute::AlwaysInline);
                fn.removeFnAttr(llvm::Attribute::OptimizeForSize);
                fn.removeFnAttr(llvm::Attribute::MinSize);
                fn.addFnAttr(llvm::Attribute::NoInline);
                fn.addFnAttr(llvm::Attribute::OptimizeNone);
                eshkol_info("Backend codegen demoted '%s' (%u instructions) to optnone+noinline",
                            fn.getName().str().c_str(), fn.getInstructionCount());
            }
        }
        const bool use_host_cpu_features =
            !embedded_target && (object_triple_str == g_cached_target_triple);
        const std::string cpu_name = embedded_target ? std::string(embedded_target->cpu)
            : (use_host_cpu_features ? g_cached_cpu_name : std::string("generic"));
        const std::string feature_string = embedded_target
            ? effectiveEmbeddedTargetFeatures(*embedded_target, is_kernel_module)
            : (use_host_cpu_features ? g_cached_features : std::string());
        const Reloc::Model reloc_model = embedded_target ? Reloc::Static : Reloc::PIC_;
        std::unique_ptr<TargetMachine> target_machine(
#if LLVM_VERSION_MAJOR >= 21
            target->createTargetMachine(object_triple, cpu_name, feature_string,
                                       target_options, reloc_model, code_model,
                                       codegen_opt));
#else
            target->createTargetMachine(object_triple_str, cpu_name, feature_string,
                                       target_options, reloc_model, code_model,
                                       codegen_opt));
#endif

        if (!target_machine) {
            eshkol_error("Failed to create target machine for %s", object_triple_str.c_str());
            return -1;
        }

        // Set data layout
        module->setDataLayout(target_machine->createDataLayout());

        // Run LLVM optimization passes before codegen (respects -O level)
        auto phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("optimizeModule", "begin", *module, filename,
                                std::string(), object_triple_str, cpu_name);
        optimizeModule(*module, target_machine.get());
        // At -O0, an unused user extern still has an internal capability gate.
        // Its unreachable call would make the native linker require the symbol.
        // Keep every referenced gate, including references from llvm.used.
        for (auto next = module->begin(); next != module->end();) {
            Function& candidate = *next++;
            if (candidate.hasInternalLinkage() && candidate.use_empty() &&
                candidate.getName().starts_with("__eshkol_ffi_gate.")) {
                candidate.eraseFromParent();
            }
        }

        auto phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        eshkol::timing::report("llvm-opt", phase_start);
        trace_object_emit_phase("optimizeModule", "end", *module, filename,
                                std::string(), object_triple_str, cpu_name,
                                phase_elapsed.count());

        // Emit to a same-directory temporary file first. LLVM opens the output
        // before running the backend, so direct final-path emission can publish
        // a 0-byte object if codegen/fixups fail.
        SmallString<256> temp_path;
        int temp_fd = -1;
        std::string temp_model = std::string(filename) + ".tmp-%%%%%%";
        std::error_code ec =
            sys::fs::createUniqueFile(temp_model, temp_fd, temp_path, sys::fs::OF_None);
        if (ec) {
            eshkol_error("Failed to open temporary object file for %s: %s",
                         filename, ec.message().c_str());
            return -1;
        }

        std::string temp_filename = temp_path.str().str();
        ScopedObjectTempFile temp_cleanup(temp_filename);
        raw_fd_ostream dest(temp_fd, true);
        temp_fd = -1;

        const unsigned int emit_timeout_seconds = object_emit_timeout_seconds();
        ScopedObjectEmitWatchdog emit_watchdog(
            emit_timeout_seconds,
            *module,
            filename,
            temp_filename,
            object_triple_str,
            cpu_name);

        // Create pass manager and emit object file
        legacy::PassManager pass_manager;
        emit_watchdog.set_phase(
            "addPassesToEmitFile",
            "stalled while constructing LLVM backend emission passes; final object was not published");
        phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("addPassesToEmitFile", "begin", *module, filename,
                                temp_filename, object_triple_str, cpu_name);
        if (target_machine->addPassesToEmitFile(pass_manager, dest, nullptr,
                                              ESHKOL_CODEGEN_FILETYPE)) {
            eshkol_error("Target machine cannot emit object files");
            dest.close();
            if (dest.has_error()) {
                dest.clear_error();
            }
            return -1;
        }
        phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        trace_object_emit_phase("addPassesToEmitFile", "end", *module, filename,
                                temp_filename, object_triple_str, cpu_name,
                                phase_elapsed.count());

        // FastISel's tied register copies make LLVM's Two-Address pass
        // quadratic on long AArch64 expression blocks at -O0. SelectionDAG
        // avoids that copy pattern without changing IR or enabling optimization.
        // addPassesToEmitFile resets these flags from LLVM's global defaults,
        // so apply the per-target policy after constructing the pipeline.
        if (g_optimization_level == 0 &&
            object_triple.getArch() == Triple::aarch64) {
            target_machine->setO0WantsFastISel(false);
            target_machine->setFastISel(false);
        }

        emit_watchdog.set_phase(
            "pass_manager.run",
            "stalled inside LLVM backend codegen/MC/fixup emission; final object was not published; set ESHKOL_OBJECT_EMIT_TIMEOUT_SECONDS=0 to disable watchdog");
        phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("pass_manager.run", "begin", *module, filename,
                                temp_filename, object_triple_str, cpu_name);
        pass_manager.run(*module);
        phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        eshkol::timing::report("native-codegen", phase_start);
        trace_object_emit_phase("pass_manager.run", "end", *module, filename,
                                temp_filename, object_triple_str, cpu_name,
                                phase_elapsed.count());
        emit_watchdog.finish();

        phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("flush_close", "begin", *module, filename,
                                temp_filename, object_triple_str, cpu_name);
        dest.flush();
        dest.close();
        if (dest.has_error()) {
            std::error_code write_ec = dest.error();
            eshkol_error("Failed to write object file %s: %s",
                         filename, write_ec.message().c_str());
            dest.clear_error();
            return -1;
        }
        phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        trace_object_emit_phase("flush_close", "end", *module, filename,
                                temp_filename, object_triple_str, cpu_name,
                                phase_elapsed.count());

        // Check if output file is empty (indicates silent failure)
        uint64_t object_size = 0;
        phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("stat_temp_object", "begin", *module, filename,
                                temp_filename, object_triple_str, cpu_name);
        ec = sys::fs::file_size(temp_filename, object_size);
        if (ec) {
            eshkol_error("Failed to stat temporary object file %s: %s",
                         temp_filename.c_str(), ec.message().c_str());
            return -1;
        }
        if (object_size == 0) {
            eshkol_error("Object file generation produced empty file - module may be invalid");
            return -1;
        }
        phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        trace_object_emit_phase("stat_temp_object", "end", *module, filename,
                                temp_filename, object_triple_str, cpu_name,
                                phase_elapsed.count());

        phase_start = std::chrono::steady_clock::now();
        trace_object_emit_phase("publish_object", "begin", *module, filename,
                                temp_filename, object_triple_str, cpu_name);
        ec = sys::fs::rename(temp_filename, filename);
        if (ec) {
            eshkol_error("Failed to publish object file %s: %s",
                         filename, ec.message().c_str());
            return -1;
        }
        temp_cleanup.dismiss();
        phase_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - phase_start);
        trace_object_emit_phase("publish_object", "end", *module, filename,
                                temp_filename, object_triple_str, cpu_name,
                                phase_elapsed.count());

        eshkol_info("Successfully generated object file: %s", filename);
        return 0;
        
    } catch (const std::exception& e) {
        eshkol_error("Exception during object file generation: %s", e.what());
        return -1;
    }
}

int eshkol_compile_llvm_ir_to_bitcode(LLVMModuleRef module_ref, const char* filename) {
    if (!module_ref || !filename) return -1;

    Module* module = lookup_registered_module(module_ref);
    if (!module) {
        eshkol_error("Module not found in registry for bitcode emission");
        return -1;
    }

    if (atomic_write_file(filename, "bitcode", [&](raw_fd_ostream& dest) {
            WriteBitcodeToFile(*module, dest);
        }) != 0) {
        return -1;
    }
    eshkol_info("Successfully generated bitcode file: %s", filename);
    return 0;
}

int eshkol_compile_llvm_ir_to_executable(LLVMModuleRef module_ref, const char* filename,
                                        const char* const* lib_paths, size_t num_lib_paths,
                                        const char* const* linked_libs, size_t num_linked_libs) {
    if (!module_ref || !filename) return -1;

    const auto output_path = eshkol::platform::with_executable_suffix(filename);

    // First compile to a PID- and sequence-scoped temporary object file so an
    // interrupted build never leaves a shared `.tmp.o` reservation behind.
    static std::atomic<uint64_t> temp_obj_counter{0};
    const uint64_t temp_seq = temp_obj_counter.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const unsigned long long pid_val = static_cast<unsigned long long>(_getpid());
#else
    const unsigned long long pid_val = static_cast<unsigned long long>(getpid());
#endif
    std::string temp_obj = output_path.generic_string() + "." +
                           std::to_string(pid_val) + "." +
                           std::to_string(temp_seq) + ".tmp.o";
    if (eshkol_compile_llvm_ir_to_object(module_ref, temp_obj.c_str()) != 0) {
        std::error_code ec;
        std::filesystem::remove(temp_obj, ec);
        return -1;
    }

    try {
        auto cwd = eshkol::platform::current_directory();
        if (!cwd.empty()) {
            auto build_dir = cwd / "build";
            eshkol_debug("Adding library search path: %s", build_dir.string().c_str());
        }

        std::vector<std::string> link_args = {eshkol::platform::cxx_compiler()};
#ifndef _WIN32
        link_args.emplace_back("-fPIE");
#endif
        if (eshkol::llvm_codegen_detail::emitDebugInfo()) {
            link_args.emplace_back("-g");
        }
        link_args.emplace_back(std::filesystem::path(temp_obj).generic_string());

        // Add library search paths FIRST (before -l flags)
        if (lib_paths && num_lib_paths > 0) {
            for (size_t i = 0; i < num_lib_paths; i++) {
                if (lib_paths[i]) {
                    link_args.emplace_back("-L" + std::filesystem::path(lib_paths[i]).generic_string());
                }
            }
        }

        // One shared, location-major resolution for the runtime archive (see
        // platform_runtime.h): $ESHKOL_LIB_DIR, the -L directories, the real
        // executable's own install, the working directory's build trees, then
        // the system prefixes — and within each of those, the split archive
        // before the legacy aggregate. This path used to keep its own copy of
        // the search, which meant the driver and this backend could disagree
        // about which archive a program links; and, like the driver's, it was
        // name-major, so a lower-precedence `libeshkol-runtime.a` outranked
        // the compiler's own `libeshkol-static.a`.
        std::vector<std::string> explicit_lib_dirs;
        if (lib_paths && num_lib_paths > 0) {
            for (size_t i = 0; i < num_lib_paths; i++) {
                if (lib_paths[i] && lib_paths[i][0] != '\0') {
                    explicit_lib_dirs.emplace_back(lib_paths[i]);
                }
            }
        }
        const auto resolved_runtime = eshkol::platform::resolve_install_artifact(
            eshkol::platform::install_library_roots(explicit_lib_dirs),
            {
                eshkol::platform::static_library_name("eshkol-runtime"),
                eshkol::platform::static_library_name("eshkol-static"),
            });
        std::filesystem::path runtime_lib_path =
            resolved_runtime.found() ? std::filesystem::path(resolved_runtime.path)
                                     : std::filesystem::path{};
        if (resolved_runtime.found()) {
            const auto note = eshkol::platform::describe_install_artifact(
                "runtime archive", resolved_runtime);
            if (!note.text.empty()) {
                if (note.severe) {
                    eshkol_warn("%s", note.text.c_str());
                } else {
                    eshkol_notice("%s", note.text.c_str());
                }
            }
        }

        if (!runtime_lib_path.empty()) {
            // libeshkol-runtime.a contains a global constructor —
            // __eshkol_init_parallel_workers — registered into
            // llvm.global_ctors by parallel_llvm_codegen.cpp. The
            // constructor calls __eshkol_register_parallel_workers
            // with the LLVM-emitted worker function pointers, which
            // is how the C-side parallel runtime (parallel_codegen.cpp)
            // resolves the workers it dispatches into for
            // (parallel-execute), (parallel-map), (parallel-fold),
            // (parallel-filter). Without that ctor running, those
            // builtins all error with `worker not registered (stdlib
            // not loaded?)` and silently return ().
            //
            // GNU ld.bfd preserves the ctor automatically because of
            // the special handling for `llvm.global_ctors` /
            // `__CTOR_LIST__`. lld is more aggressive about GC'ing
            // the section containing the ctor's callee, which on
            // AArch64 (where we use -fuse-ld=lld for the
            // R_AARCH64_CALL26 reach issue — see below) makes the
            // user binary silently lose its parallel-execute support.
            //
            // Force-load every object (including the constructor) on
            // platforms where generated binaries need the static archive
            // constructor path. Windows user binaries must not force-load
            // the monolithic compiler archive: that drags LLVM's command-line
            // registries into ordinary generated executables.
#if defined(__APPLE__)
            link_args.emplace_back("-Wl,-force_load," + runtime_lib_path.generic_string());
#elif defined(_WIN32)
            link_args.emplace_back(runtime_lib_path.generic_string());
#else
            link_args.emplace_back("-Wl,--whole-archive");
            link_args.emplace_back(runtime_lib_path.generic_string());
            link_args.emplace_back("-Wl,--no-whole-archive");
#endif
            eshkol_debug("Linking with library: %s", runtime_lib_path.string().c_str());

            // Also link agent FFI library if available (terminal, crypto, regex, sqlite)
            auto agent_ffi_path = runtime_lib_path.parent_path() /
                eshkol::platform::static_library_name("eshkol-agent-ffi");
            if (std::filesystem::exists(agent_ffi_path)) {
                link_args.emplace_back(agent_ffi_path.generic_string());
                eshkol_debug("Linking agent FFI: %s", agent_ffi_path.string().c_str());
                // Replay the exact dependency closure CMake discovered for
                // this build.  Do not unconditionally add optional PCRE2 or
                // SQLite short names: runtime-only hosts may intentionally
                // omit their development-link symlinks, and in that case the
                // corresponding agent modules were not compiled at all.
                append_host_agent_ffi_dependency_link_args(
                    link_args, agent_ffi_path.parent_path());
            }
        } else {
            link_args.emplace_back(
                (std::filesystem::path("build") / eshkol::platform::static_library_name("eshkol-runtime")).generic_string()
            );
            eshkol_debug("WARNING: Could not resolve runtime library path, falling back to build directory");
        }

        // The split runtime archive intentionally has no LLVM dependencies.
        // Keep the compiler's LLVM closure only for the legacy monolithic
        // eshkol-static fallback; otherwise installed packages inherit
        // absolute build-machine SDK paths and are not relocatable.
        const bool uses_legacy_compiler_archive =
            runtime_lib_path.filename() ==
            eshkol::platform::static_library_name("eshkol-static");
        if (uses_legacy_compiler_archive) {
            append_host_llvm_link_args(link_args);
        }
        append_host_tensorcore_link_args(link_args);

        // Add linked libraries
        if (linked_libs && num_linked_libs > 0) {
            for (size_t i = 0; i < num_linked_libs; i++) {
                if (linked_libs[i]) {
                    link_args.emplace_back("-l" + std::string(linked_libs[i]));
                }
            }
        }

        // Add BLAS framework/library (required for libeshkol-static.a BLAS functions)
#ifdef __APPLE__
        link_args.emplace_back("-framework");
        link_args.emplace_back("Accelerate");
#endif

        // Configured hosted-runtime dependencies are cross-platform. In a
        // quantum build this includes Moonlab even when no agent module is
        // required; on Linux/Windows it also carries BLAS/CUDA/crypto system
        // libraries. This used to be skipped on Apple, leaving standalone
        // quantum AOT binaries with unresolved moonlab_* symbols even though
        // the JIT and compiler process were linked correctly.
        if (!append_host_runtime_link_args(link_args)) {
            std::filesystem::remove(temp_obj);
            return -2;
        }

        // Add GPU frameworks/libraries (for GPU-accelerated tensor operations)
#ifdef __APPLE__
        link_args.emplace_back("-framework");
        link_args.emplace_back("Metal");
        link_args.emplace_back("-framework");
        link_args.emplace_back("MetalPerformanceShaders");
        link_args.emplace_back("-framework");
        link_args.emplace_back("Foundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreFoundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreGraphics");
        // Resolve libobjc portably via the macOS SDK lib dir (see
        // eshkol-run.cpp): a bare -lobjc misses the default search path on a
        // freshly-built binary on a non-builder host.
        {
            const std::string sdk_lib = eshkol::platform::macos_sdk_lib_dir();
            if (!sdk_lib.empty()) {
                link_args.emplace_back("-L" + sdk_lib);
            }
        }
        link_args.emplace_back("-lobjc");

        // Security framework: lib/core/crypto_primitives.c's
        // SecRandomCopyBytes() (eshkol_random_bytes/eshkol_random_hex) needs
        // it. That file is part of the eshkol-runtime archive force-loaded
        // unconditionally above (runtime_lib_path), so this must be added
        // unconditionally too — not only inside the `agent_ffi_path exists`
        // branch above, which historically was the sole source of this
        // framework flag back when the crypto symbols lived in the optional
        // eshkol-agent-ffi archive. See Noesis bug report #2 (2026-07-04).
        link_args.emplace_back("-framework");
        link_args.emplace_back("Security");
        // Core Graphics: the runtime archive's window layer
        // (lib/platform/window/window_cocoa.m) calls it directly.
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreGraphics");
#endif

#ifdef __APPLE__
        link_args.emplace_back("-Wl,-stack_size,0x20000000");
#elif defined(_WIN32)
        link_args.emplace_back("-fuse-ld=lld");
#ifdef __MINGW32__
        link_args.emplace_back("-Wl,--stack,536870912");
#else
        link_args.emplace_back("-Xlinker");
        link_args.emplace_back("/STACK:536870912");
        // windows-arm64: dead-strip unreferenced function/data sections so the
        // statically-linked stdlib/runtime is pruned to what the binary uses,
        // keeping it small enough that small-model BL/ADRP range-extension
        // thunks converge (avoids the AArch64-COFF Large-model SEH breakage).
        // Paired with FunctionSections/DataSections in the object emit above.
#if LLVM_VERSION_MAJOR >= 21
        const Triple executable_triple = unwrap(module_ref)->getTargetTriple();
#else
        const Triple executable_triple(unwrap(module_ref)->getTargetTriple());
#endif
        if (executable_triple.getArch() == llvm::Triple::aarch64) {
            link_args.emplace_back("-Xlinker");
            link_args.emplace_back("/OPT:REF");
            link_args.emplace_back("-Xlinker");
            link_args.emplace_back("/OPT:ICF");
        }
#endif
#elif defined(__linux__)
        link_args.emplace_back("-Wl,-z,stack-size=536870912");
        // --export-dynamic places static-linked symbols into the dynamic
        // symbol table so dlsym(RTLD_DEFAULT, …) can find them at runtime.
        // parallel_codegen.cpp's lazy worker resolver uses this to recover
        // the LLVM-generated workers when the .init_array constructor that
        // would normally have registered them was silently skipped (see
        // eshkol_parallel_workers_lazy_resolve in parallel_codegen.cpp).
        link_args.emplace_back("-Wl,--export-dynamic");
        // ── AArch64 Linux: linker selection ───────────────────────────
        // Codegen uses CodeModel::Large for AArch64 (see target machine
        // creation below) which handles the primary R_AARCH64_CALL26
        // reach issue. Ubuntu 22.04's GNU ld 2.38, however, hits a
        // separate problem: the Cortex-A53 erratum-843419 stub table
        // is enabled by default and itself overflows on the biggest
        // user binaries we link, with a `--no-fix-…` form that 2.38
        // doesn't accept and a `=adr` variant whose interaction with
        // CodeModel::Large triggers BFD assertion failures and
        // segfaults inside ld itself (elfnn-aarch64.c:5362).
        //
        // LLVM's lld has none of these limits — it handles arbitrary-
        // size text sections natively and is shipped with every LLVM
        // 21 install we already require. -fuse-ld=lld is a clang/g++
        // driver flag that swaps the linker without changing anything
        // else about the link line.
#  if defined(__aarch64__) || defined(__arm64__)
        if (eshkol_lld_on_path()) link_args.emplace_back("-fuse-ld=lld");
#  endif
#endif

        link_args.emplace_back("-o");
        link_args.emplace_back(output_path.generic_string());
#if !defined(_WIN32) && !defined(__APPLE__)
        link_args.emplace_back("-lm");
        // libdl: parallel_codegen.cpp uses dlsym(RTLD_DEFAULT, …)
        // for lazy LLVM-worker symbol resolution (Linux AArch64 +
        // lld doesn't run the .ctors / .init_array entries that
        // would normally register them at startup, see comment in
        // parallel_codegen.cpp::eshkol_parallel_workers_lazy_resolve).
        link_args.emplace_back("-ldl");
#endif

        std::string link_cmd;
        for (const auto& arg : link_args) {
            if (!link_cmd.empty()) {
                link_cmd.push_back(' ');
            }
            link_cmd += eshkol::platform::shell_quote(arg);
        }

        eshkol_info("Linking executable: %s", link_cmd.c_str());
        // Shell-free, killable link with a bounded wait so a hung linker fails
        // fast instead of blocking forever.
        const auto link_start = eshkol::timing::Clock::now();
        int result = eshkol::pkg::run_subprocess(
            link_args, nullptr, link_subprocess_timeout_seconds());
        eshkol::timing::report("link", link_start);

        if (result == eshkol::pkg::SUBPROCESS_TIMEOUT) {
            std::remove(temp_obj.c_str());
            eshkol_error("Linking timed out after %u seconds and was aborted "
                         "(set ESHKOL_LINK_TIMEOUT_SECONDS to adjust)",
                         link_subprocess_timeout_seconds());
            return -2;
        }
        if (result != 0) {
            std::remove(temp_obj.c_str());
            eshkol_error("Linking failed with exit code %d", result);
            return -2;
        }

        if (eshkol::llvm_codegen_detail::emitDebugInfo()) {
            const int debug_status = eshkol::backend::finishNativeDebugArtifact(
                output_path, link_subprocess_timeout_seconds());
            if (debug_status != 0) {
                eshkol_error("Debug symbol generation failed with exit code %d "
                             "(macOS requires dsymutil; ESHKOL_DSYMUTIL can select it)",
                             debug_status);
                std::remove(temp_obj.c_str());
                return -1;
            }
        }
        std::remove(temp_obj.c_str());

        eshkol_info("Successfully generated executable: %s", output_path.generic_string().c_str());
        return 0;

    } catch (const std::exception& e) {
        eshkol_error("Exception during executable generation: %s", e.what());
        // Clean up temp file on error
        std::remove(temp_obj.c_str());
        return -1;
    }
}

void eshkol_dispose_llvm_module(LLVMModuleRef module_ref) {
    if (!module_ref) return;

    std::unique_ptr<EshkolLLVMModule> doomed;
    {
        std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
        auto it = g_llvm_modules.find(module_ref);
        if (it != g_llvm_modules.end()) {
            doomed = std::move(it->second);
            g_llvm_modules.erase(it);
        }
    }
}

void eshkol_release_module_for_jit(LLVMModuleRef module_ref) {
    if (!module_ref) return;

    std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
    auto it = g_llvm_modules.find(module_ref);
    if (it != g_llvm_modules.end()) {
        // Release ownership of the module (JIT will take it)
        it->second->module.release();
    }
}

} // end extern "C"

// C++ API: Extract module's LLVMContext for JIT use.
// Releases module ownership (caller takes it) AND extracts context ownership.
// The g_llvm_modules entry is erased to prevent leaks.
// Must be called instead of eshkol_release_module_for_jit when the caller needs
// the module's original context (e.g., to create a proper ThreadSafeModule).
std::unique_ptr<LLVMContext> eshkol_extract_module_context_for_jit(LLVMModuleRef module_ref) {
    if (!module_ref) return nullptr;

    std::lock_guard<std::mutex> lock(g_llvm_modules_mutex);
    auto it = g_llvm_modules.find(module_ref);
    if (it != g_llvm_modules.end()) {
        it->second->module.release();  // Module ownership transfers to caller
        auto ctx = std::move(it->second->context);  // Take context ownership
        g_llvm_modules.erase(it);  // Clean up entry
        return ctx;
    }
    return nullptr;
}



extern "C" {

// WebAssembly target initialization flag


static bool g_wasm_target_initialized = false;

static bool initialize_wasm_target() {
    if (g_wasm_target_initialized) return true;

    // Initialize every target this LLVM was actually built with, using the
    // always-declared C++ TargetSelect API. We deliberately do NOT call the
    // per-target C symbols (LLVMInitializeWebAssembly*) here: those are only
    // declared when the WebAssembly target was compiled into LLVM, so calling
    // them unconditionally fails to build against a reduced-target LLVM (some
    // distro/MSYS2 packages configure only e.g. AArch64;ARM;RISCV;X86, and
    // StableHLO/XLA LLVM builds may omit WebAssembly too). InitializeAll* is a
    // no-op for targets not present and idempotent if already called elsewhere.
    InitializeAllTargetInfos();
    InitializeAllTargets();
    InitializeAllTargetMCs();
    InitializeAllAsmParsers();
    InitializeAllAsmPrinters();

    // Confirm WebAssembly is genuinely available in this build rather than
    // assuming it from the build flavor. The downstream wasm emit path also
    // looks the target up, but checking here gives a precise error early.
    std::string lookup_error;
    // LLVM 21 deprecated and LLVM 24 removed the StringRef overload of
    // lookupTarget; only lookupTarget(const Triple&, std::string&) survives,
    // and Triple's StringRef constructor is explicit, so a bare string literal
    // no longer converts.  Same guard as the other lookupTarget sites below.
#if LLVM_VERSION_MAJOR >= 21
    Triple wasm_probe_triple("wasm32-unknown-unknown");
    if (!TargetRegistry::lookupTarget(wasm_probe_triple, lookup_error)) {
#else
    if (!TargetRegistry::lookupTarget("wasm32-unknown-unknown", lookup_error)) {
#endif
        eshkol_error("WebAssembly target not available in this LLVM build "
                     "(configured targets do not include WebAssembly): %s",
                     lookup_error.c_str());
        return false;
    }
    g_wasm_target_initialized = true;
    return true;
}

int eshkol_compile_llvm_ir_to_wasm(LLVMModuleRef module_ref, uint8_t** output_buffer, size_t* output_size) {
    if (!module_ref || !output_buffer || !output_size) return -1;

    Module* module = lookup_registered_module(module_ref);
    if (!module) {
        eshkol_error("Invalid LLVM module reference");
        return -1;
    }

    try {
        // Initialize WebAssembly target
        if (!initialize_wasm_target()) {
            eshkol_error("Failed to initialize WebAssembly target");
            return -1;
        }

        // Set target triple for WebAssembly
        std::string target_triple = "wasm32-unknown-unknown";
#if LLVM_VERSION_MAJOR >= 21
        Triple wasm_triple(target_triple);
        module->setTargetTriple(wasm_triple);
#else
        module->setTargetTriple(target_triple);
#endif

        // Lookup WebAssembly target
        std::string error;
#if LLVM_VERSION_MAJOR >= 21
        const Target* target = TargetRegistry::lookupTarget(wasm_triple, error);
#else
        const Target* target = TargetRegistry::lookupTarget(target_triple, error);
#endif
        if (!target) {
            eshkol_error("Failed to lookup WebAssembly target: %s", error.c_str());
            return -1;
        }

        // Create target machine for WASM
        TargetOptions target_options;
        // WebAssembly doesn't use CPU features like native targets
        std::string cpu = "generic";
        std::string features = "";

        auto codegen_opt = getCodeGenOptLevel();
        // B-7: keep per-function optnone+noinline on giant generated functions
        // instead of demoting the entire module to CodeGenOptLevel::None, so
        // normal neighbor functions retain full backend optimization.
        constexpr unsigned kMaxBackendOptInstructions = 50000;
        for (llvm::Function& fn : *module) {
            if (!fn.isDeclaration() && !fn.hasOptNone() &&
                fn.getInstructionCount() > kMaxBackendOptInstructions) {
                fn.removeFnAttr(llvm::Attribute::AlwaysInline);
                fn.removeFnAttr(llvm::Attribute::OptimizeForSize);
                fn.removeFnAttr(llvm::Attribute::MinSize);
                fn.addFnAttr(llvm::Attribute::NoInline);
                fn.addFnAttr(llvm::Attribute::OptimizeNone);
                eshkol_info("Backend codegen demoted '%s' (%u instructions) to optnone+noinline",
                            fn.getName().str().c_str(), fn.getInstructionCount());
            }
        }
        // Use Reloc::Static for standalone WASM modules loaded via WebAssembly.instantiate().
        // Reloc::PIC_ generates GOT (Global Offset Table) entries that require a dynamic
        // linker — browsers reject these with "Import GOT.func: module is not an object".
        std::unique_ptr<TargetMachine> target_machine(
#if LLVM_VERSION_MAJOR >= 21
            target->createTargetMachine(wasm_triple, cpu, features,
                                       target_options, Reloc::Static, std::nullopt,
                                       codegen_opt));
#else
            target->createTargetMachine(target_triple, cpu, features,
                                       target_options, Reloc::Static, std::nullopt,
                                       codegen_opt));
#endif

        if (!target_machine) {
            eshkol_error("Failed to create WebAssembly target machine");
            return -1;
        }

        // Set data layout for WASM
        module->setDataLayout(target_machine->createDataLayout());

        // JS-safe re-entry export. scheme_main returns an eshkol_tagged_value
        // by value; the wasm ABI demotes that aggregate return to a caller-
        // allocated sret out-pointer parameter. Exporting the demoted function
        // directly hands that raw ABI to JavaScript, and glue code calling
        // scheme_main(0) makes the epilogue write the return value through
        // address 0 — silently clobbering the first data globals (the site's
        // route buffer lived at address 8, so the SPA router died on the
        // second in-page navigation). Export a zero-argument shim that owns
        // the call instead; the backend gives its call site a shadow-stack
        // return slot, so no JS argument can alias linear memory.
        if (Function* impl = module->getFunction("scheme_main")) {
            if (!impl->isDeclaration() && impl->arg_empty()) {
                impl->setName("scheme_main_impl");
                FunctionType* shim_type =
                    FunctionType::get(Type::getVoidTy(module->getContext()), false);
                Function* shim = Function::Create(
                    shim_type, Function::ExternalLinkage, "scheme_main", module);
                BasicBlock* shim_entry =
                    BasicBlock::Create(module->getContext(), "entry", shim);
                IRBuilder<> shim_builder(shim_entry);
                shim_builder.CreateCall(impl, {});
                shim_builder.CreateRetVoid();
            }
        }

        // Null-guard the bottom of linear memory. The module is emitted as a
        // standalone object with data addresses assigned from 0, so a stray
        // null-pointer store lands on the first data globals and corrupts
        // them without trapping. Reserve the first bytes with a guard global
        // ordered ahead of every other definition; wild null writes land in
        // the guard instead of live program state.
        {
            LLVMContext& guard_ctx = module->getContext();
            ArrayType* guard_type = ArrayType::get(Type::getInt8Ty(guard_ctx), 1024);
            auto* guard = new GlobalVariable(
                *module, guard_type, false, GlobalValue::ExternalLinkage,
                Constant::getNullValue(guard_type), "__eshkol_wasm_null_guard");
            guard->setAlignment(Align(16));
            module->removeGlobalVariable(guard);
            module->insertGlobalVariable(module->globals().begin(), guard);
            appendToUsed(*module, {guard});
        }

        // Export main() and scheme_main() for WASM — required for browser instantiation
        for (auto& func : *module) {
            if (func.getName() == "main" || func.getName() == "scheme_main" ||
                func.getName() == "_start") {
                func.setVisibility(GlobalValue::DefaultVisibility);
                func.setDSOLocal(false);
                // Set wasm export name attribute
                func.addFnAttr("wasm-export-name", func.getName());
            }
        }

        // Dead-strip unreachable code (chiefly unused stdlib) BEFORE optimizing.
        // The module is emitted as a single unlinked object with no
        // wasm-ld --gc-sections pass, so without this every external-linkage
        // stdlib function survives. Internalize all non-exported symbols, then
        // GlobalDCE removes whatever is unreachable from main/scheme_main/_start.
        deadStripWasmModule(*module);

        // Run LLVM optimization passes before WASM codegen
        // Always optimize for WASM (even at -O0) to avoid exceeding local count limits
        optimizeModule(*module, target_machine.get(), /*is_wasm=*/true);

        // Emit to memory buffer
        SmallVector<char, 0> buffer;
        raw_svector_ostream dest(buffer);

        legacy::PassManager pass_manager;
        if (target_machine->addPassesToEmitFile(pass_manager, dest, nullptr,
                                              ESHKOL_CODEGEN_FILETYPE)) {
            eshkol_error("WebAssembly target machine cannot emit object files");
            return -1;
        }

        pass_manager.run(*module);

        // Copy buffer to output
        *output_size = buffer.size();
        *output_buffer = (uint8_t*)malloc(*output_size);
        if (!*output_buffer) {
            eshkol_error("Failed to allocate output buffer for WASM");
            return -1;
        }
        memcpy(*output_buffer, buffer.data(), *output_size);

        eshkol_info("Successfully generated WebAssembly module (%zu bytes)", *output_size);
        return 0;

    } catch (const std::exception& e) {
        eshkol_error("Exception during WebAssembly generation: %s", e.what());
        return -1;
    }
}

int eshkol_compile_llvm_ir_to_wasm_file(LLVMModuleRef module_ref, const char* filename) {
    if (!module_ref || !filename) return -1;

    uint8_t* buffer = nullptr;
    size_t size = 0;

    int result = eshkol_compile_llvm_ir_to_wasm(module_ref, &buffer, &size);
    if (result != 0) {
        return result;
    }

    int write_status = atomic_write_file(filename, "WASM", [&](raw_fd_ostream& file) {
        file.write(reinterpret_cast<const char*>(buffer), size);
    });
    free(buffer);
    if (write_status != 0) {
        return -1;
    }

    eshkol_info("Successfully wrote WebAssembly file: %s", filename);
    return 0;
}

} // extern "C"


#endif // ESHKOL_LLVM_BACKEND_ENABLED
