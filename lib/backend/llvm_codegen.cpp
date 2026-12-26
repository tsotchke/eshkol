/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#include "clause_body.h"
#include "match_pattern_scope.h"
#include <eshkol/frontend/ownership.h>
#include "../core/ascription_tags.h"
#include <functional>
#include <eshkol/core/ast_routing.h>
#include <eshkol/module_resolver.h>
#include <eshkol/core/execution_profile.h>
#include <eshkol/backend/ir_builder.h>
#include <eshkol/backend/noreturn_blocks.h>
#include <eshkol/backend/debug_artifact.h>
#include "eshkol/eshkol.h"
#include <eshkol/llvm_backend.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/syntax_datum.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/semantic_identity.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/frontend/incrementalize.h>
#include <eshkol/frontend/diagnostic.h>
#include <eshkol/frontend/shadowable_ops.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/backend/type_system.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/backend/libm_codegen.h>
#include <eshkol/backend/link_probe.h>
#include <eshkol/backend/closure_capture_scope.h>
#include <eshkol/backend/static_callee_binding.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <eshkol/backend/function_cache.h>
#include <eshkol/backend/memory_codegen.h>
#include <eshkol/backend/codegen_context.h>
#include <eshkol/backend/tagged_value_codegen.h>
#include <eshkol/backend/builtin_declarations.h>
#include <eshkol/backend/arithmetic_codegen.h>
#include <eshkol/backend/control_flow_codegen.h>
#include <eshkol/backend/string_io_codegen.h>
#include <eshkol/backend/binding_codegen.h>
#include <eshkol/backend/collection_codegen.h>
#include <eshkol/backend/function_codegen.h>
#include <eshkol/backend/tensor_codegen.h>
#include <eshkol/backend/autodiff_codegen.h>
#include <eshkol/backend/homoiconic_codegen.h>
#include <eshkol/backend/call_apply_codegen.h>
#include <eshkol/backend/map_codegen.h>
#include <eshkol/backend/tail_call_codegen.h>
#include <eshkol/backend/system_codegen.h>
#include <eshkol/backend/hash_codegen.h>
#include <eshkol/backend/logic_workspace_codegen.h>
#include <eshkol/backend/parallel_codegen.h>
#include <eshkol/backend/tensorcore_codegen.h>
#include <eshkol/types/type_checker.h>
#include <eshkol/types/refinement.h>
#include <eshkol/types/hott_forms.h>
#include <eshkol/types/hole_synthesis.h>
#include <eshkol/types/effect_check.h>
#include <eshkol/frontend/macro_expander.h>
#include <eshkol/build_config.h>
#include <eshkol/logger.h>
#include <eshkol/core/arity_contract.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/runtime_exports.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/unicode.h>
#include <eshkol/pkg/subprocess.h>
#include "../core/arena_memory.h"
static_assert(eshkol::TensorCodegen::TENSOR_DTYPE_EXACT == ESHKOL_TENSOR_DTYPE_EXACT &&
                  eshkol::TensorCodegen::TENSOR_DTYPE_DUAL == ESHKOL_TENSOR_DTYPE_DUAL,
              "TensorCodegen dtype mirrors must match lib/core/arena_memory.h");
#include <sstream>
#include <cstdlib>

// AArch64 Linux links through LLVM's lld when it is present (GNU ld 2.38
// mishandles large user binaries; see lib/backend/llvm_codegen.cpp). A host
// without lld must still link: passing -fuse-ld=lld there fails every link
// with "invalid linker name", so probe the PATH once and fall back to the
// default linker with a warning instead.
bool eshkol_lld_on_path() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    cached = 0;
    const char* path = std::getenv("PATH");
    if (path) {
        std::string dirs(path);
        size_t start = 0;
        while (start <= dirs.size()) {
            size_t end = dirs.find(':', start);
            if (end == std::string::npos) end = dirs.size();
            std::string dir = dirs.substr(start, end - start);
            if (!dir.empty()) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(std::filesystem::path(dir) / "ld.lld", ec)) {
                    cached = 1;
                    break;
                }
            }
            start = end + 1;
        }
    }
    if (cached == 0) {
        std::fprintf(stderr, "[eshkol-run] warning: ld.lld not found on PATH; linking with the "
                             "default linker (large AArch64 binaries may need lld)\n");
    }
    return cached == 1;
}

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
#include <llvm/TargetParser/Host.h>
#include <llvm/TargetParser/SubtargetFeature.h>
#include <llvm/IR/Module.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/MC/TargetRegistry.h>
#include <eshkol/backend/llvm_codegen.h>
namespace eshkol::llvm_codegen_detail { struct ExternalFuncInfo { size_t num_params; bool is_variadic; }; }
using namespace llvm;
using namespace eshkol;

static int g_optimization_level = 0;
static bool g_uses_stdlib = false;

// DEBUG INFO: Flag to enable DWARF debug info generation
// When set, the compiler emits DIBuilder metadata for source-level debugging (lldb, gdb)
static bool g_emit_debug_info = false;
static std::string g_debug_source_filename;
static std::string g_debug_source_directory;
// Source text + filepath for structured error messages with caret display.
// g_source_filepath is a RECORDING spelling (ADR-0021): it is printed in
// diagnostics and embedded as a string constant for runtime error locations,
// so it is the normalized display path, never the absolute host path.
// g_source_hostpath is the path the text was read from, and is never emitted.
static std::string g_source_text;
static std::string g_source_filepath;
static std::string g_source_hostpath;

/* Per-file source text, for diagnostics rendered from a file that is NOT the
 * ambient source context (ESH-0364).
 *
 * The AOT driver inlines every `(require …)`d module's forms into one flat AST
 * array and compiles them as a single unit under a single ambient context — the
 * ENTRY file. Any diagnostic for a form that came from a module therefore
 * printed the entry file's NAME beside the module's LINE number: a location that
 * resolves to real but unrelated source, which is worse than no location at all.
 * (The JIT path was already correct — repl_jit.cpp's executeBatch takes explicit
 * per-module provenance — so the same mistake was named accurately under `-r`
 * and misattributed under `-o`.)
 *
 * Filled lazily and only on a diagnostic path, so the read costs nothing in a
 * clean compile. A file that cannot be read caches an empty string: the
 * diagnostic then prints "file:line:col:" without the source line and caret,
 * which is still a location the reader can act on. */
static std::map<std::string, std::string> g_source_text_by_file;

static const std::string& sourceTextForFile(const std::string& path) {
    static const std::string empty;
    if (path.empty()) return empty;
    if (path == g_source_filepath && !g_source_text.empty()) return g_source_text;
    auto it = g_source_text_by_file.find(path);
    if (it != g_source_text_by_file.end()) return it->second;
    std::string text;
    {
        std::ifstream in(path, std::ios::binary);
        if (in.is_open()) {
            text.assign((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
        }
    }
    return g_source_text_by_file.emplace(path, std::move(text)).first->second;
}

/* Id of the file `g_source_filepath` currently names, or 0 when the ambient
 * context did not come from an interned file. Exists so ScopedAstProvenance
 * can answer "same file?" without resolving the id to a string.
 *
 * This became load-bearing when the node-identity substrate started supplying
 * a file for EVERY node rather than only for top-level forms: the string
 * resolution it replaces takes a process-wide mutex, and running that once per
 * AST node instead of once per top-level form would have made a correctness
 * improvement pay for itself in contention. Now the common case really is the
 * one integer compare the class always claimed. */
static uint32_t g_source_file_id_active = 0;

/* Make a form's originating file the ambient source context for the duration
 * of its codegen, restoring the previous one on the way out. Nodes with no
 * provenance and nodes from the ambient file itself are a no-op, so the cost
 * on the hot path is one integer compare. */


static void codegen_error_at(const eshkol_ast_t* ast, const char* msg, ...) {
    char buffer[2048];
    va_list ap;
    va_start(ap, msg);
    vsnprintf(buffer, sizeof(buffer), msg, ap);
    va_end(ap);

    if (ast && ast->line > 0) {
        eshkol_error_at(
            g_source_filepath.empty() ? nullptr : g_source_filepath.c_str(),
            ast->line, ast->column,
            g_source_text.empty() ? nullptr : g_source_text.c_str(),
            "%s", buffer);
    } else {
        eshkol_error("%s", buffer);
    }
}

// REPL MODE: Global symbol persistence across CodeGenerator instances
// When REPL mode is enabled, symbols persist across evaluations
namespace {
    bool g_repl_mode_enabled = false;
    std::unordered_map<std::string, uint64_t> g_repl_symbol_addresses;     // var_name -> JIT address
    std::unordered_map<std::string, uint64_t> g_repl_function_addresses;   // func_name -> JIT address
    std::unordered_map<std::string, size_t> g_repl_function_arities;       // func_name -> arity
    std::unordered_map<std::string, std::string> g_repl_lambda_names;      // var_name -> lambda_name (e.g., "square" -> "lambda_name")
    std::unordered_map<std::string, uint64_t> g_repl_sexpr_values;         // sexpr_name -> s-expression pointer value
    std::unordered_map<std::string, std::vector<std::string>> g_repl_lambda_captures;  // lambda_name -> capture variable names
    std::unordered_map<std::string, std::pair<size_t, bool>> g_repl_variadic_functions;  // func_name -> (fixed_params, is_variadic)
    std::unordered_set<std::string> g_repl_private_symbols;                // Private symbols (not exported from modules)
    // ── REPL HOT RELOAD ──────────────────────────────────────────────────────
    // The REPL implements live redefinition for ALL top-level bindings using
    // PLT/GOT-style indirection: every reachable binding name resolves at the
    // JIT linker level to a heap slot owned by the REPL host. Redefinition
    // updates the slot's contents; previously-compiled callers automatically
    // pick up the new value on their next access.
    //
    //   Functions  ((define (f x) ...))         → __repl_fwd_<name> slot holds
    //                                              a function pointer; the call
    //                                              site does load+indirect call.
    //                                              Each definition compiles a
    //                                              uniquely-named body
    //                                              (`<name>__rv<N>`) so JIT
    //                                              materialization never sees a
    //                                              symbol clash.
    //
    //   Variables  ((define x 5),                → @<name> is emitted as a pure
    //               (define f (lambda ...)))       external declaration. The
    //                                              REPL host allocates a 16-byte
    //                                              tagged_value heap slot on
    //                                              first definition and registers
    //                                              `@__repl_storage_<name>`
    //                                              as an absolute JIT symbol
    //                                              pointing to it. Stores and
    //                                              loads of that private symbol
    //                                              then naturally write to / read
    //                                              from the shared heap location,
    //                                              so redefinition is just a
    //                                              store. The private storage
    //                                              name avoids clashes with LLVM
    //                                              functions like `log2`.
    //                                              The marker global
    //                                              `__repl_var_<name>` tells the
    //                                              host which externals to back
    //                                              with heap storage.
    std::unordered_set<std::string> g_repl_user_function_names;
    std::unordered_set<std::string> g_repl_user_variable_names;
    std::atomic<int> g_repl_define_counter{0};                             // Monotonic version counter for REPL user functions
    // Functions registered via eshkol_repl_register_native_c_function: their
    // symbols name a C function (compiled by clang/gcc) that takes/returns
    // eshkol_tagged_value_t under the platform C ABI. Clang lowers a 16-byte
    // tagged_value to `[2 x i64]` for AAPCS / SysV register passing, NOT to
    // the IR struct `{i8,i8,i16,i32,i64}` that the JIT uses for Eshkol-to-
    // Eshkol calls. If we declared these C functions with the IR struct ABI,
    // the JIT would pass each field in a separate GPR while the C function
    // expects two i64 GPRs holding the packed bytes, scrambling the args.
    //
    // tryResolveReplFunction() detects membership in this set and emits a
    // thin coercion thunk (struct-ABI on the JIT side, [2 x i64] ABI on the
    // C side) so existing call sites stay untouched. See the comment block
    // in tryResolveReplFunction() for the full coercion sequence.
    std::unordered_set<std::string> g_repl_native_c_functions;
    std::mutex g_repl_mutex;  // Thread safety for REPL symbol access

    static std::string replVarStorageSymbolName(const std::string& name) {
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

    // Resolve the linker symbol name for a REPL-visible global variable.
    // User-defined REPL variables live in private `__repl_storage_*` slots
    // managed by ReplJITContext (hot-reloadable, collision-free with C/libm).
    // Exported data globals discovered from stdlib.bc (e.g. `stream-null`)
    // live under their raw public symbol name in stdlib until shadowed by a
    // user definition. Caller must hold g_repl_mutex.
    static std::string replGlobalStorageSymbolNameLocked(const std::string& name) {
        return g_repl_user_variable_names.count(name) > 0
                   ? replVarStorageSymbolName(name)
                   : name;
    }

    // Compute the LLVM symbol name used to back a top-level user variable's
    // storage. User-program globals MUST NOT be emitted under their raw Scheme
    // name: a name like `free`/`malloc`/`exit` would collide with the C runtime
    // symbol at JIT/AOT link (calling data as code -> SIGBUS at teardown), and a
    // name like `log`/`sin` would clash with an in-module libm function
    // declaration (LLVM auto-renames the GlobalVariable, and two creation sites
    // then produce two distinct `@log.N` slots — a `set!` writes one while a
    // read sees the other, so mutations are silently lost on cached-JIT/AOT).
    // Mangling the symbol removes the whole collision class. See ESH-0092/0103.
    //
    //   is_repl   -> private REPL storage (`__repl_storage_*`, hot-reload aware)
    //   is_public -> raw name (library `provide` bindings and `:external`
    //                references, which must bind cross-object to stdlib.o)
    //   otherwise -> `eshkol_g_`-prefixed, encoded so it can never equal a
    //                C/libm symbol.
    static std::string userGlobalStorageName(const std::string& name,
                                             bool is_repl, bool is_public) {
        if (is_repl) {
            return replVarStorageSymbolName(name);
        }
        if (is_public) {
            return name;
        }
        std::string out = "eshkol_g_";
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

    static void seedTypeCheckerWithReplFunctions(
        eshkol::hott::TypeChecker& type_checker,
        eshkol::hott::TypeEnvironment& type_env) {
        struct ReplFunctionType {
            std::string name;
            size_t arity;
            bool is_variadic;
        };

        std::vector<ReplFunctionType> functions;
        {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            if (!g_repl_mode_enabled) {
                return;
            }

            functions.reserve(g_repl_function_arities.size());
            for (const auto& [name, arity] : g_repl_function_arities) {
                if (g_repl_user_variable_names.find(name) !=
                    g_repl_user_variable_names.end()) {
                    continue;
                }

                size_t fixed_arity = arity;
                bool is_variadic = false;
                auto variadic_it = g_repl_variadic_functions.find(name);
                if (variadic_it != g_repl_variadic_functions.end() &&
                    variadic_it->second.second) {
                    fixed_arity = variadic_it->second.first;
                    is_variadic = true;
                }

                functions.push_back({name, fixed_arity, is_variadic});
            }
        }

        for (const auto& fn : functions) {
            std::vector<eshkol::hott::TypeId> params(
                fn.arity, eshkol::hott::BuiltinTypes::Value);
            type_checker.context().bind(
                fn.name,
                type_env.makeFunctionType(
                    params,
                    eshkol::hott::BuiltinTypes::Value,
                    fn.is_variadic));
        }
    }

    /* REPL LAST-VALUE CAPTURE
     *
     * Bug (2026-05-08, qLLM bridge): top-level expressions evaluated by the
     * REPL JIT (no user-defined `main`) had their results discarded — the
     * generated `main` always emitted `ret i32 0` at line ~2069 below, no
     * matter what the last expression returned. Symptom: every call to
     * eshkol_eval_string("42", ...) and eshkol_eval_string("(+ 1 2)", ...)
     * came back with type=INT64 (correct) but data.int_val=0 (wrong).
     *
     * Fix: codegen now emits a runtime call to
     * eshkol_repl_capture_last_value() after each top-level expression. The
     * JIT-side captures the tagged value into the thread-local slot below.
     * ReplJITContext::executeTagged then reads the slot in preference to
     * the truncated-i32 main return.
     *
     * Thread-local because the REPL JIT may run on multiple worker threads
     * (test fixtures, agent contexts) and each must see only its own value.
     */
    thread_local eshkol_tagged_value_t g_repl_last_value{
        ESHKOL_VALUE_NULL, 0, 0, {.raw_val = 0}
    };
    thread_local bool g_repl_last_value_set = false;

    // External library function registry
    // Populated by eshkol_register_external_functions(), consumed during codegen
    using ExternalFuncInfo = ::eshkol::llvm_codegen_detail::ExternalFuncInfo;
    std::unordered_map<std::string, ExternalFuncInfo> g_external_functions;
    std::mutex g_external_mutex;

    // CACHED TARGET INFO: Avoid recomputing on every compilation
    bool g_target_info_cached = false;
    std::string g_cached_target_triple;
    std::string g_cached_cpu_name;
    std::string g_cached_features;
    bool g_freestanding_codegen = false;
    bool g_freestanding_kernel_codegen = false;

    /* SHARED-LIBRARY EXPORT ABI (--shared-lib, linked-library flavour)
     *
     * When set, library-mode codegen wraps every exported top-level function
     * in a thunk that presents the PLATFORM C ABI for `eshkol_tagged_value_t`
     * instead of LLVM's first-class-struct return/argument convention.  See
     * emitSharedLibraryExportWrappers() for why the two are not the same
     * thing.  Only the LINKED shared library sets this: the relocatable
     * `--shared-lib -c` object flavour (used for the precompiled stdlib and
     * cmake/EshkolCompile.cmake) is consumed by other Eshkol modules that
     * call with the internal struct convention, so it must stay unwrapped.
     */
    bool g_shared_library_exports = false;

    // Initialize the native target description once per compiler process.
    // Normal compiler and JIT processes retain host-specialized codegen.  The
    // stdlib build may set ESHKOL_TARGET_CPU/ESHKOL_TARGET_FEATURES through
    // CMake so release artifacts are optimized for a portable baseline rather
    // than inheriting builder-only ISA extensions (for example AArch64 SVE).
    void initializeCachedTargetInfo() {
        if (g_target_info_cached) {
            return;
        }

        g_cached_target_triple = sys::getDefaultTargetTriple();

        const char* cpu_override = std::getenv("ESHKOL_TARGET_CPU");
        const char* features_override = std::getenv("ESHKOL_TARGET_FEATURES");
        const bool has_cpu_override = cpu_override && cpu_override[0] != '\0';
        const bool has_features_override = features_override != nullptr;

        g_cached_cpu_name = has_cpu_override
            ? std::string(cpu_override)
            : sys::getHostCPUName().str();

        if (has_features_override) {
            // Presence is significant: an explicitly empty value means the
            // target baseline, not the current host's feature set.
            g_cached_features = features_override;
        } else if (has_cpu_override) {
            // Never combine an overridden CPU (especially "generic") with
            // extensions detected from the release builder.
            g_cached_features.clear();
        } else {
            SubtargetFeatures features;
#if LLVM_VERSION_MAJOR >= 21
            auto host_features = sys::getHostCPUFeatures();
#else
            llvm::StringMap<bool> host_features;
            sys::getHostCPUFeatures(host_features);
#endif
            for (auto& feature : host_features) {
                features.AddFeature(feature.first(), feature.second);
            }
            g_cached_features = features.getString();
        }

        g_target_info_cached = true;
    }

    // ── Embedded (bare-metal) target descriptions ───────────────────────────
    //
    // A freestanding --target that names a microcontroller or bare-metal
    // application processor resolves to one row of the embedded target table
    // (eshkol::profile::find_embedded_target).  The module records WHICH row
    // in this module flag, because the canonical LLVM triple alone does not
    // identify the machine (rv64gc/lp64d and rv64imac/lp64 share
    // riscv64-unknown-none-elf).  Every TargetMachine this file creates for
    // the module -- the data-layout one in the constructor and the object
    // emitter -- takes its CPU, features, float ABI, ABI name and relocation
    // model from that row, so instruction selection, the data layout, ELF
    // e_flags and ARM build attributes always agree.
    constexpr const char* kEmbeddedTargetModuleFlag = "eshkol.embedded-target";
    constexpr const char* kFreestandingKernelModuleFlag = "eshkol.freestanding-kernel";
    constexpr const char* kX86_64UserspaceFeatures = "+sse,+sse2";

    const eshkol::profile::EmbeddedTarget* embeddedTargetForModule(const Module& m) {
        if (auto* name = dyn_cast_or_null<MDString>(m.getModuleFlag(kEmbeddedTargetModuleFlag))) {
            return eshkol::profile::find_embedded_target(name->getString().str());
        }
        return nullptr;
    }

    bool moduleIsFreestandingKernel(const Module& m) {
        if (auto* flag = mdconst::dyn_extract_or_null<ConstantInt>(
                m.getModuleFlag(kFreestandingKernelModuleFlag))) {
            return !flag->isZero();
        }
        return false;
    }

    bool usesX86_64UserspaceFeatures(const eshkol::profile::EmbeddedTarget& target,
                                     bool is_kernel) {
        return !is_kernel &&
               target.float_abi == eshkol::profile::FloatAbi::Soft &&
               std::string_view(target.isa) == "x86-64";
    }

    std::string effectiveEmbeddedTargetFeatures(const eshkol::profile::EmbeddedTarget& target,
                                                bool is_kernel) {
        if (usesX86_64UserspaceFeatures(target, is_kernel)) {
            return kX86_64UserspaceFeatures;
        }
        return target.features ? std::string(target.features) : std::string();
    }

    void applyEmbeddedTargetOptions(const eshkol::profile::EmbeddedTarget& target,
                                    TargetOptions& options,
                                    bool is_kernel) {
        if (!usesX86_64UserspaceFeatures(target, is_kernel)) {
            switch (target.float_abi) {
                case eshkol::profile::FloatAbi::Soft:
                    options.FloatABIType = FloatABI::Soft;
                    break;
                case eshkol::profile::FloatAbi::Hard:
                    options.FloatABIType = FloatABI::Hard;
                    break;
                case eshkol::profile::FloatAbi::Default:
                    break;
            }
        }
        if (target.abi && target.abi[0] != '\0') {
            options.MCOptions.ABIName = target.abi;
        }
        // Per-function / per-object sections let a firmware link script and
        // `--gc-sections` keep only what the image references.
        options.FunctionSections = true;
        options.DataSections = true;
    }
}

// Global vector to accumulate lambdas during compilation
static std::vector<LambdaSExprMetadata> pending_lambda_sexprs;

// Only active while this compiler thread emits eager procedure source data.
// A scoped override preserves nesting without changing the codegen class ABI.
static thread_local bool outlining_metadata_cons = false;

// Track the most recently generated lambda name for codegenList
static std::string last_generated_lambda_name;

// HOMOICONIC FIX: Map lambda Function* pointers to their S-expression global names
// This allows codegenList to find the correct S-expression for each inline lambda
static std::unordered_map<Function*, std::string> lambda_sexpr_map;

// MEMOIZATION FIX: Map AST operation pointers to their lambda names
// This prevents exponential IR generation when processing nested lambdas in S-expression generation
static std::unordered_map<const eshkol_operations_t*, std::string> lambda_ast_to_name;



namespace eshkol::llvm_codegen_detail {
bool& replModeEnabled() { return g_repl_mode_enabled; }
std::mutex& replMutex() { return g_repl_mutex; }
std::unordered_map<std::string, uint64_t>& replFunctionAddresses() {
    return g_repl_function_addresses;
}
std::unordered_map<std::string, size_t>& replFunctionArities() {
    return g_repl_function_arities;
}
std::unordered_map<std::string, std::string>& replLambdaNames() {
    return g_repl_lambda_names;
}
std::unordered_set<std::string>& replPrivateSymbols() {
    return g_repl_private_symbols;
}
std::unordered_set<std::string>& replNativeCFunctions() {
    return g_repl_native_c_functions;
}
std::unordered_map<std::string, std::vector<std::string>>& replLambdaCaptures() {
    return g_repl_lambda_captures;
}
std::unordered_map<std::string, uint64_t>& replSymbolAddresses() {
    return g_repl_symbol_addresses;
}
std::unordered_map<std::string, std::pair<size_t, bool>>& replVariadicFunctions() {
    return g_repl_variadic_functions;
}
std::unordered_set<std::string>& replUserVariableNames() {
    return g_repl_user_variable_names;
}
std::unordered_set<std::string>& replUserFunctionNames() {
    return g_repl_user_function_names;
}
std::string replGlobalStorageSymbolNameLocked(const std::string& var_name) {
    return ::replGlobalStorageSymbolNameLocked(var_name);
}
std::string& sourceFilepath() { return g_source_filepath; }
std::string& sourceText() { return g_source_text; }
std::string& lastGeneratedLambdaName() { return last_generated_lambda_name; }
std::vector<LambdaSExprMetadata>& pendingLambdaSExprs() {
    return pending_lambda_sexprs;
}
void codegenErrorAt(const eshkol_ast_t* ast, const char* msg, ...) {
    va_list args;
    va_start(args, msg);
    char buf[1024];
    std::vsnprintf(buf, sizeof(buf), msg, args);
    va_end(args);
    codegen_error_at(ast, "%s", buf);
}
std::unordered_map<llvm::Function*, std::string>& lambdaSExprMap() { return lambda_sexpr_map; }
std::unordered_map<const eshkol_operations_t*, std::string>& lambdaAstToName() { return lambda_ast_to_name; }
bool& outliningMetadataCons() { return outlining_metadata_cons; }
uint32_t& sourceFileIdActive() { return g_source_file_id_active; }
bool& usesStdlib() { return g_uses_stdlib; }
bool& emitDebugInfo() { return g_emit_debug_info; }
}

// Helper function to check if a function name is a lambda name
// Handles both old format "lambda_N" and new format "prefix_lambda_N"
static bool isLambdaName(const std::string& name) {
    // Check for "_lambda_" anywhere (new format with module prefix)
    if (name.find("_lambda_") != std::string::npos) return true;
    // Check for "lambda_" at start (old format, still supported)
    if (name.find("lambda_") == 0) return true;
    return false;
}

static GlobalValue::LinkageTypes publicDefinitionLinkage(bool library_mode) {
    // REPL mode: use ExternalLinkage so the ResourceTracker-based hot-reload
    // path in ReplJITContext::addModule can actually replace definitions on
    // redefine. linkonce_odr would cause LLVM ORC to silently keep the first
    // definition (the "one definition rule" semantics), which defeats hot
    // reload — redefined functions would still point to the old code.
    if (g_repl_mode_enabled) {
        return GlobalValue::ExternalLinkage;
    }
    return library_mode
        ? GlobalValue::LinkOnceODRLinkage
        : GlobalValue::ExternalLinkage;
}

// Scheme allows top-level definitions with ordinary names such as `stat`,
// `open`, `close`, `time`, `free`, or `signal`. Emitting those as unmangled
// global linker symbols shadows libc/POSIX routines invoked by libeshkol and
// system libraries in the same process. Mangle colliding C/POSIX linker names
// uniformly across defining modules and imported declarations while leaving
// explicit C ABI exports (`:export` / `:export-name`) untouched.
static bool isReservedCLinkerSymbol(const std::string& name) {
    static const std::unordered_set<std::string> kReserved = {
        "stat", "lstat", "fstat", "fstatat", "stat64", "lstat64", "fstat64",
        "open", "openat", "creat", "close", "read", "write", "pread", "pwrite",
        "lseek", "pipe", "pipe2", "dup", "dup2", "fcntl", "ioctl", "poll", "ppoll",
        "select", "pselect", "kqueue", "kevent", "epoll_create", "epoll_ctl", "epoll_wait",
        "socket", "socketpair", "bind", "listen", "accept", "accept4", "connect",
        "send", "sendto", "sendmsg", "recv", "recvfrom", "recvmsg", "shutdown",
        "getsockopt", "setsockopt", "getsockname", "getpeername",
        "fork", "vfork", "execve", "execvp", "execv", "execl", "execlp",
        "wait", "waitpid", "kill", "killpg", "raise", "signal", "sigaction",
        "sigprocmask", "alarm", "pause", "exit", "_exit", "_Exit", "abort", "atexit",
        "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat", "rename", "renameat",
        "link", "symlink", "readlink", "realpath", "chmod", "fchmod", "chown", "fchown",
        "access", "faccessat", "truncate", "ftruncate", "chdir", "fchdir", "getcwd",
        "umask", "chroot", "sync", "fsync", "fdatasync", "isatty", "ttyname",
        "opendir", "readdir", "closedir", "mkstemp", "mkdtemp",
        "mmap", "munmap", "mprotect", "msync", "madvise",
        "getpid", "getppid", "getuid", "geteuid", "getgid", "getegid",
        "setuid", "setgid", "setsid", "setpgid", "getpgid",
        "malloc", "calloc", "realloc", "free", "aligned_alloc", "posix_memalign",
        "memcpy", "memmove", "memset", "memcmp", "memchr",
        "strlen", "strnlen", "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strncat",
        "strchr", "strrchr", "strstr", "strtok", "strdup", "strndup", "strerror", "perror",
        "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf", "vsprintf", "vsnprintf",
        "scanf", "fscanf", "sscanf", "puts", "fputs", "putchar", "getchar", "fgets", "fgetc", "fputc",
        "fopen", "fdopen", "freopen", "fclose", "fread", "fwrite", "fseek", "ftell", "rewind", "fflush",
        "remove", "tmpfile", "tmpnam", "setvbuf", "fileno", "feof", "ferror", "clearerr",
        "time", "clock", "clock_gettime", "gettimeofday", "difftime", "mktime",
        "localtime", "localtime_r", "gmtime", "gmtime_r", "strftime",
        "nanosleep", "sleep", "usleep",
        "getenv", "setenv", "unsetenv", "putenv", "system", "popen", "pclose",
        "dlopen", "dlsym", "dlclose", "dlerror",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "exp2", "expm1", "log", "log10", "log2", "log1p",
        "pow", "sqrt", "cbrt", "hypot", "ceil", "floor", "round", "trunc", "fabs", "fmod", "remainder",
        "erf", "erfc", "tgamma", "lgamma", "sinf", "cosf", "expf", "logf", "sqrtf", "powf",
        "rand", "srand", "random", "srandom", "drand48", "srand48",
        "qsort", "bsearch", "atoi", "atol", "atoll", "atof", "strtol", "strtoll", "strtoul", "strtod",
        "isalpha", "isdigit", "isalnum", "isspace", "isupper", "islower", "tolower", "toupper",
        "abs", "labs", "llabs", "div", "ldiv", "lldiv", "index", "rindex",
        "setjmp", "longjmp", "_setjmp", "_longjmp", "sigsetjmp", "siglongjmp"
    };
    return kReserved.find(name) != kReserved.end();
}

static std::string mangleSchemeFunctionLinkerName(const std::string& name) {
    if (isReservedCLinkerSymbol(name)) {
        return "__eshkol_fn_" + name;
    }
    return name;
}

static GlobalValue::LinkageTypes sexprGlobalLinkage(
    bool library_mode,
    GlobalValue::LinkageTypes local_non_windows = GlobalValue::LinkOnceODRLinkage
) {
#ifdef _WIN32
    if (library_mode || g_repl_mode_enabled) {
        return GlobalValue::WeakAnyLinkage;
    }
    return GlobalValue::InternalLinkage;
#else
    return (library_mode || g_repl_mode_enabled)
        ? GlobalValue::LinkOnceODRLinkage
        : local_non_windows;
#endif
}

bool EshkolLLVMCodeGen::ffiPointerArgGuardEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

Value* EshkolLLVMCodeGen::sizeConst(uint64_t n) {
        return ConstantInt::get(size_type, n);
    }

Value* EshkolLLVMCodeGen::intPtrConst(uint64_t n) {
        return ConstantInt::get(intptr_type, n);
    }

Value* EshkolLLVMCodeGen::toIntPtr(Value* v) {
        if (v->getType() == intptr_type) return v;
        if (v->getType()->isIntegerTy()) {
            return builder->CreateIntCast(v, intptr_type, false);
        }
        return v;
    }

void EshkolLLVMCodeGen::markGlobalValueUsed(GlobalValue* value) {
        if (!value) return;
        SmallVector<GlobalValue*, 1> used_values;
        used_values.push_back(value);
        appendToUsed(*module, used_values);
    }

bool EshkolLLVMCodeGen::applyExportedSymbolName(const char* export_name,
                                 const char* source_name,
                                 GlobalValue* value) {
        if (!value || !export_name || g_repl_mode_enabled) {
            return true;
        }

        if (value->getName() == export_name) {
            return true;
        }

        if (GlobalValue* existing = module->getNamedValue(export_name)) {
            if (existing != value) {
                eshkol_error("exported symbol name '%s' for '%s' conflicts with an existing definition",
                             export_name, source_name ? source_name : value->getName().str().c_str());
                markFatalCodegenError();
                return false;
            }
        }

        value->setName(export_name);
        return true;
    }

void EshkolLLVMCodeGen::applyDefineObjectAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def,
                                     GlobalObject* object) {
        if (!object) return;

        if (def.is_weak) {
            object->setLinkage(GlobalValue::WeakAnyLinkage);
        } else if (def.export_symbol && !g_repl_mode_enabled) {
            object->setLinkage(GlobalValue::ExternalLinkage);
            object->setVisibility(GlobalValue::DefaultVisibility);
            object->setDSOLocal(false);
        }

        if (def.link_section) {
            object->setSection(def.link_section);
        }

        applyExportedSymbolName(def.export_name, def.name, object);

        if (def.has_alignment) {
            if (auto* global = dyn_cast<GlobalVariable>(object)) {
                global->setAlignment(Align(def.alignment));
            } else if (auto* function = dyn_cast<Function>(object)) {
                function->setAlignment(Align(def.alignment));
            }
        }

        if (def.is_used) {
            markGlobalValueUsed(object);
        }
    }

void EshkolLLVMCodeGen::applyDefineVariableAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def) {
        if (!def.name) return;

        Value* value = nullptr;
        auto global_it = global_symbol_table.find(def.name);
        if (global_it != global_symbol_table.end()) {
            value = global_it->second;
        } else {
            auto local_it = symbol_table.find(def.name);
            if (local_it != symbol_table.end()) {
                value = local_it->second;
            }
        }

        if (auto* object = dyn_cast_or_null<GlobalObject>(value)) {
            applyDefineObjectAttributes(def, object);
        }
    }

void EshkolLLVMCodeGen::applyDefineFunctionAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def,
                                       Function* function) {
        if (!function) return;
        applyDefineObjectAttributes(def, function);
        if (def.is_no_return) {
            function->addFnAttr(Attribute::NoReturn);
        }
        if (def.is_naked) {
            function->addFnAttr(Attribute::Naked);
            naked_functions_.insert(function);
        }
        if (def.is_interrupt) {
            function->addFnAttr(Attribute::NoRedZone);
            function->addFnAttr(Attribute::NoImplicitFloat);
            function->addFnAttr("eshkol.interrupt", "true");
            interrupt_functions_.insert(function);
            no_alloc_functions_.insert(function);
        }
        if (def.is_no_alloc) {
            function->addFnAttr("eshkol.no-alloc", "true");
            no_alloc_functions_.insert(function);
        }
        if (def.is_arch_hal) {
            function->addFnAttr("eshkol.arch-hal", "true");
            arch_hal_functions_.insert(function);
        }
        if (def.is_fpu_safe) {
            function->addFnAttr("eshkol.fpu-safe", "true");
            fpu_safe_functions_.insert(function);
        }
    }

void EshkolLLVMCodeGen::applyExternFunctionAttributes(const decltype(((eshkol_operations_t*)nullptr)->extern_op)& ext,
                                       Function* function) {
        if (!function) return;
        if (ext.is_weak) {
            function->setLinkage(GlobalValue::ExternalWeakLinkage);
        }
        if (ext.is_no_return) {
            function->addFnAttr(Attribute::NoReturn);
        }
        if (ext.is_no_alloc) {
            function->addFnAttr("eshkol.no-alloc", "true");
            no_alloc_functions_.insert(function);
        }
    }

bool EshkolLLVMCodeGen::homoiconicRegistryEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

bool EshkolLLVMCodeGen::timeoutInterruptPollEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

void EshkolLLVMCodeGen::markFatalCodegenError() {
        fatal_codegen_error_ = true;
    }

EshkolLLVMCodeGen::EshkolLLVMCodeGen(const char* module_name, bool is_library_mode,
                       const char* target_triple,
                       bool is_freestanding_codegen,
                       bool is_freestanding_kernel_codegen) {
        // Determine target BEFORE any type initialization
        bool is_wasm32 = target_triple &&
                          std::string(target_triple).find("wasm32") != std::string::npos;
        library_mode = is_library_mode;
        freestanding_codegen_ = is_freestanding_codegen;
        freestanding_kernel_codegen_ = is_freestanding_kernel_codegen;
        shared_library_exports_ = is_library_mode && g_shared_library_exports;
        wasm_codegen_ = is_wasm32;
        fatal_codegen_error_ = false;
        // Create a sanitized module prefix for lambda naming
        module_prefix = module_name;
        // Replace non-alphanumeric chars with underscore
        for (char& c : module_prefix) {
            if (!std::isalnum(c)) c = '_';
        }
        context = std::make_unique<LLVMContext>();
        module = std::make_unique<Module>(module_name, *context);
        builder = std::make_unique<eshkol::CodegenIRBuilder>(*context);

        // Initialize type system with target awareness
        // wasm32: size_t = i32, native: size_t = i64
        types = std::make_unique<eshkol::TypeSystem>(*context, is_wasm32);

        // Target triple will be set after LLVM target initialization below.
        // The is_wasm32 flag already ensures TypeSystem uses correct size types.

        // Set local type pointers from TypeSystem for backward compatibility
        int64_type = types->getInt64Type();
        int32_type = types->getInt32Type();
        int16_type = types->getInt16Type();
        int8_type = types->getInt8Type();
        int1_type = types->getInt1Type();
        double_type = types->getDoubleType();
        void_type = types->getVoidType();
        ptr_type = types->getPtrType();
        tagged_value_type = types->getTaggedValueType();
        size_type = types->getSizeType();      // i32 on wasm32, i64 on native
        intptr_type = types->getIntPtrType();  // i32 on wasm32, i64 on native

        // Initialize function cache (lazy-loaded C library functions)
        funcs = std::make_unique<eshkol::FunctionCache>(*module, *types);

        current_function = nullptr;
        global_arena = nullptr; // Will be created in generateIR()
        arena_scope_depth = 0; // Initialize arena scope tracking
        ad_mode_active = nullptr; // Will be created in generateIR()
        ad_tape_stack = nullptr; // Will be created in generateIR()
        ad_tape_depth = nullptr; // Will be created in generateIR()

        // Initialize LLVM targets first (required before creating target machine)
        InitializeAllTargetInfos();
        InitializeAllTargets();
        InitializeAllTargetMCs();
        InitializeAllAsmParsers();
        InitializeAllAsmPrinters();

        // Set target triple (use WASM triple if target_triple param is set).
        // A bare-metal --target resolves through the embedded target table
        // to its canonical LLVM triple and machine description.
        const eshkol::profile::EmbeddedTarget* embedded_target =
            target_triple ? eshkol::profile::find_embedded_target(target_triple) : nullptr;
        std::string target_triple_str = embedded_target
            ? std::string(embedded_target->llvm_triple)
            : (target_triple ? std::string(target_triple) : sys::getDefaultTargetTriple());
#if LLVM_VERSION_MAJOR >= 21
        Triple target_triple_obj(target_triple_str);
        module->setTargetTriple(target_triple_obj);
#else
        Triple target_triple_obj(target_triple_str);
        module->setTargetTriple(target_triple_str);
#endif
        if (freestanding_kernel_codegen_) {
            module->addModuleFlag(Module::Error, kFreestandingKernelModuleFlag, 1u);
        }
        if (embedded_target) {
            module->addModuleFlag(Module::Error, kEmbeddedTargetModuleFlag,
                                  MDString::get(*context, embedded_target->name));
            if (target_triple_obj.isRISCV() && embedded_target->abi[0] != '\0') {
                // The RISC-V backend checks this flag against the
                // TargetMachine's ABI name, exactly as for clang -mabi=.
                module->addModuleFlag(Module::Error, "target-abi",
                                      MDString::get(*context, embedded_target->abi));
            }
        }

        // CRITICAL: Set DataLayout early so getTypeAllocSize returns correct values
        // This must be done before any allocations that depend on struct sizes
        // Use the process target configuration for the module's data layout.
        // This is host-specialized by default; the isolated stdlib compiler
        // process can request a baseline CPU for redistributable artifacts.
        initializeCachedTargetInfo();

        std::string error;
#if LLVM_VERSION_MAJOR >= 21
        const Target* target = TargetRegistry::lookupTarget(target_triple_obj, error);
#else
        const Target* target = TargetRegistry::lookupTarget(target_triple_str, error);
#endif
        if (target && !is_wasm32) {
            // Only set data layout for native targets — WASM data layout is set in compile step.
            // Host CPU/features describe only the host triple; any other
            // triple uses its embedded description or the generic baseline,
            // the same rule the object emitter applies.
            TargetOptions options;
            std::string cpu_name = "generic";
            std::string feature_string;
            if (embedded_target) {
                cpu_name = embedded_target->cpu;
                feature_string = effectiveEmbeddedTargetFeatures(*embedded_target, freestanding_kernel_codegen_);
                applyEmbeddedTargetOptions(*embedded_target, options, freestanding_kernel_codegen_);
            } else if (target_triple_str == g_cached_target_triple) {
                cpu_name = g_cached_cpu_name;
                feature_string = g_cached_features;
            }
            std::unique_ptr<TargetMachine> target_machine(
#if LLVM_VERSION_MAJOR >= 21
                target->createTargetMachine(target_triple_obj, cpu_name, feature_string,
                                           options, Reloc::PIC_));
#else
                target->createTargetMachine(target_triple_str, cpu_name, feature_string,
                                           options, Reloc::PIC_));
#endif
            if (target_machine) {
                module->setDataLayout(target_machine->createDataLayout());
                eshkol_debug("Set data layout for target: %s (cpu: %s)",
                            target_triple_str.c_str(), cpu_name.c_str());
            }
        }

        // Register HoTT return types for builtin functions
        registerBuiltinReturnTypes();
    }


namespace eshkol::llvm_codegen_detail {
llvm::GlobalValue::LinkageTypes sexprGlobalLinkage(
    bool library_mode, llvm::GlobalValue::LinkageTypes local_non_windows) {
    return ::sexprGlobalLinkage(library_mode, local_non_windows);
}
std::string& debugSourceFilename() { return g_debug_source_filename; }
std::string& debugSourceDirectory() { return g_debug_source_directory; }
std::string& sourceHostpath() { return g_source_hostpath; }
int& optimizationLevel() { return g_optimization_level; }
bool isLambdaName(const std::string& name) { return ::isLambdaName(name); }
llvm::GlobalValue::LinkageTypes publicDefinitionLinkage(bool library_mode) {
    return ::publicDefinitionLinkage(library_mode);
}
std::string mangleSchemeFunctionLinkerName(const std::string& name) {
    return ::mangleSchemeFunctionLinkerName(name);
}
std::unordered_map<std::string, ExternalFuncInfo>& externalFunctions() { return g_external_functions; }
std::mutex& externalMutex() { return g_external_mutex; }
const std::string& sourceTextForFile(const std::string& path) { return ::sourceTextForFile(path); }
bool& freestandingCodegen() { return g_freestanding_codegen; }
bool& freestandingKernelCodegen() { return g_freestanding_kernel_codegen; }
bool& sharedLibraryExports() { return g_shared_library_exports; }
std::unordered_map<std::string, uint64_t>& replSexprValues() { return g_repl_sexpr_values; }
std::atomic<int>& replDefineCounter() { return g_repl_define_counter; }
bool& replHasLastValue() { return g_repl_last_value_set; }
eshkol_tagged_value_t& replLastValue() { return g_repl_last_value; }
std::map<std::string, std::string>& sourceTextByFile() { return g_source_text_by_file; }
void initializeCachedTargetInfo() { ::initializeCachedTargetInfo(); }
std::string& cachedTargetTriple() { return g_cached_target_triple; }
std::string& cachedCpuName() { return g_cached_cpu_name; }
std::string& cachedCpuFeatures() { return g_cached_features; }
const eshkol::profile::EmbeddedTarget* embeddedTargetForModule(const llvm::Module& module) {
    return ::embeddedTargetForModule(module);
}
bool moduleIsFreestandingKernel(const llvm::Module& module) {
    return ::moduleIsFreestandingKernel(module);
}
std::string effectiveEmbeddedTargetFeatures(const eshkol::profile::EmbeddedTarget& target,
                                            bool freestanding_kernel) {
    return ::effectiveEmbeddedTargetFeatures(target, freestanding_kernel);
}
void applyEmbeddedTargetOptions(const eshkol::profile::EmbeddedTarget& target,
                                llvm::TargetOptions& options,
                                bool freestanding_kernel) {
    ::applyEmbeddedTargetOptions(target, options, freestanding_kernel);
}
std::string userGlobalStorageName(const std::string& name, bool is_repl, bool is_public) {
    return ::userGlobalStorageName(name, is_repl, is_public);
}
void seedTypeCheckerWithReplFunctions(eshkol::hott::TypeChecker& checker, eshkol::hott::TypeEnvironment& env) {
    ::seedTypeCheckerWithReplFunctions(checker, env);
}
} // namespace eshkol::llvm_codegen_detail



#endif // ESHKOL_LLVM_BACKEND_ENABLED
