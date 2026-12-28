// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#include <eshkol/phase_time.h>
#include <llvm/IR/Verifier.h>
#define userGlobalStorageName ::eshkol::llvm_codegen_detail::userGlobalStorageName
#include <eshkol/frontend/ownership.h>
#include <eshkol/frontend/diagnostic.h>
#include <eshkol/frontend/macro_expander.h>
#include <eshkol/types/type_checker.h>
#include <eshkol/types/refinement.h>
#include <eshkol/types/hole_synthesis.h>
#include <eshkol/types/effect_check.h>
#include <eshkol/core/execution_profile.h>
#include <eshkol/backend/debug_artifact.h>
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
#define g_external_functions (::eshkol::llvm_codegen_detail::externalFunctions())
#define g_external_mutex (::eshkol::llvm_codegen_detail::externalMutex())
#define seedTypeCheckerWithReplFunctions ::eshkol::llvm_codegen_detail::seedTypeCheckerWithReplFunctions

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

std::pair<std::unique_ptr<Module>, std::unique_ptr<LLVMContext>> EshkolLLVMCodeGen::generateIR(const eshkol_ast_t* asts, size_t num_asts) {
        try {
            // Reset the per-compilation name uniquifier so two compilations
            // of the same source produce identical IR (reproducible builds).
            name_uniquifier_ = 0;

            // ESH-0214c: this codegen instance can run generateIR() more
            // than once (REPL, chained library compiles); the AST pointers
            // from a prior call are no longer valid and could alias fresh
            // nodes at the same address, so start each compilation with an
            // empty parallel-worker-reachability set (computeParallelWorker-
            // Reachability() below repopulates it from the current program).
            parallel_worker_ast_nodes.clear();
            iter_scope_fn_memo.clear();

            // REPL FIX: Clear stale static state from previous evaluations
            // This prevents duplicate symbol errors when creating lambda_X_sexpr globals
            if (g_repl_mode_enabled) {
                pending_lambda_sexprs.clear();
                lambda_sexpr_map.clear();
                lambda_ast_to_name.clear();
                eshkol_debug("REPL: Cleared stale lambda sexpr state");
            }

            // ===== MACRO EXPANSION PHASE =====
            // Expand all macros before code generation.
            // The macro expander:
            // 1. Collects define-syntax forms to register macros
            // 2. Expands macro calls in remaining ASTs
            // 3. Filters out define-syntax forms (they don't produce runtime code)
            eshkol::MacroExpander macro_expander;
            std::vector<eshkol_ast_t> input_asts;
            for (size_t i = 0; i < num_asts; i++) {
                input_asts.push_back(asts[i]);
            }
            std::vector<eshkol_ast_t> expanded_asts = macro_expander.expandAll(input_asts);

            // SEQUENCE_OP flattening at top level. Some parser expansions —
            // most notably `(define-record-type ...)` — emit a single
            // SEQUENCE_OP node wrapping the sub-defines (constructor,
            // predicate, accessors, mutators). The rest of codegen has
            // several passes that walk only the top-level list looking for
            // DEFINE_OP nodes (pre-declare globals at ~line 1694, declare
            // top-level lambdas at preGenerateTopLevelLambdas, emit
            // function bodies at Step 2 ~line 1768). If those sub-defines
            // sit under a SEQUENCE_OP, the passes miss them and any
            // user function that later references the record-type
            // constructor / accessor fails with "Unknown function: make-X"
            // — even though the record-type machinery runs fine at
            // top-level statement order. Flatten once, right after macro
            // expansion, so every downstream pass sees a clean flat list.
            eshkol::splice_toplevel_forms(expanded_asts);   // R7RS 5.1: recursive

            if (!eshkol_config_get()->unsafe_mode && !eshkol::strictVerdictApplied()) {
                const auto errors = eshkol::checkOwnership(expanded_asts, nullptr,
                    eshkol::OwnershipTransaction::current());
                if (!errors.empty()) {
                    eshkol_error("Ownership analysis failed:");
                    for (const auto& error : errors) eshkol_error("%s", error.c_str());
                    return std::make_pair(nullptr, nullptr);
                }
            }

            // Resolve the expanded unit against the shared NodeId-keyed
            // semantic substrate before backend-specific lowering. The result
            // is intentionally metadata-only in this stage: existing codegen
            // remains spelling-compatible while compiler, tooling, and future
            // VM consumers begin reading one binding/type identity table.
            eshkol::frontend::BindingResolver semantic_resolver;
            const auto semantic_result = semantic_resolver.resolve(expanded_asts);
            if (!semantic_result.ok()) {
                for (const auto& diagnostic : semantic_result.diagnostics) {
                    eshkol_diagnostic_emit_v1(ESHKOL_DIAGNOSTIC_ERROR,
                                              diagnostic.node_id, "E-BIND",
                                              diagnostic.message.c_str());
                }
            }

            // Use expanded ASTs for the rest of code generation
            const eshkol_ast_t* asts_to_use = expanded_asts.data();
            size_t num_asts_to_use = expanded_asts.size();

            // Compute binding/reassignment facts against the fully expanded,
            // flattened source tree before the type checker annotates it or
            // codegen starts rewriting nodes. Every later fast path reads the
            // cached facts rather than traversing ASTs whose union payloads
            // may already have changed.
            collectRedefinedTopLevelNames(asts_to_use, num_asts_to_use);

            // ESH-0214c: whole-program pre-pass, before any function body is
            // codegen'd, so codegenNamedLet's automatic per-iteration arena
            // scope reclamation (ESH-0214b) can see whether a loop's
            // enclosing function is reachable from a parallel-map/-fold/
            // -filter/-for-each/-execute or future callback -- see the
            // docblock above computeParallelWorkerReachability().
            computeParallelWorkerReachability(asts_to_use, num_asts_to_use);

            if (macro_expander.macroCount() > 0) {
                eshkol_debug("Macro expansion complete: %zu macros defined, %zu ASTs after expansion",
                            macro_expander.macroCount(), num_asts_to_use);
            }

            // ===== DWARF DEBUG INFO INITIALIZATION =====
            // If -g flag was passed, set up DIBuilder for source-level debugging
            emit_debug_info_ = g_emit_debug_info;
            if (emit_debug_info_) {
                source_filename_ = g_debug_source_filename;
                std::string directory = g_debug_source_directory;
                if (directory.empty()) directory = ".";
                if (source_filename_.empty()) source_filename_ = module->getName().str() + ".esk";

                di_builder_ = std::make_unique<DIBuilder>(*module);
                di_file_ = di_builder_->createFile(source_filename_, directory);
                di_cu_ = di_builder_->createCompileUnit(
                    dwarf::DW_LANG_C99,  // Closest standard language tag
                    di_file_,
                    "eshkol",            // Producer
                    false,               // isOptimized
                    "",                  // Flags
                    0                    // Runtime version
                );

                // Set module flags required for DWARF debug info
                module->addModuleFlag(Module::Warning, "Debug Info Version",
                                      DEBUG_METADATA_VERSION);
                // On macOS, set Dwarf version to 4 for lldb compatibility
                module->addModuleFlag(Module::Warning, "Dwarf Version", 4);

                di_scope_stack_.push_back(di_cu_);
                eshkol_debug("DWARF debug info enabled for %s/%s",
                            directory.c_str(), source_filename_.c_str());
            }

            // Create global arena variable (shared across all functions and scopes)
            // Use ExternalLinkage so the arena can be shared between main program and linked libraries
            // In REPL mode: external declaration (no initializer) - shared via JIT
            // In library mode: external declaration (no initializer) - provided by main
            // In normal mode: external definition (with initializer) - defines the symbol
            bool arena_use_external_only = library_mode || g_repl_mode_enabled;
#ifdef _WIN32
            // Windows binaries get the runtime-owned COFF definitions from
            // libeshkol-static; defining these data symbols in generated
            // objects conflicts with GNU/COFF linkers.
            arena_use_external_only = true;
#endif
            global_arena = new GlobalVariable(
                *module,
                PointerType::getUnqual(*context),
                false, // not constant
                GlobalValue::ExternalLinkage, // Always external for cross-module visibility
                arena_use_external_only ? nullptr : ConstantPointerNull::get(PointerType::getUnqual(*context)),
                "__global_arena"
            );
            eshkol_debug("Created global arena variable: __global_arena (mode=%s)",
                        arena_use_external_only ? "external-declaration" : "external-definition");

            // Create global variables for command-line arguments
            // These are set by main() and read by (command-line)
            // In REPL mode, use external linkage without initializers to share across JIT modules
            // In library mode, use external linkage without initializers (defined elsewhere)
            // In standalone mode, define with initializers
            bool use_external_only = library_mode || g_repl_mode_enabled;
#ifdef _WIN32
            use_external_only = true;
#endif
            new GlobalVariable(
                *module,
                int32_type,
                false, // not constant
                GlobalValue::ExternalLinkage,
                use_external_only ? nullptr : ConstantInt::get(int32_type, 0),
                "__eshkol_argc"
            );
            new GlobalVariable(
                *module,
                PointerType::getUnqual(*context),
                false, // not constant
                GlobalValue::ExternalLinkage,
                use_external_only ? nullptr : ConstantPointerNull::get(PointerType::getUnqual(*context)),
                "__eshkol_argv"
            );
            eshkol_debug("Created global command-line argument variables");
            
            // PHASE 1 AUTODIFF FIX: Create global AD mode flag
            // CRITICAL BUG FIX: In REPL mode, use ExternalLinkage to share flag across JIT modules
            // This allows lambdas compiled in one module to see AD mode set by another module
            // Without this fix, gradient calls on the same function with different vectors crash
            // AD mode flag — thread_local in C runtime.
            // The IR declares these without TLS model on all platforms. The C runtime
            // handles thread-locality via the platform's native thread_local support.
            // In REPL mode, the JIT resolves via ADD_TLS_SYMBOL. In AOT mode, the
            // linker resolves the extern symbol to the thread_local variable directly.
            // NOTE: On macOS/Linux, C thread_local generates __tls_get_addr calls;
            // LLVM extern globals without TLS model bind to the main-thread instance,
            // which is correct for single-threaded compiled programs. For parallel-map,
            // each worker thread inherits the main thread's value via fork semantics.
            ad_mode_active = new GlobalVariable(
                *module,
                int1_type,
                false,
                GlobalValue::ExternalLinkage,
                nullptr,
                "__ad_mode_active"
            );

            // AD tape pointer — same pattern as ad_mode_active.
            current_ad_tape = new GlobalVariable(
                *module,
                PointerType::getUnqual(*context),
                false,
                GlobalValue::ExternalLinkage,
                nullptr,
                "__current_ad_tape"
            );

            // NESTED GRADIENT FIX: Create tape stack and depth counter
            // These enable arbitrary-depth nested gradient operations
            ArrayType* tape_stack_type = ArrayType::get(PointerType::getUnqual(*context), MAX_TAPE_DEPTH);

            if (g_repl_mode_enabled) {
                // REPL mode: external linkage for cross-module sharing
                ad_tape_stack = new GlobalVariable(
                    *module,
                    tape_stack_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr, // External - defined in arena_memory.cpp
                    "__ad_tape_stack"
                );
                ad_tape_depth = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr, // External - defined in arena_memory.cpp
                    "__ad_tape_depth"
                );
                // ESH-0070: forward-mode perturbation level (external for REPL)
                ad_pert_level = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr, // External - defined in runtime_autodiff.cpp
                    "__ad_pert_level"
                );
                // ESH-0190 P5: Taylor-tower differentiation context (external for REPL)
                ad_tower_active = new GlobalVariable(
                    *module, int64_type, false, GlobalValue::ExternalLinkage,
                    nullptr, "__ad_tower_active");
                ad_tower_order = new GlobalVariable(
                    *module, int64_type, false, GlobalValue::ExternalLinkage,
                    nullptr, "__ad_tower_order");

                // DOUBLE BACKWARD: Create outer AD node storage globals (external for REPL)
                outer_ad_node_storage = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr, // External - defined in arena_memory.cpp
                    "__outer_ad_node_storage"
                );
                outer_ad_node_to_inner = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr, // External - defined in arena_memory.cpp
                    "__outer_ad_node_to_inner"
                );
                outer_grad_accumulator = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__outer_grad_accumulator"
                );
                inner_var_node_ptr = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__inner_var_node_ptr"
                );
                gradient_x_degree = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__gradient_x_degree"
                );

                // N-DIMENSIONAL DERIVATIVES: Stack of outer AD nodes
                outer_ad_node_stack = new GlobalVariable(
                    *module,
                    tape_stack_type,  // Same type as tape stack (array of pointers)
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__outer_ad_node_stack"
                );
                outer_ad_node_depth = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__outer_ad_node_depth"
                );
                eshkol_debug("Created tape stack globals (external for REPL)");
            } else {
                // Compiler mode: internal linkage with zero initializers
                std::vector<Constant*> null_tapes(MAX_TAPE_DEPTH,
                    ConstantPointerNull::get(PointerType::getUnqual(*context)));
                ad_tape_stack = new GlobalVariable(
                    *module,
                    tape_stack_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantArray::get(tape_stack_type, null_tapes),
                    "__ad_tape_stack"
                );
                ad_tape_depth = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantInt::get(int64_type, 0),
                    "__ad_tape_depth"
                );
                // ESH-0070: forward-mode perturbation level (internal with zero init)
                ad_pert_level = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantInt::get(int64_type, 0),
                    "__ad_pert_level"
                );
                // Taylor-tower/level nesting depth: one process-wide counter,
                // defined in runtime_autodiff.cpp, in every compilation mode. A
                // pass opened in one module (the precompiled stdlib) and a pass
                // opened in another (the user program) are levels of the same
                // nest, so both must read and write the same depth.
                ad_tower_active = new GlobalVariable(
                    *module, int64_type, false, GlobalValue::ExternalLinkage,
                    nullptr, "__ad_tower_active");
                ad_tower_order = new GlobalVariable(
                    *module, int64_type, false, GlobalValue::ExternalLinkage,
                    nullptr, "__ad_tower_order");

                // DOUBLE BACKWARD: Create outer AD node storage globals (internal with null init)
                outer_ad_node_storage = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantPointerNull::get(PointerType::getUnqual(*context)),
                    "__outer_ad_node_storage"
                );
                outer_ad_node_to_inner = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantPointerNull::get(PointerType::getUnqual(*context)),
                    "__outer_ad_node_to_inner"
                );
                outer_grad_accumulator = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantPointerNull::get(PointerType::getUnqual(*context)),
                    "__outer_grad_accumulator"
                );
                inner_var_node_ptr = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantPointerNull::get(PointerType::getUnqual(*context)),
                    "__inner_var_node_ptr"
                );
                gradient_x_degree = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantInt::get(int64_type, 0),
                    "__gradient_x_degree"
                );
                // N-DIMENSIONAL DERIVATIVES: Stack of outer AD nodes
                outer_ad_node_stack = new GlobalVariable(
                    *module,
                    tape_stack_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantArray::get(tape_stack_type, null_tapes),
                    "__outer_ad_node_stack"
                );
                outer_ad_node_depth = new GlobalVariable(
                    *module,
                    int64_type,
                    false,
                    GlobalValue::InternalLinkage,
                    ConstantInt::get(int64_type, 0),
                    "__outer_ad_node_depth"
                );
                eshkol_debug("Created tape stack globals (internal with zero init)");
            }

            // Create built-in function declarations
            createBuiltinFunctions();
            // SW-211: complex `expt` on carriers needs the value-level math
            // functions, which live here; ArithmeticCodegen::pow reaches the
            // formula through this hook.
            arith_->setComplexCarrierPow([this](Value* base, Value* expo) {
                return complexCarrierPow(base, expo);
            });

            // ========== HoTT TYPE CHECKING PHASE ==========
            const auto type_start = eshkol::timing::Clock::now();
            // Run type checker before code generation for gradual typing support
            // This populates type information that will be used during codegen
            {
                eshkol::hott::TypeEnvironment& type_env = ctx_->hottTypes();
                const eshkol_config_t* cfg = eshkol_config_get();
                eshkol::hott::TypeChecker type_checker(type_env,
                    cfg->strict_types, cfg->unsafe_mode);
                seedTypeCheckerWithReplFunctions(type_checker, type_env);
                type_checker.beginProgram(asts_to_use, num_asts_to_use);

                // `??` synthesis holes (ADR-0052): the checker reports each
                // hole with its expected type while its scope is live; after a
                // top-level form is checked, its holes are replaced by their
                // best well-typed completions and the form is checked again,
                // so code generation only ever sees the completed program.
                eshkol::hott::HoleSynthesizer::Options hole_opts;
                hole_opts.fail_on_ambiguous = cfg->strict_types;
                eshkol::hott::HoleSynthesizer hole_synthesizer(hole_opts);
                type_checker.setHoleObserver(&hole_synthesizer);
                size_t unfilled_holes = 0;
                auto check_with_holes = [&](eshkol_ast_t* form) {
                    auto result = type_checker.synthesize(form);
                    if (!hole_synthesizer.pending()) return result;
                    unfilled_holes += hole_synthesizer.fill(
                        g_source_filepath.empty() ? nullptr : g_source_filepath.c_str(),
                        g_source_text.empty() ? nullptr : g_source_text.c_str());
                    type_checker.setHoleObserver(nullptr);
                    result = type_checker.synthesize(form);
                    type_checker.setHoleObserver(&hole_synthesizer);
                    return result;
                };

                // Type check all top-level forms (definitions AND expressions)
                // Note: const_cast is safe here because we're intentionally annotating
                // the AST with inferred types during type checking phase
                for (size_t i = 0; i < num_asts_to_use; i++) {
                    if (asts_to_use[i].type == ESHKOL_OP) {
                        // Process type definitions first to register type aliases
                        if (asts_to_use[i].operation.op == ESHKOL_DEFINE_TYPE_OP) {
                            type_checker.synthesize(const_cast<eshkol_ast_t*>(&asts_to_use[i]));
                        }
                        // Then process regular definitions
                        else if (asts_to_use[i].operation.op == ESHKOL_DEFINE_OP) {
                            hole_synthesizer.beginDefinition(asts_to_use[i].operation.define_op.name
                                ? asts_to_use[i].operation.define_op.name : "");
                            auto result = check_with_holes(const_cast<eshkol_ast_t*>(&asts_to_use[i]));
                            if (!result.success) {
                                // Type error - report via unified enforcement point
                                std::string msg = std::string("in '") +
                                    asts_to_use[i].operation.define_op.name + "': " +
                                    result.error_message;
                                type_checker.reportTypeIssue(msg, &asts_to_use[i]);
                            } else {
                                eshkol_debug("HoTT: type checked '%s' successfully",
                                            asts_to_use[i].operation.define_op.name);
                            }
                        }
                        // Type check all other top-level expressions (function calls, etc.)
                        // This catches type mismatches at call sites, dimension errors, etc.
                        else {
                            hole_synthesizer.beginDefinition("");
                            check_with_holes(const_cast<eshkol_ast_t*>(&asts_to_use[i]));
                        }
                    } else {
                        // Non-op top-level forms (literals, variables, etc.)
                        hole_synthesizer.beginDefinition("");
                        check_with_holes(const_cast<eshkol_ast_t*>(&asts_to_use[i]));
                    }
                }
                type_checker.setHoleObserver(nullptr);
                if (unfilled_holes > 0) {
                    eshkol_error("Refusing to generate code: %zu synthesis hole(s) have no "
                                 "well-typed completion", unfilled_holes);
                    return std::make_pair(nullptr, nullptr);
                }

                // Refinement types (ADR-0044): discharge every obligation the
                // program's (Refine T phi) annotations create. A refinement that
                // is violated, or not proved inside an annotated function, is
                // fatal in every mode but --unsafe, like a linearity violation;
                // gradual-boundary and undecided findings went through
                // reportTypeIssue and are governed by --strict-types below.
                // Programs without refinement types are not walked.
                {
                    const auto refinement_options =
                        eshkol::hott::RefinementOptions::fromEnvironment(cfg->strict_types,
                                                                        cfg->unsafe_mode);
                    const auto refinements = eshkol::hott::checkProgramRefinements(
                        type_checker, asts_to_use, num_asts_to_use, refinement_options);
                    if (refinements.errors > 0 && !cfg->unsafe_mode) {
                        eshkol_error("HoTT: %zu refinement error(s) detected",
                                     refinements.errors);
                        eshkol_error("Refusing to generate code for a program whose "
                                     "refinement types do not hold");
                        return std::make_pair(nullptr, nullptr);
                    }
                }

                // Effect rows (ADR-0045): infer every procedure's latent
                // effects and check them against `declare-effects`. Findings
                // go through the same enforcement point as type errors.
                const size_t effect_violations =
                    eshkol::effects::checkProgram(asts_to_use, num_asts_to_use, type_checker);
                if (effect_violations > 0 && cfg->strict_types && !cfg->unsafe_mode) {
                    eshkol_error("HoTT: %zu effect violation(s) detected against declare-effects",
                                 effect_violations);
                    eshkol_error("Refusing to generate code for a program that "
                                 "violates declared effect rows");
                    return std::make_pair(nullptr, nullptr);
                }

                // A linearity violation is fatal in EVERY mode but --unsafe.
                // Checked before the --strict-types branch below because it is
                // a different kind of finding: not "the checker could not
                // convince itself this is well-typed" (which gradual typing
                // downgrades to a warning by design) but "the checker proved
                // this program violates a guarantee the type advertises". The
                // language guide, the specification, RELEASE_NOTES and the
                // public announcement all state that a linear `Qubit` makes
                // no-cloning a compile-time TYPE ERROR; that is only true if
                // the compile stops and no artifact is written. Same discipline
                // v1.3.4 established for --strict-types just below: refuse
                // codegen outright rather than emit a binary for a program
                // already rejected, so nothing downstream can trust $? or the
                // existence of the output and certify a clone.
                // A HoTT kernel rejection is fatal in every mode (ADR-0043): a
                // proof the kernel does not accept is not a proof, and an
                // unevaluated hott-eval has no value to compile.
                if (type_checker.hasHottRejections()) {
                    eshkol_error("HoTT: %zu form(s) rejected by the cubical kernel",
                                 type_checker.hottRejections());
                    eshkol_error("Refusing to generate code for a program whose HoTT forms do not check");
                    return std::make_pair(nullptr, nullptr);
                }
                if (type_checker.hasLinearityViolations() && !cfg->unsafe_mode) {
                    eshkol_error("HoTT: %zu linearity violation(s) detected "
                                 "(linear types are use-exactly-once)",
                                 type_checker.linearityViolations());
                    eshkol_error("Refusing to generate code for a program that "
                                 "violates linear (no-cloning) typing");
                    return std::make_pair(nullptr, nullptr);
                }

                // Row, rank and protocol violations (ADR-0046) are proofs of
                // ill-typing in the same sense, and refuse codegen the same way.
                if (type_checker.hasStructuralViolations() && !cfg->unsafe_mode) {
                    eshkol_error("HoTT: %zu structural type violation(s) detected "
                                 "(records, higher-rank types, session protocols)",
                                 type_checker.structuralViolations());
                    eshkol_error("Refusing to generate code for a program that "
                                 "violates its structural types");
                    return std::make_pair(nullptr, nullptr);
                }

                // A failed obligation of the dependent fragment (ADR-0042) is
                // fatal in every mode but --unsafe, for the same reason as a
                // linearity violation: the program states a dependent type
                // (an index, a universe, a Pi or Sigma) and the checker has
                // proved it does not hold. Only programs that write
                // dependent types can incur one, so gradual programs are
                // unaffected.
                if (type_checker.hasObligationViolations() && !cfg->unsafe_mode) {
                    eshkol_error("HoTT: %zu dependent type obligation(s) not met",
                                 type_checker.obligationViolations());
                    eshkol_error("Refusing to generate code for a program whose dependent "
                                 "types do not hold");
                    return std::make_pair(nullptr, nullptr);
                }

                // Report accumulated type error summary
                if (type_checker.hasErrors()) {
                    if (cfg->strict_types) {
                        eshkol_error("HoTT: %zu type errors detected (strict mode)",
                                    type_checker.errors().size());
                        // `--strict-types` means what --help and
                        // docs/reference/runtime/eshkol-run.md say it means:
                        // "Type errors are fatal". It used to only change the
                        // WORDING of the diagnostic — codegen ran to completion,
                        // the compile exited 0, and AOT wrote a finished binary
                        // for a program the type checker had just rejected. Any
                        // build step trusting $? (or the mere existence of the
                        // output) therefore certified ill-typed code.
                        //
                        // Abort here rather than at the fatal_codegen_error_
                        // check further down: the program is already rejected,
                        // so generating code for it can only add noise (or fault
                        // on the very inconsistency that was reported).
                        //
                        // Gradual mode (the default) is untouched: it warns and
                        // continues, exactly as before. `--unsafe` reports
                        // nothing and is likewise unaffected.
                        eshkol_error("Refusing to generate code for a program with "
                                     "type errors (--strict-types)");
                        return std::make_pair(nullptr, nullptr);
                    } else if (!cfg->unsafe_mode) {
                        eshkol_warn("HoTT: %zu type warnings detected (gradual typing continues)",
                                   type_checker.errors().size());
                    }
                }
            }
            eshkol::timing::report("type-check", type_start);
            eshkol_debug("HoTT type checking phase complete");

            // SAFE ORDER: Function declarations → Function bodies → Global variables in main()
            // Global variables (including lambdas) are processed ONLY in main function context
            // This avoids issues with processing lambdas without a function context

            // Step 1: Create function declarations FIRST (including nested functions)
            for (size_t i = 0; i < num_asts_to_use; i++) {
                bool is_external_define =
                    asts_to_use[i].type == ESHKOL_OP &&
                    asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                    asts_to_use[i].operation.define_op.is_external;
                if (asts_to_use[i].type == ESHKOL_OP && asts_to_use[i].operation.op == ESHKOL_DEFINE_OP) {
                    if (asts_to_use[i].operation.define_op.is_function) {
                        // Create function declaration for top-level function
                        createFunctionDeclaration(&asts_to_use[i]);
                        // Also recursively declare any nested functions inside this function
                        if (!is_external_define && asts_to_use[i].operation.define_op.value) {
                            declareNestedFunctions(asts_to_use[i].operation.define_op.value);
                        }
                    }
                }
                // Also check for nested functions in non-function top-level expressions
                if (!is_external_define) {
                    declareNestedFunctions(&asts_to_use[i]);
                }
            }
            eshkol_debug("Created all function declarations (including nested)");

            // Step 1.25: Register external function declarations from library imports
            // These are functions registered via eshkol_register_external_functions()
            // before IR generation. Create external declarations so codegen can call them.
            {
                std::lock_guard<std::mutex> lock(g_external_mutex);
                for (const auto& [func_name, info] : g_external_functions) {
                    const std::string llvm_ext_name = mangleSchemeFunctionLinkerName(func_name);
                    // Skip if already declared (local definition takes precedence)
                    if (module->getFunction(llvm_ext_name) || function_table.count(func_name)) {
                        continue;
                    }

                    // Create function type: all params are tagged_value, returns tagged_value
                    std::vector<Type*> param_types(info.num_params, tagged_value_type);
                    FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, info.is_variadic);
                    Function* ext_func = Function::Create(
                        func_type,
                        GlobalValue::ExternalLinkage,
                        llvm_ext_name,
                        module.get()
                    );

                    // Register in function table and symbol table
                    function_table[func_name] = ext_func;
                    symbol_table[func_name] = ext_func;
                    global_symbol_table[func_name] = ext_func;
                    symbol_table[func_name + "_func"] = ext_func;
                    global_symbol_table[func_name + "_func"] = ext_func;

                    eshkol_debug("Injected external function declaration: %s (params=%zu, variadic=%s)",
                               func_name.c_str(), info.num_params, info.is_variadic ? "yes" : "no");
                }
            }

            // Step 1.5: Pre-declare global variables so functions can reference them
            // This creates GlobalVariables for non-function top-level defines.
            //
            // REPL HOT RELOAD: in REPL mode the variable storage is owned by
            // the REPL host as a heap-allocated absolute symbol — see the
            // hot-reload comment block near g_repl_user_variable_names. Each
            // module emits @<name> as a pure external declaration plus a
            // __repl_var_<name> marker that addModule consumes to allocate
            // the shared 16-byte tagged_value slot on first definition.
            // A top-level procedure whose binding is redefined or assigned
            // with set! uses one location for reads and calls. Pre-declare
            // that location here, while leaving immutable procedures on the
            // direct-call fast path.
            //
            // Library mode is excluded: it has no `main`, so the definition
            // stores that make a location authoritative are emitted by the
            // chunked __eshkol_lib_init* sequence rather than the top-level
            // order, and creating a location no definition writes to would be
            // strictly worse than the direct call. No stdlib module defines a
            // name twice, so this exclusion is currently unreachable in
            // practice; if one ever did, it keeps the pre-existing behaviour
            // instead of a location that reads as zero.
            for (size_t i = 0; i < num_asts_to_use; i++) {
                if (asts_to_use[i].type == ESHKOL_OP && asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                    (!asts_to_use[i].operation.define_op.is_function ||
                     (!library_mode &&
                      isReassignedTopLevelName(asts_to_use[i].operation.define_op.name)))) {
                    const char* var_name = asts_to_use[i].operation.define_op.name;
                    // `:external` references and library `provide` bindings keep
                    // their raw public name so they bind cross-object to
                    // stdlib.o; genuine user globals are mangled (ESH-0092/0103).
                    bool is_public_pre =
                        asts_to_use[i].operation.define_op.is_external || library_mode;
                    std::string storage_name = var_name
                        ? userGlobalStorageName(var_name, g_repl_mode_enabled, is_public_pre)
                        : std::string();
                    if (var_name && !module->getNamedGlobal(storage_name)) {
                        GlobalVariable* global_var = nullptr;
                        if (g_repl_mode_enabled) {
                            global_var = new GlobalVariable(
                                *module,
                                tagged_value_type,
                                false,                          // not constant
                                GlobalValue::ExternalLinkage,
                                nullptr,                        // no initializer = external decl
                                storage_name
                            );
                            global_var->setAlignment(Align(16));
                            {
                                // Mutually-exclusive with the function namespace —
                                // see createFunctionDeclaration for the inverse.
                                std::lock_guard<std::mutex> lock(g_repl_mutex);
                                g_repl_user_variable_names.insert(var_name);
                                g_repl_user_function_names.erase(var_name);
                                g_repl_function_addresses.erase(var_name);
                                g_repl_function_arities.erase(var_name);
                                g_repl_lambda_names.erase(var_name);
                            }
                            // Marker so addModule knows to back this external
                            // declaration with a heap-allocated absolute symbol.
                            std::string marker_name = std::string("__repl_var_") + var_name;
                            if (!module->getNamedGlobal(marker_name)) {
                                new GlobalVariable(
                                    *module,
                                    int8_type,
                                    true,                                 // constant
                                    GlobalValue::WeakODRLinkage,
                                    ConstantInt::get(int8_type, 1),
                                    marker_name
                                );
                            }
                        } else if (asts_to_use[i].operation.define_op.is_external) {
                            // External define from a precompiled module (process_requires
                            // marks defines reached via `(require <stdlib-module>)` as
                            // external — body lives in the linked .o file). Emit a pure
                            // external declaration with NO initializer, so this object's
                            // copy is undefined and the linker resolves it to stdlib.o.
                            //
                            // Without this branch the pre-declaration emitted a STRONG
                            // global with `undef` initializer, which the later define-form
                            // codegen at ~line 8051 re-used (getNamedGlobal returns the
                            // already-strong one), producing a duplicate-symbol link
                            // failure for any non-function stdlib top-level binding.
                            // Visible after adding `stream-null` (the only such binding
                            // in the precompiled stdlib at the time SRFI 41 landed).
                            global_var = new GlobalVariable(
                                *module,
                                tagged_value_type,
                                false, // not constant
                                GlobalValue::ExternalLinkage,
                                nullptr, // no initializer = external declaration
                                storage_name
                            );
                            global_var->setAlignment(Align(16));
                        } else {
                            global_var = new GlobalVariable(
                                *module,
                                tagged_value_type,
                                false, // not constant
                                GlobalValue::ExternalLinkage,
                                UndefValue::get(tagged_value_type),
                                storage_name
                            );
                            global_var->setAlignment(Align(16));
                        }
                        symbol_table[var_name] = global_var;
                        global_symbol_table[var_name] = global_var;
                        eshkol_debug("Pre-declared global variable: %s", var_name);
                    }
                }
            }
            eshkol_debug("Pre-declared all global variables");

            // Step 1.75: Pre-generate lambda functions for top-level (define var (lambda ...)) patterns
            // This is CRITICAL: user's main may reference these lambdas in gradient/derivative calls,
            // and those need to resolve the lambda function at compile time (Step 2)
            preGenerateTopLevelLambdas(asts_to_use, num_asts_to_use);
            eshkol_debug("Pre-generated all top-level lambdas");

            // Step 1.85: Register declarative hardware layouts (`define-layout`)
            // and evaluate top-level `static-assert` directives BEFORE external
            // declarations and function bodies so `sizeof`/`alignof`/`offsetof`/
            // `bit-offset`/`volatile-field-*` resolve across the whole module.
            registerHardwareLayoutsAndStaticAsserts(asts_to_use, num_asts_to_use);
            if (fatal_codegen_error_ || (ctx_ && ctx_->hasFatalCodegenError())) {
                eshkol_error("Failed hardware layout registration or static-assert verification");
                return std::make_pair(nullptr, nullptr);
            }

            // Step 1.9: Process external declarations BEFORE function bodies.
            // This ensures extern functions and variables are registered before
            // user functions reference them.
            for (size_t i = 0; i < num_asts_to_use; i++) {
                if (asts_to_use[i].type == ESHKOL_OP &&
                    (asts_to_use[i].operation.op == ESHKOL_EXTERN_OP ||
                     asts_to_use[i].operation.op == ESHKOL_EXTERN_VAR_OP)) {
                    codegenAST(&asts_to_use[i]);
                }
            }
            eshkol_debug("Processed all external declarations");

            // Step 2: Generate function definitions
            for (size_t i = 0; i < num_asts_to_use; i++) {
                if (asts_to_use[i].type == ESHKOL_OP && asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                    asts_to_use[i].operation.define_op.is_function) {
                    codegenAST(&asts_to_use[i]);
                }
            }

            // Global variable definitions are now handled in the main function context
            // to avoid issues with parentless instructions

            // LIBRARY MODE: Skip main creation, create init function instead
            if (library_mode) {
                eshkol_info("Compiling in library mode - no main function will be created");
                createLibraryInitFunction(asts_to_use, num_asts_to_use);
                // In library mode, we're done after creating the init function
                // All function definitions are already compiled above
            } else {
                // Check if there's a user-defined main function
                bool has_user_main = function_table.find("main") != function_table.end();

                // All LLVM executable paths call the explicit entry with no
                // arguments. Refuse an unsupported signature before creating
                // that call, rather than exposing an internal verifier error.
                // Library mode above does not select or invoke an entry point.
                if (has_user_main) {
                    Function* entry = function_table.at("main");
                    if (entry->arg_size() != 0 || entry->isVarArg()) {
                        eshkol_error("Invalid entry point 'main': main must be defined with zero parameters for executable compilation");
                        return std::make_pair(nullptr, nullptr);
                    }
                }

                if (!has_user_main) {
                    // No user main - create main function wrapper for top-level expressions
                    createMainWrapper();

                // Then generate code for top-level expressions in main
                if (main_entry) {
                    builder->SetInsertPoint(main_entry);
                    current_function = function_table["main"];

                    // SEQUENTIAL PROCESSING FIX: Process all top-level expressions in order
                    // This fixes the issue where defines were hoisted before other expressions,
                    // breaking sequential semantics for file I/O and other side-effecting operations.
                    //
                    // Lambda captures are handled by calling __lambda_init__ after each lambda define,
                    // rather than hoisting all defines first.

                    /* REPL LAST-VALUE CAPTURE (2026-05-08, qLLM bridge fix):
                     * Track the LLVM Value* produced by the last non-define
                     * top-level expression. After all expressions have been
                     * codegenned we emit a call to
                     * eshkol_repl_capture_last_value(&tagged) so the host
                     * (ReplJITContext::executeTagged) can recover the typed
                     * result. Previously the result Value was discarded and
                     * `main` always returned `ret i32 0`, which manifested as
                     * eshkol_eval_string("42") -> {type=INT64, int_val=0}. */
                    Value* last_top_level_value = nullptr;
                    bool last_was_value_expr = false;

                    for (size_t i = 0; i < num_asts_to_use; i++) {
                        bool is_function_def = (asts_to_use[i].type == ESHKOL_OP &&
                                               asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                                               asts_to_use[i].operation.define_op.is_function);

                        // Skip function definitions - they were already compiled in earlier pass.
                        // R7RS §5.3.1: a *redefined* name is bound through a
                        // location, so its procedure definitions still have to
                        // assign to that location here, at their own position in
                        // the top-level order — that is what makes the later
                        // define win and the earlier one win before it.
                        if (is_function_def) {
                            emitMutableProcedureStoreForFunctionDefine(&asts_to_use[i]);
                            continue;
                        }

                        // Process all other expressions (defines AND non-defines) sequentially
                        Value* expr_val = codegenAST(&asts_to_use[i]);

                        /* Track the last value-producing top-level expression
                         * for capture. Skip DEFINE forms (they bind, but their
                         * "result" is not a useful eval value); track every
                         * other expression including calls and literals. */
                        bool is_define = (asts_to_use[i].type == ESHKOL_OP &&
                                          asts_to_use[i].operation.op == ESHKOL_DEFINE_OP);
                        if (!is_define) {
                            last_top_level_value = expr_val;
                            last_was_value_expr = true;
                        }

                        // NORETURN SAFETY (#244): a top-level expression may
                        // be a no-return form (`(raise ...)`, top-level call/cc
                        // longjmp, etc.) that emits an `unreachable` terminator
                        // in the current block. Subsequent top-level expressions
                        // would then emit instructions after the terminator and
                        // trip "Terminator found in the middle of a basic block!"
                        // verifier failure. Move into a fresh "after_noreturn"
                        // block so subsequent code is well-formed (and LLVM DCE
                        // will drop it as unreachable-from-entry).
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            BasicBlock* after = BasicBlock::Create(
                                *context, "after_noreturn",
                                builder->GetInsertBlock()->getParent());
                            builder->SetInsertPoint(after);
                        }

                        // After each expression that might define a lambda, generate its S-expression
                        // and call __lambda_init__ to initialize captures immediately
                        if (!pending_lambda_sexprs.empty()) {
                            for (size_t j = 0; j < pending_lambda_sexprs.size(); j++) {
                                const auto& meta = pending_lambda_sexprs[j];

                                Value* sexpr_ptr = codegenLambdaToSExpr(meta.lambda_ast);

                                // Create or get global variable for this lambda's S-expression
                                std::string sexpr_key = meta.lambda_name + "_sexpr";
                                GlobalVariable* sexpr_global = module->getNamedGlobal(sexpr_key);
                                if (!sexpr_global) {
                                    sexpr_global = new GlobalVariable(
                                        *module, int64_type, false,
                                        sexprGlobalLinkage(library_mode),
                                        ConstantInt::get(int64_type, 0),
                                        sexpr_key
                                    );
                                }

                                builder->CreateStore(sexpr_ptr, sexpr_global);

                                // Add to global symbol table for display lookup
                                global_symbol_table[sexpr_key] = sexpr_global;
                                eshkol_debug("Generated S-expression for lambda %s", meta.lambda_name.c_str());

                                // Register this lambda in the registry for homoiconic display
                                Function* reg_lambda_func = resolveFunctionByLogicalName(meta.lambda_name);
                                if (reg_lambda_func) {
                                    Value* reg_func_ptr_int = builder->CreatePtrToInt(reg_lambda_func, intptr_type);
                                    Value* reg_name_str = builder->CreateGlobalString(meta.lambda_name);
                                    builder->CreateCall(eshkol_lambda_registry_add_func,
                                        {reg_func_ptr_int, toIntPtr(sexpr_ptr), reg_name_str});
                                    eshkol_debug("Registered lambda '%s' in homoiconic registry (user main case)", meta.lambda_name.c_str());
                                }

                                // Also create variable alias if this lambda was bound to a variable
                                // CRITICAL FIX: Search for which variable maps to this lambda function
                                // The variable is stored as "varname_func" -> Function*, where Function->getName() == meta.lambda_name
                                Function* lambda_func_ref = resolveFunctionByLogicalName(meta.lambda_name);
                                if (lambda_func_ref) {
                                    for (auto& entry : global_symbol_table) {
                                        // Look for keys ending in "_func"
                                        if (entry.first.length() > 5 &&
                                            entry.first.substr(entry.first.length() - 5) == "_func" &&
                                            entry.second == lambda_func_ref) {
                                            // Found the variable that maps to this lambda
                                            std::string var_name = entry.first.substr(0, entry.first.length() - 5);
                                            std::string var_sexpr_key = var_name + "_sexpr";
                                            GlobalVariable* var_sexpr_global = module->getNamedGlobal(var_sexpr_key);
                                            if (!var_sexpr_global) {
                                                var_sexpr_global = new GlobalVariable(
                                                    *module, int64_type, false,
                                                    sexprGlobalLinkage(library_mode),
                                                    ConstantInt::get(int64_type, 0),
                                                    var_sexpr_key
                                                );
                                            }
                                            Value* lambda_sexpr_val = builder->CreateLoad(int64_type, sexpr_global);
                                            builder->CreateStore(lambda_sexpr_val, var_sexpr_global);
                                            global_symbol_table[var_sexpr_key] = var_sexpr_global;
                                            eshkol_debug("Created variable alias: %s -> %s", var_sexpr_key.c_str(), sexpr_key.c_str());
                                            break;  // Found the mapping, exit loop
                                        }
                                    }
                                }
                            }

                            // Clear pending list after generation
                            pending_lambda_sexprs.clear();

                            // Call __lambda_init__ after each lambda define to initialize captures
                            Function* lambda_init_func = module->getFunction("__lambda_init__");
                            if (lambda_init_func) {
                                builder->CreateCall(lambda_init_func);
                                eshkol_debug("Called __lambda_init__ to initialize lambda captures");
                            }
                        }
                    }
                    
                    /* REPL LAST-VALUE CAPTURE (2026-05-08, qLLM bridge fix):
                     * If we ran in REPL mode and the last top-level expression
                     * produced a value, pack it as tagged_value and call
                     * eshkol_repl_capture_last_value(&tagged) so the host can
                     * recover the typed result. Without this, every
                     * eshkol_eval_string("42") returned {type=INT64,
                     * int_val=0} because main's `ret i32 0` discarded the
                     * actual value. */
                    if (g_repl_mode_enabled &&
                        last_was_value_expr && last_top_level_value &&
                        !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {

                        // Promote raw i64/double to a tagged_value struct.
                        Value* tagged_val = ensureTaggedValue(last_top_level_value);

                        // Spill into a stack slot so we can pass &tagged.
                        Value* tv_slot = builder->CreateAlloca(
                            tagged_value_type, nullptr,
                            "__repl_capture_tv_slot");
                        builder->CreateStore(tagged_val, tv_slot);

                        // Declare/lookup the runtime helper. Signature:
                        //   void eshkol_repl_capture_last_value(
                        //            const eshkol_tagged_value_t*)
                        FunctionType* capture_type = FunctionType::get(
                            void_type,
                            {PointerType::getUnqual(*context)},
                            false);
                        Function* capture_func = module->getFunction(
                            "eshkol_repl_capture_last_value");
                        if (!capture_func) {
                            capture_func = Function::Create(
                                capture_type,
                                Function::ExternalLinkage,
                                "eshkol_repl_capture_last_value",
                                module.get());
                        }
                        builder->CreateCall(capture_func, {tv_slot});
                        eshkol_debug("Emitted eshkol_repl_capture_last_value "
                                     "for top-level expression result");
                    }

                    // Add terminator to main function if it doesn't have one
                    if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        // The runtime owns the global arena returned by get_global_arena().
                        // Do not destroy it here: workers and runtime helpers may share it,
                        // and process/runtime teardown owns its lifetime.
                        if (!g_repl_mode_enabled) {
                            eshkol_debug("Skipped runtime-owned global arena cleanup before main return (top-level expressions)");
                        } else {
                            eshkol_debug("Skipped arena cleanup in REPL mode to preserve s-expressions (top-level)");
                        }

                        emitRuntimeShutdownBeforeMainReturn();

                        builder->CreateRet(ConstantInt::get(int32_type, 0));
                    }
                }
            } else {
                // User has defined main - need to initialize global variables before calling scheme_main
                // createMainWrapper creates the C main function that calls scheme_main
                // But we need to process global variable definitions first

                // Step 1: Create the main wrapper structure
                Function* user_main = function_table["main"];
                // Preserve source identity for REPL symbol registration after
                // renaming, including collisions with a user scheme_main.
                user_main->addFnAttr("eshkol.user-entry-main");
                user_main->setName("scheme_main");  // Rename user's main

                // DWARF DEBUG INFO: Update the user's main DISubprogram after rename
                // The user's main was attached a DISubprogram named "main" during
                // createFunctionDeclaration. Now that it's renamed to scheme_main,
                // we need to replace it with a correctly-named one so the C main
                // wrapper can have its own "main" DISubprogram without conflict.
                if (emit_debug_info_ && di_builder_ && di_file_ && user_main->getSubprogram()) {
                    DISubprogram* old_sp = user_main->getSubprogram();
                    DISubprogram* new_sp = di_builder_->createFunction(
                        di_file_, "scheme_main", "scheme_main", di_file_,
                        old_sp->getLine(),
                        old_sp->getType(),
                        old_sp->getScopeLine(),
                        old_sp->getFlags(),
                        old_sp->getSPFlags());
                    user_main->setSubprogram(new_sp);
                    // Update debug locations in the function body to use the new subprogram
                    for (auto& BB : *user_main) {
                        for (auto& I : BB) {
                            if (const auto& DL = I.getDebugLoc()) {
                                if (DL->getScope() == old_sp) {
                                    I.setDebugLoc(DILocation::get(
                                        *context, DL.getLine(), DL.getCol(), new_sp));
                                }
                            }
                        }
                    }
                }

                // Create C-style main function with argc, argv
                std::vector<Type*> main_args = {int32_type, PointerType::getUnqual(*context)};
                FunctionType* c_main_type = FunctionType::get(int32_type, main_args, false);
                Function* c_main = Function::Create(c_main_type, Function::ExternalLinkage, "main", module.get());

                // Name the arguments
                auto arg_it = c_main->arg_begin();
                Value* argc_val = arg_it++;
                argc_val->setName("argc");
                Value* argv_val = arg_it;
                argv_val->setName("argv");

                // DWARF DEBUG INFO: Attach DISubprogram to C main wrapper (user-main path)
                if (emit_debug_info_ && di_builder_ && di_file_) {
                    SmallVector<Metadata*, 4> main_di_params;
                    main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                    main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                    main_di_params.push_back(nullptr);
                    DISubroutineType* main_di_type = di_builder_->createSubroutineType(
                        di_builder_->getOrCreateTypeArray(main_di_params));
                    DISubprogram* main_sp = di_builder_->createFunction(
                        di_file_, "main", "main", di_file_,
                        1, main_di_type, 1,
                        DINode::FlagPrototyped,
                        DISubprogram::SPFlagDefinition);
                    c_main->setSubprogram(main_sp);
                }

                main_entry = BasicBlock::Create(*context, "entry", c_main);
                builder->SetInsertPoint(main_entry);

                // DWARF DEBUG INFO: Set default debug location for C main wrapper
                if (emit_debug_info_ && c_main->getSubprogram()) {
                    builder->SetCurrentDebugLocation(
                        DILocation::get(*context, 1, 0, c_main->getSubprogram()));
                }

                // Initialize stack size for deep recursion support
                {
                    FunctionType* init_stack_type = FunctionType::get(void_type, false);
                    Function* init_stack_func = module->getFunction("eshkol_init_stack_size");
                    if (!init_stack_func) {
                        init_stack_func = Function::Create(
                            init_stack_type, Function::ExternalLinkage,
                            "eshkol_init_stack_size", module.get());
                    }
                    builder->CreateCall(init_stack_func);
                }

                // eshkol_runtime_init() is the native-binary entry hook: it
                // installs signal handlers, configures stack size, sets up the
                // global arena, etc. None of that applies to WebAssembly — the
                // browser sandbox manages stack and memory itself, and there's
                // no signal infrastructure to install handlers into. Skip the
                // call entirely on wasm32 so the WASM module doesn't end up
                // importing a symbol that the JS runtime would have to stub.
                if (!g_repl_mode_enabled && !module->getTargetTriple().isWasm()) {
                    FunctionType* runtime_init_type = FunctionType::get(builder->getInt32Ty(), false);
                    Function* runtime_init_func = module->getFunction("eshkol_runtime_init");
                    if (!runtime_init_func) {
                        runtime_init_func = Function::Create(
                            runtime_init_type, Function::ExternalLinkage,
                            "eshkol_runtime_init", module.get());
                    }
                    builder->CreateCall(runtime_init_func, {}, "runtime_init");
                }

                // Store argc and argv to globals for (command-line)
                GlobalVariable* g_argc = module->getGlobalVariable("__eshkol_argc");
                GlobalVariable* g_argv = module->getGlobalVariable("__eshkol_argv");
                if (g_argc && g_argv) {
                    builder->CreateStore(argc_val, g_argc);
                    builder->CreateStore(argv_val, g_argv);
                }

                // Step 2: Initialize arena
                Value* arena_ptr;
                if (g_repl_mode_enabled) {
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        "__repl_shared_arena"
                    );
                    arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                } else {
                    arena_ptr = builder->CreateCall(getGlobalArenaFunc(), {});

                    // Also store in __repl_shared_arena for runtime functions
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        "__repl_shared_arena"
                    );
                    builder->CreateStore(arena_ptr, shared_arena_ref);
                    eshkol_debug("Loaded thread-safe global arena");
                }
                builder->CreateStore(arena_ptr, global_arena);

                // Step 2.5: Initialize lambda registry for homoiconic display
                builder->CreateCall(eshkol_lambda_registry_init_func);
                eshkol_debug("Initialized lambda registry for homoiconic display");

                // Step 3: Process global variable definitions BEFORE calling scheme_main
                current_function = c_main;
                for (size_t i = 0; i < num_asts_to_use; i++) {
                    // R7RS §5.3.1: procedure definitions of a redefined name assign
                    // to that name's binding location, in top-level order, exactly
                    // as in the no-user-main path above.
                    if (asts_to_use[i].type == ESHKOL_OP &&
                        asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                        asts_to_use[i].operation.define_op.is_function) {
                        emitMutableProcedureStoreForFunctionDefine(&asts_to_use[i]);
                        continue;
                    }
                    // Process non-function top-level defines to initialize global variables
                    if (asts_to_use[i].type == ESHKOL_OP &&
                        asts_to_use[i].operation.op == ESHKOL_DEFINE_OP &&
                        !asts_to_use[i].operation.define_op.is_function) {
                        codegenAST(&asts_to_use[i]);
                        eshkol_debug("Initialized global variable: %s", asts_to_use[i].operation.define_op.name);
                        // NORETURN SAFETY (#244): a `(define x (raise ...))` could
                        // emit a terminator. Move into a fresh block so the next
                        // global-define / scheme_main call doesn't land in a
                        // terminated entry block.
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            BasicBlock* after = BasicBlock::Create(
                                *context, "after_noreturn",
                                builder->GetInsertBlock()->getParent());
                            builder->SetInsertPoint(after);
                        }
                    }
                }

                // Step 3.5: Call __lambda_init__ to initialize captures AFTER global variables are defined
                // This copies values from global variables (like @x) to capture globals (like @lambda_0_capture_x)
                Function* lambda_init_func = module->getFunction("__lambda_init__");
                if (lambda_init_func) {
                    builder->CreateCall(lambda_init_func);
                    eshkol_debug("Called __lambda_init__ to initialize lambda captures (user main case)");
                }

                // Step 4: Generate S-expressions for lambdas
                if (!pending_lambda_sexprs.empty()) {
                    emitPendingLambdaRegistrations(arena_ptr);

                    // CRITICAL: Create S-expression aliases for variable-bound lambdas
                    // This copies lambda_sexpr values to var_sexpr globals AFTER they're populated
                    for (const auto& entry : global_symbol_table) {
                        if (entry.first.length() > 5 &&
                            entry.first.substr(entry.first.length() - 5) == "_func" &&
                            entry.second && isa<Function>(entry.second)) {

                            Function* func = cast<Function>(entry.second);
                            std::string func_name = func->getName().str();
                            std::string var_name = entry.first.substr(0, entry.first.length() - 5);
                            std::string lambda_sexpr_key = func_name + "_sexpr";

                            auto lambda_sexpr_it = global_symbol_table.find(lambda_sexpr_key);
                            if (lambda_sexpr_it != global_symbol_table.end()) {
                                std::string var_sexpr_key = var_name + "_sexpr";
                                GlobalVariable* var_sexpr_global = module->getNamedGlobal(var_sexpr_key);
                                if (var_sexpr_global) {
                                    // Copy lambda_sexpr value to var_sexpr
                                    Value* lambda_sexpr_val = builder->CreateLoad(
                                        int64_type, lambda_sexpr_it->second);
                                    builder->CreateStore(lambda_sexpr_val, var_sexpr_global);
                                    eshkol_debug("Initialized var_sexpr alias: %s = %s",
                                                var_sexpr_key.c_str(), lambda_sexpr_key.c_str());
                                }
                            }
                        }
                    }
                }

                // Step 5: Call scheme_main
                Value* result = builder->CreateCall(user_main);
                Value* result_int64 = unpackInt64FromTaggedValue(result);

                // Step 6: Leave the runtime-owned global arena alive.
                if (!g_repl_mode_enabled) {
                    eshkol_debug("Skipped runtime-owned global arena cleanup before main return (user main)");
                }

                // Step 6.5 (ESH-0216): pair eshkol_runtime_init() with a
                // matching eshkol_runtime_shutdown() before main returns.
                emitRuntimeShutdownBeforeMainReturn();

                // Step 7: Return
                Value* int32_result = builder->CreateTrunc(result_int64, int32_type);
                builder->CreateRet(int32_result);

                function_table["main"] = c_main;
            }
            } // end else (not library_mode)

            // TAIL TRANSFER: every <name>__eshkol_tail_body a musttail site named
            // must have a definition by now. Callees that were split already do;
            // the rest get a one-instruction forwarder. Must run before
            // pruneUnusedFreestandingDeclarations() and verification, both of
            // which treat a body-less internal function as an error.
            finalizeTailTransferThunks();
            finalizeWideVariadicDispatcher();

            // Finalize DWARF debug info before verification
            if (emit_debug_info_ && di_builder_) {
                di_builder_->finalize();
                eshkol_debug("Finalized DWARF debug info");
            }

            if (fatal_codegen_error_ || (ctx_ && ctx_->hasFatalCodegenError())) {
                eshkol_error("Failed to generate LLVM IR due to earlier code generation errors");
                return std::make_pair(nullptr, nullptr);
            }

            pruneUnusedFreestandingDeclarations();
            markFreestandingNoUnwind();
            verifyFreestandingKernelSafety();
            if (fatal_codegen_error_ || (ctx_ && ctx_->hasFatalCodegenError())) {
                eshkol_error("Failed freestanding kernel/interrupt safety verification");
                return std::make_pair(nullptr, nullptr);
            }

            // Coerce mismatched integer types before verification so wasm32
            // does not trip on i32 size_t / i64 byte-count mismatches in
            // generated calls or binary operators.  On native this is usually
            // a no-op since size_t is already i64.
            coerceCallArgIntegerTypes(*module);
            coerceIntegerBinaryOperandTypes(*module);

            // DWARF DEBUG INFO: make every instruction's debug location belong
            // to the function that contains it. Without this, a single backend
            // helper that moves the shared builder's insertion point without
            // carrying the location along makes the whole -g build fail
            // verification. See normalizeDebugLocations.
            if (emit_debug_info_) {
                normalizeDebugLocations(*module, *context);
            }

            // Verify the module
            std::string error_str;
            std::string ir_str;
            raw_string_ostream error_stream(error_str);
            raw_string_ostream ir_stream(ir_str);
            // An unconditional no-return emission continues in a fresh block
            // (eshkol::continueAfterNoReturn). An emitter that returned to its
            // caller without doing so shows up here as a block with
            // instructions behind its first `unreachable`; name each one.
            const auto past_unreachable = eshkol::blocksPastUnreachable(*module);
            for (const auto& past : past_unreachable) {
                eshkol_error("function '%s', block '%s': %u instruction(s) emitted after `unreachable`; "
                             "a no-return emission must continue in a fresh block (continueAfterNoReturn)",
                             past.function->getName().str().c_str(),
                             past.block->getName().str().c_str(),
                             past.trailing_instructions);
            }
            if (!past_unreachable.empty()) {
                if (std::getenv("ESHKOL_DUMP_IR_ON_VERIFY_FAIL")) {
                    module->print(llvm::errs(), nullptr);
                }
                eshkol_error("LLVM module verification failed: %zu block(s) continue after `unreachable`",
                             past_unreachable.size());
                return std::make_pair(nullptr, nullptr);
            }

            const char* no_verify_env = std::getenv("ESHKOL_NO_VERIFY");
            const bool skip_verify = (no_verify_env && no_verify_env[0] == '1' && no_verify_env[1] == '\0');
            if (!skip_verify && verifyModule(*module, &error_stream)) {
                // Diagnostic: with ESHKOL_DUMP_IR_ON_VERIFY_FAIL set, print the whole module
                // before failing. The verifier names the function and the block; it does
                // not show what was emitted into them, and there is no other way to get
                // the IR out once verification has refused it.
                if (std::getenv("ESHKOL_DUMP_IR_ON_VERIFY_FAIL")) {
                    module->print(llvm::errs(), nullptr);
                }
                eshkol_error("LLVM module verification failed: %s", error_str.c_str());
                return std::make_pair(nullptr, nullptr);
            }

            // Transfer ownership of both module and context
            return std::make_pair(std::move(module), std::move(context));
            
        } catch (const std::exception& e) {
            eshkol_error("Exception in LLVM code generation: %s", e.what());
            return std::make_pair(nullptr, nullptr);
        }
    }

Function* EshkolLLVMCodeGen::getStrlenFunc() { return funcs->getStrlen(); }

Function* EshkolLLVMCodeGen::getMallocFunc() { return funcs->getMalloc(); }

Function* EshkolLLVMCodeGen::getMemcpyFunc() { return funcs->getMemcpy(); }

Function* EshkolLLVMCodeGen::getMemsetFunc() { return funcs->getMemset(); }

Function* EshkolLLVMCodeGen::getStrcmpFunc() { return funcs->getStrcmp(); }

Function* EshkolLLVMCodeGen::getStrcpyFunc() { return funcs->getStrcpy(); }

Function* EshkolLLVMCodeGen::getStrcatFunc() { return funcs->getStrcat(); }

Function* EshkolLLVMCodeGen::getStrstrFunc() { return funcs->getStrstr(); }

Function* EshkolLLVMCodeGen::getSnprintfFunc() { return funcs->getSnprintf(); }

Function* EshkolLLVMCodeGen::getStrtodFunc() { return funcs->getStrtod(); }

void EshkolLLVMCodeGen::registerArenaFunctions() {
        // Register arena functions in function_table for name-based lookups
        function_table["arena_create"] = mem->getArenaCreate();
        function_table["arena_destroy"] = mem->getArenaDestroy();
        function_table["arena_allocate"] = mem->getArenaAllocate();
        function_table["arena_allocate_with_header"] = mem->getArenaAllocateWithHeader();
        function_table["arena_push_scope"] = mem->getArenaPushScope();
        function_table["arena_pop_scope"] = mem->getArenaPopScope();
        function_table["arena_allocate_cons_cell"] = mem->getArenaAllocateConsCell();
        function_table["arena_allocate_closure"] = mem->getArenaAllocateClosure();
        function_table["arena_allocate_tagged_cons_cell"] = mem->getArenaAllocateTaggedConsCell();
        function_table["arena_tagged_cons_get_int64"] = mem->getTaggedConsGetInt64();
        function_table["arena_tagged_cons_get_double"] = mem->getTaggedConsGetDouble();
        function_table["arena_tagged_cons_get_ptr"] = mem->getTaggedConsGetPtr();
        function_table["arena_tagged_cons_set_int64"] = mem->getTaggedConsSetInt64();
        function_table["arena_tagged_cons_set_double"] = mem->getTaggedConsSetDouble();
        function_table["arena_tagged_cons_set_ptr"] = mem->getTaggedConsSetPtr();
        function_table["arena_tagged_cons_set_null"] = mem->getTaggedConsSetNull();
        function_table["arena_tagged_cons_get_type"] = mem->getTaggedConsGetType();
        function_table["arena_tagged_cons_get_flags"] = mem->getTaggedConsGetFlags();
        function_table["arena_tagged_cons_set_tagged_value"] = mem->getTaggedConsSetTaggedValue();
        function_table["arena_tagged_cons_get_tagged_value"] = mem->getTaggedConsGetTaggedValue();
        function_table["arena_allocate_tape"] = mem->getArenaAllocateTape();
        function_table["arena_tape_add_node"] = mem->getArenaTapeAddNode();
        function_table["arena_tape_reset"] = mem->getArenaTapeReset();
        function_table["arena_tape_release"] = mem->getArenaTapeRelease();
        function_table["arena_tape_get_node"] = mem->getArenaTapeGetNode();
        function_table["arena_tape_get_node_count"] = mem->getArenaTapeGetNodeCount();
        function_table["arena_allocate_ad_node"] = mem->getArenaAllocateAdNode();

        eshkol_debug("Registered arena functions from MemoryCodegen");

        // Create additional display/utility functions (these need full codegen, not just declarations).
        // Freestanding object mode keeps hosted display helpers out of trivial
        // platform objects so they do not pull printf or other hosted symbols.
        if (!freestanding_codegen_) {
            createDisplayTensorRecursiveFunction();
        }
    }

Function* EshkolLLVMCodeGen::getArenaCreateFunc() { return mem->getArenaCreate(); }

Function* EshkolLLVMCodeGen::getGlobalArenaFunc() { return mem->getGlobalArena(); }

Function* EshkolLLVMCodeGen::getArenaDestroyFunc() { return mem->getArenaDestroy(); }

Function* EshkolLLVMCodeGen::getArenaAllocateFunc() { return mem->getArenaAllocate(); }

Function* EshkolLLVMCodeGen::getArenaPushScopeFunc() { return mem->getArenaPushScope(); }

Function* EshkolLLVMCodeGen::getArenaPopScopeFunc() { return mem->getArenaPopScope(); }

Function* EshkolLLVMCodeGen::getArenaAllocateConsCellFunc() { return mem->getArenaAllocateConsCell(); }

Function* EshkolLLVMCodeGen::getArenaAllocateClosureFunc() { return mem->getArenaAllocateClosure(); }

Function* EshkolLLVMCodeGen::getArenaAllocateClosureWithHeaderFunc() { return mem->getArenaAllocateClosureWithHeader(); }

Function* EshkolLLVMCodeGen::getArenaAllocateTaggedConsCellFunc() { return mem->getArenaAllocateTaggedConsCell(); }

Function* EshkolLLVMCodeGen::getArenaAllocateConsWithHeaderFunc() { return mem->getArenaAllocateConsWithHeader(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetInt64Func() { return mem->getTaggedConsGetInt64(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetDoubleFunc() { return mem->getTaggedConsGetDouble(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetPtrFunc() { return mem->getTaggedConsGetPtr(); }

Function* EshkolLLVMCodeGen::getTaggedConsSetInt64Func() { return mem->getTaggedConsSetInt64(); }

Function* EshkolLLVMCodeGen::getTaggedConsSetDoubleFunc() { return mem->getTaggedConsSetDouble(); }

Function* EshkolLLVMCodeGen::getTaggedConsSetPtrFunc() { return mem->getTaggedConsSetPtr(); }

Function* EshkolLLVMCodeGen::getTaggedConsSetNullFunc() { return mem->getTaggedConsSetNull(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetTypeFunc() { return mem->getTaggedConsGetType(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetFlagsFunc() { return mem->getTaggedConsGetFlags(); }

Function* EshkolLLVMCodeGen::getTaggedConsSetTaggedValueFunc() { return mem->getTaggedConsSetTaggedValue(); }

Function* EshkolLLVMCodeGen::getTaggedConsGetTaggedValueFunc() { return mem->getTaggedConsGetTaggedValue(); }

Function* EshkolLLVMCodeGen::getArenaAllocateTapeFunc() { return mem->getArenaAllocateTape(); }

Function* EshkolLLVMCodeGen::getArenaTapeAddNodeFunc() { return mem->getArenaTapeAddNode(); }

Function* EshkolLLVMCodeGen::getArenaTapeResetFunc() { return mem->getArenaTapeReset(); }

Function* EshkolLLVMCodeGen::getArenaTapeGetNodeFunc() { return mem->getArenaTapeGetNode(); }

Function* EshkolLLVMCodeGen::getArenaTapeGetNodeCountFunc() { return mem->getArenaTapeGetNodeCount(); }

Function* EshkolLLVMCodeGen::getArenaAllocateAdNodeFunc() { return mem->getArenaAllocateAdNode(); }

Value* EshkolLLVMCodeGen::unavailableParallelBuiltin(const std::string& func_name) {
        eshkol_error("Builtin '%s' is not available in freestanding codegen",
                     func_name.c_str());
        markFatalCodegenError();
        return nullptr;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
