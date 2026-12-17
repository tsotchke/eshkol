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
#include <eshkol/backend/llvm_codegen.h>
#include <eshkol/util/continuation_task.h>
#include <llvm/IR/InlineAsm.h>

namespace {

// Bounded wait for the AOT native link. Mirrors eshkol-run.cpp: a hung linker
// must never wedge the process. 0 = unbounded; ESHKOL_LINK_TIMEOUT_SECONDS
// overrides the 5-minute default.
unsigned int link_subprocess_timeout_seconds() {
    if (const char* raw = std::getenv("ESHKOL_LINK_TIMEOUT_SECONDS")) {
        char* end = nullptr;
        long parsed = std::strtol(raw, &end, 10);
        if (end && *end == '\0' && parsed >= 0) {
            return static_cast<unsigned int>(parsed);
        }
    }
    return 300;
}

bool append_host_runtime_link_args(std::vector<std::string>& link_args) {
#ifdef _WIN32
    for (auto runtime_arg : eshkol::platform::host_runtime_link_args()) {
        link_args.emplace_back(std::move(runtime_arg));
    }

    const auto has_cudadevrt = std::any_of(link_args.begin(), link_args.end(), [](const std::string& arg) {
        return std::filesystem::path(arg).filename() == "cudadevrt.lib";
    });
    if (!has_cudadevrt) {
        for (const auto& arg : link_args) {
            const auto path = std::filesystem::path(arg);
            if (path.filename() == "cudart.lib") {
                const auto candidate = path.parent_path() / "cudadevrt.lib";
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec)) {
                    link_args.emplace_back(candidate.string());
                }
                break;
            }
        }
    }

#ifndef __MINGW32__
    const std::string compiler_rt =
        eshkol::platform::compiler_rt_builtins_library();
    if (compiler_rt.empty()) {
        eshkol_error(
            "Generated Windows links require the compiler-rt builtins archive "
            "from the selected C++ driver '%s', but no LLVM %d "
            "clang_rt.builtins-{x86_64|aarch64}.lib was found. Set "
            "ESHKOL_CXX_COMPILER or LLVM_HOME to a complete matching LLVM "
            "toolchain.",
            eshkol::platform::cxx_compiler().c_str(), ESHKOL_HOST_LLVM_MAJOR);
        return false;
    }
    link_args.emplace_back(compiler_rt);
#endif
#else
    for (const auto& runtime_arg : eshkol::platform::host_runtime_link_args()) {
        link_args.emplace_back(runtime_arg);
    }
#endif
    return true;
}

void append_configured_link_args(const char* raw_args,
                                 std::vector<std::string>& link_args) {
    if (!raw_args || !*raw_args) {
        return;
    }
    std::string normalized(raw_args);
    std::replace(normalized.begin(), normalized.end(), ';', ' ');
    std::stringstream stream(normalized);
    std::string item;
    while (stream >> item) {
#ifdef __APPLE__
        if (item == "-lc++" || item == "-lc++abi") {
            continue;
        }
#endif
        link_args.emplace_back(
            eshkol::platform::cxx_driver_link_arg(std::move(item)));
    }
}

void append_host_agent_ffi_dependency_link_args(
    std::vector<std::string>& link_args,
    const std::filesystem::path& agent_library_dir) {
    std::vector<std::string> configured_args;
    append_configured_link_args(ESHKOL_HOST_AGENT_FFI_LINK_ARGS, configured_args);

    for (const auto& item : configured_args) {
        static constexpr const char* kAgentLibMarker = "@agent-lib@/";
        if (item.rfind(kAgentLibMarker, 0) == 0) {
            const auto package_dependency =
                agent_library_dir / item.substr(std::strlen(kAgentLibMarker));
            link_args.emplace_back(package_dependency.generic_string());
            continue;
        }
        // This AOT path has already resolved and appended the relocatable
        // agent archive beside libeshkol-runtime.  The configured string also
        // contains the build-tree archive and its force/whole-archive wrapper
        // for eshkol-run itself; replaying those tokens would both pin the
        // generated executable to the original build directory and load the
        // archive twice.  Preserve only the dependency closure discovered by
        // CMake (including optional libraries only when their source modules
        // were compiled).
        if (item == "-Wl,--whole-archive" ||
            item == "-Wl,--no-whole-archive" ||
            item.find("eshkol-agent-ffi") != std::string::npos) {
            continue;
        }
        link_args.emplace_back(item);
    }
}

void append_host_llvm_link_args(std::vector<std::string>& link_args) {
    auto configured = eshkol::platform::host_llvm_link_args();
    link_args.insert(link_args.end(), configured.begin(), configured.end());
}

void append_host_tensorcore_link_args(std::vector<std::string>& link_args) {
    append_configured_link_args(ESHKOL_HOST_TENSORCORE_LINK_ARGS, link_args);
}

} // namespace

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/TargetParser/Host.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/TargetParser/SubtargetFeature.h>
#include <llvm/CodeGen/CommandFlags.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar.h>
#include <llvm/Transforms/Scalar/GVN.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#include <llvm/Transforms/IPO/Internalize.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/DIBuilder.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/StandardInstrumentations.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/DiagnosticHandler.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <cstdlib>
#include <cstring>
#include <memory>

// ═══════════════════════════════════════════════════════════════════════════
// LLVM VERSION COMPATIBILITY
// LLVM 21 changed several APIs again. Keep older fallback paths explicit.
// ═══════════════════════════════════════════════════════════════════════════
#if LLVM_VERSION_MAJOR >= 21
#define ESHKOL_CODEGEN_FILETYPE CodeGenFileType::ObjectFile
#define ESHKOL_GET_INTRINSIC(mod, id, types) Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define ESHKOL_CODEGEN_FILETYPE CGFT_ObjectFile
#define ESHKOL_GET_INTRINSIC(mod, id, types) Intrinsic::getDeclaration(mod, id, types)
#endif

// Optimization level (0-3), configurable via -O flag. Default: 0 (no optimization).
static int g_optimization_level = 0;

// Map user-facing optimization level to LLVM CodeGenOptLevel
#if LLVM_VERSION_MAJOR >= 18
static llvm::CodeGenOptLevel getCodeGenOptLevel() {
    switch (g_optimization_level) {
        case 0:  return llvm::CodeGenOptLevel::None;
        case 1:  return llvm::CodeGenOptLevel::Less;
        case 2:  return llvm::CodeGenOptLevel::Default;
        case 3:  return llvm::CodeGenOptLevel::Aggressive;
        default: return llvm::CodeGenOptLevel::None;
    }
}
#else
static llvm::CodeGenOpt::Level getCodeGenOptLevel() {
    switch (g_optimization_level) {
        case 0:  return llvm::CodeGenOpt::None;
        case 1:  return llvm::CodeGenOpt::Less;
        case 2:  return llvm::CodeGenOpt::Default;
        case 3:  return llvm::CodeGenOpt::Aggressive;
        default: return llvm::CodeGenOpt::None;
    }
}
#endif

// Map user-facing optimization level to LLVM PassBuilder OptimizationLevel
static llvm::OptimizationLevel getPassBuilderOptLevel() {
    switch (g_optimization_level) {
        case 0:  return llvm::OptimizationLevel::O0;
        case 1:  return llvm::OptimizationLevel::O1;
        case 2:  return llvm::OptimizationLevel::O2;
        case 3:  return llvm::OptimizationLevel::O3;
        default: return llvm::OptimizationLevel::O0;
    }
}

static llvm::Triple getModuleTargetTriple(const llvm::Module& module) {
#if LLVM_VERSION_MAJOR >= 21
    return module.getTargetTriple();
#else
    return llvm::Triple(module.getTargetTriple());
#endif
}

/* Coerce mismatched integer call-argument types to match each callee's
 * declared parameter type.  Necessary on the wasm32 target where many
 * arena_allocate callsites across backend codegen files emit
 * an i64 size argument while the function is declared with i32 size_t.
 * On native (size_t = i64) this loop is a near-no-op since types already
 * match; on wasm32 it inserts ZExt/Trunc to satisfy the LLVM verifier
 * before WASM codegen runs.
 *
 * Only direct calls with a known Function callee are touched.  Only
 * IntegerType vs IntegerType mismatches are fixed; pointer/FP arg
 * mismatches indicate a real codegen bug and are left for the verifier
 * to reject loudly.  Variadic args past the fixed parameter count are
 * not coerced (they have no declared type to match).
 *
 * Centralising here is the architectural fix that doesn't require
 * touching the 144 callsites individually — they all funnel through
 * this pass before module verification.
 */
static void coerceCallArgIntegerTypes(llvm::Module& module) {
    using namespace llvm;
    // Two-phase to avoid any iterator-invalidation footgun: collect candidate
    // CallInsts first, then mutate.  Insertions from CreateZExtOrTrunc would
    // otherwise land inside the BB we're iterating over.
    SmallVector<CallInst*, 32> calls;
    for (Function& F : module) {
        for (BasicBlock& BB : F) {
            for (Instruction& I : BB) {
                if (auto* CI = dyn_cast<CallInst>(&I)) calls.push_back(CI);
            }
        }
    }
    for (CallInst* CI : calls) {
        Function* callee = CI->getCalledFunction();
        if (!callee) continue;  // indirect call
        FunctionType* FT = callee->getFunctionType();
        unsigned fixed = FT->getNumParams();
        IRBuilder<> builder(CI);
        for (unsigned i = 0; i < CI->arg_size(); ++i) {
            if (i >= fixed) break;  // variadic tail — no declared type
            Value* arg = CI->getArgOperand(i);
            Type* expected = FT->getParamType(i);
            Type* actual = arg->getType();
            if (actual == expected) continue;
            auto* aIT = dyn_cast<IntegerType>(actual);
            auto* eIT = dyn_cast<IntegerType>(expected);
            if (!aIT || !eIT) continue;  // not an int↔int mismatch
            Value* coerced = builder.CreateZExtOrTrunc(arg, expected,
                arg->hasName() ? arg->getName() + ".coerced" : Twine("arg.coerced"));
            CI->setArgOperand(i, coerced);
        }
    }
}

/* Coerce invalid integer binary-operator operands back to the instruction's
 * result type before verification.  The wasm32 target exposes this when byte
 * sizes are computed from i64 tensor/vector lengths and i32 size_t constants
 * (for example: `mul i64 %len, i32 8`).  LLVM's verifier rejects that IR, and
 * the intent at those callsites is a byte count in the result width.
 */
static void coerceIntegerBinaryOperandTypes(llvm::Module& module) {
    using namespace llvm;

    SmallVector<BinaryOperator*, 32> binary_ops;
    for (Function& F : module) {
        for (BasicBlock& BB : F) {
            for (Instruction& I : BB) {
                if (auto* BO = dyn_cast<BinaryOperator>(&I)) {
                    binary_ops.push_back(BO);
                }
            }
        }
    }

    for (BinaryOperator* BO : binary_ops) {
        auto* result_type = dyn_cast<IntegerType>(BO->getType());
        if (!result_type) continue;

        IRBuilder<> builder(BO);
        for (unsigned i = 0; i < 2; ++i) {
            Value* operand = BO->getOperand(i);
            if (operand->getType() == result_type) continue;

            auto* operand_type = dyn_cast<IntegerType>(operand->getType());
            if (!operand_type) continue;

            Value* coerced = nullptr;
            if (auto* constant = dyn_cast<ConstantInt>(operand)) {
                coerced = ConstantInt::get(
                    result_type,
                    constant->getValue().zextOrTrunc(result_type->getBitWidth()));
            } else {
                coerced = builder.CreateZExtOrTrunc(
                    operand,
                    result_type,
                    operand->hasName()
                        ? operand->getName() + ".binop.coerced"
                        : Twine("binop.coerced"));
            }
            BO->setOperand(i, coerced);
        }
    }
}

/* DWARF DEBUG INFO: enforce LLVM's function-level debug-location invariants as
 * the last step before module verification.
 *
 * A debug location is only meaningful inside the function whose DISubprogram
 * scopes it, and LLVM enforces that:
 *
 *   "!dbg attachment points at wrong subprogram for function"
 *   "inlinable function call in a function with debug info must have a !dbg
 *    location"
 *
 * Both failures come from one property of the backend: the current debug
 * location lives on a single shared IRBuilder whose insertion point is moved
 * across function boundaries by dozens of call sites -- entry-block alloca
 * hoists, out-of-line arithmetic helpers, lambda and nested-function bodies, AD
 * and tensor thunks. IRBuilderBase::SetInsertPoint(BB, IP) *overwrites* the
 * current location as a side effect when IP != BB->end() and leaves it alone
 * when IP == BB->end(), so a location can both leak into a function it does not
 * describe and silently go missing on the way back out. Restoring an insertion
 * point is not enough; the location has to be restored with it, at every one of
 * those sites.
 *
 * Codegen anchors locations at the boundaries it owns -- see
 * anchorDebugLocation, which is what makes the emitted line attribution
 * accurate. This pass is the invariant behind that: like
 * coerceCallArgIntegerTypes above, centralising here is the fix that does not
 * require every insertion-point helper in the backend to be individually
 * correct for -g builds to verify.
 *
 *   * function with no subprogram -> its instructions carry no debug location,
 *     rather than one scoped to whichever function was emitted around it;
 *   * function with a subprogram  -> every instruction's location is scoped to
 *     that subprogram. A wrong-scope location keeps its line and column (the
 *     line was real, only the scope was inherited); a missing one inherits the
 *     nearest preceding valid location, so line tables degrade gracefully
 *     instead of collapsing onto the function's opening line.
 */
static void normalizeDebugLocations(llvm::Module& module, llvm::LLVMContext& ctx) {
    using namespace llvm;

    auto scopedToSubprogram = [](const DebugLoc& dl, DISubprogram* sp) -> bool {
        if (!dl) return false;
        auto* local = dyn_cast_or_null<DILocalScope>(dl->getScope());
        if (!local || local->getSubprogram() != sp) return false;
        if (dl.getInlinedAt() && dl->getInlinedAtScope()->getSubprogram() != sp) {
            return false;
        }
        return true;
    };

    for (Function& F : module) {
        if (F.isDeclaration()) continue;

        DISubprogram* sp = F.getSubprogram();
        if (!sp) {
            for (BasicBlock& BB : F) {
                for (Instruction& I : BB) {
                    if (I.getDebugLoc()) I.setDebugLoc(DebugLoc());
                }
            }
            continue;
        }

        unsigned anchor_line = sp->getScopeLine();
        if (anchor_line == 0) anchor_line = sp->getLine();
        if (anchor_line == 0) anchor_line = 1;
        DebugLoc last = DILocation::get(ctx, anchor_line, 0, sp);

        for (BasicBlock& BB : F) {
            for (Instruction& I : BB) {
                DebugLoc dl = I.getDebugLoc();
                if (scopedToSubprogram(dl, sp)) {
                    last = dl;
                    continue;
                }
                if (dl) {
                    I.setDebugLoc(DILocation::get(ctx, dl.getLine(), dl.getCol(), sp));
                } else {
                    I.setDebugLoc(last);
                }
                last = I.getDebugLoc();
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Optimizer diagnostic policy.
//
// An LLVMContext with no diagnostic handler installed prints every diagnostic
// the optimizer raises straight to stderr, and optimization remarks are
// diagnostics like any other. That is the right default for a compiler driver
// the user invoked with -Rpass; it is the wrong default for Eshkol, where the
// optimizer runs behind `eshkol-run file.esk` and `eshkol-run -r file.esk` and
// its stderr is the *program's* stderr. A remark about a stdlib loop is not the
// program's output and must not appear in it.
//
// So the compiler states its own policy instead of inheriting LLVM's: pass
// remarks through only when the user asked for them with ESHKOL_LLVM_REMARKS,
// and let everything that is not a remark (errors, module-verification and
// inline-asm diagnostics) reach the default handler untouched.
//
// Note that this covers remarks LLVM emits unconditionally as well — an
// optimization *failure* note for a transformation that IR metadata forced is
// mandatory for the pass, and is only suppressible here.
// ─────────────────────────────────────────────────────────────────────────────
static bool llvmRemarksRequested() {
    static const bool requested = [] {
        // First-byte test against '0', the convention every other Eshkol
        // toggle that is not explicitly documented as word-valued uses.
        const char* v = std::getenv("ESHKOL_LLVM_REMARKS");
        return v && *v && v[0] != '0';
    }();
    return requested;
}

namespace {
class EshkolOptimizerDiagnosticHandler : public llvm::DiagnosticHandler {
public:
    bool handleDiagnostics(const llvm::DiagnosticInfo& info) override {
        // `true` means "handled, do not fall through to the default printer".
        if (llvm::isa<llvm::DiagnosticInfoOptimizationBase>(&info)) {
            return !llvmRemarksRequested();
        }
        return false;
    }
    bool isAnalysisRemarkEnabled(llvm::StringRef) const override {
        return llvmRemarksRequested();
    }
    bool isMissedOptRemarkEnabled(llvm::StringRef) const override {
        return llvmRemarksRequested();
    }
    bool isPassedOptRemarkEnabled(llvm::StringRef) const override {
        return llvmRemarksRequested();
    }
    bool isAnyRemarkEnabled() const override { return llvmRemarksRequested(); }
};
}  // namespace

// Install the policy above on the context a module belongs to. Called at the
// one place every optimization pipeline in the compiler runs — the AOT path and
// the `-r` JIT path both reach codegen through optimizeModule() — so a context
// created anywhere is covered before any pass can raise a remark on it.
static void applyOptimizerDiagnosticPolicy(llvm::LLVMContext& context) {
    context.setDiagnosticHandler(
        std::make_unique<EshkolOptimizerDiagnosticHandler>());
}

// Run LLVM optimization passes on a module before codegen
static void optimizeModule(llvm::Module& module, llvm::TargetMachine* TM, bool is_wasm = false) {
    applyOptimizerDiagnosticPolicy(module.getContext());

    // Always coerce mismatched integer types first.  On native this is a no-op;
    // on wasm32 it fixes size_t (i32) vs i64 mismatches that would otherwise
    // fail module verification before WASM emission.
    coerceCallArgIntegerTypes(module);
    coerceIntegerBinaryOperandTypes(module);

    // Huge generated functions (such as deeply nested quoted-datum builders)
    // trigger super-linear IR and codegen optimization passes. Mark only
    // functions above this instruction budget optnone+noinline so backend
    // compilation stays linear while normal functions keep full optimization.
    constexpr unsigned kMaxOptimizedFunctionInstructions = 50000;
    for (llvm::Function& fn : module) {
        if (fn.isDeclaration() || fn.hasOptNone()) continue;
        if (fn.getInstructionCount() > kMaxOptimizedFunctionInstructions) {
            fn.removeFnAttr(llvm::Attribute::AlwaysInline);
            fn.removeFnAttr(llvm::Attribute::OptimizeForSize);
            fn.removeFnAttr(llvm::Attribute::MinSize);
            fn.addFnAttr(llvm::Attribute::NoInline);
            fn.addFnAttr(llvm::Attribute::OptimizeNone);
        }
    }

    auto opt_level = getPassBuilderOptLevel();

    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;

    // Register LLVM's standard pass instrumentations so Attribute::OptimizeNone
    // is actually honored by function passes (such as MemCpyOptPass/MemorySSA)
    // in the new pass manager.
    llvm::PassInstrumentationCallbacks PIC;
    llvm::StandardInstrumentations SI(module.getContext(), /*DebugLogging=*/false);
    SI.registerCallbacks(PIC, &MAM);

    llvm::PassBuilder PB(TM, llvm::PipelineTuningOptions(), std::nullopt, &PIC);

    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    if (opt_level == llvm::OptimizationLevel::O0) {
        const llvm::Triple module_triple = getModuleTargetTriple(module);
        const bool is_windows_arm64 =
            module_triple.getArch() == llvm::Triple::aarch64 &&
            module_triple.isOSWindows();
        if (!is_wasm && is_windows_arm64) {
            // The native cleanup pipeline is needed for deep CPS on the Unix
            // targets, but it can exceed the Windows ARM64 lite smoke compile
            // budget on AD-heavy modules before the linker is reached.
            eshkol_info("Skipped LLVM O0 cleanup passes for Windows ARM64 target");
            return;
        }
        llvm::ModulePassManager MPM;
        const char* cleanup_pipeline = is_wasm
            ? "default<O1>"
            : "function(sroa,early-cse,instcombine<no-verify-fixpoint>,simplifycfg)";
        if (auto err = PB.parsePassPipeline(MPM, cleanup_pipeline)) {
            llvm::consumeError(std::move(err));
            eshkol_warn("Failed to parse LLVM O0 cleanup pipeline; continuing without cleanup");
            return;
        }
        MPM.run(module, MAM);
        eshkol_info("Applied LLVM O0 cleanup passes");
    } else {
        llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(opt_level);
        MPM.run(module, MAM);
        eshkol_info("Applied LLVM optimization passes at -O%d", g_optimization_level);
    }
}

// Dead-strip a standalone wasm module before emission.
//
// A wasm object emitted by eshkol-run bundles its stdlib as ordinary
// (external-linkage) function definitions. Nothing links the object
// afterwards — there is no wasm-ld --gc-sections pass — so on its own the
// per-module optimizer keeps every external symbol (they might be referenced
// by another translation unit) and the entire stdlib survives even when the
// program uses only a handful of functions.
//
// For a self-contained module loaded via WebAssembly.instantiate() only the
// declared exports (main / scheme_main / _start) can be reached from outside.
// Internalize everything else, then run GlobalDCE: any function or global not
// transitively reachable from an export — including unused stdlib — is removed.
// Functions that ARE used as first-class values keep a live ptrtoint reference
// at the use site, so they survive; only genuinely-unreachable code is dropped.
//
// This pairs with wasm codegen skipping the homoiconic display registry
// (homoiconicRegistryEnabled()): without that, main() would ptrtoint every
// top-level function and defeat the DCE below.
static void deadStripWasmModule(llvm::Module& module) {
    auto must_preserve = [](const llvm::GlobalValue& gv) -> bool {
        llvm::StringRef name = gv.getName();
        if (name == "main" || name == "scheme_main" || name == "_start") {
            return true;
        }
        if (const auto* fn = llvm::dyn_cast<llvm::Function>(&gv)) {
            if (fn->hasFnAttribute("wasm-export-name")) {
                return true;
            }
        }
        return false;
    };

    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;

    llvm::PassBuilder PB;
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    llvm::ModulePassManager MPM;
    MPM.addPass(llvm::InternalizePass(must_preserve));
    MPM.addPass(llvm::GlobalDCEPass());
    MPM.run(module, MAM);
    eshkol_info("Applied wasm dead-strip (internalize + globalDCE)");
}

#include <memory>
#include <map>
#include <unordered_map>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/reader_limits.h>
#include <unordered_set>
#include <set>
#include <string>
#include <vector>
#include <deque>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <stack>
#include <atomic>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <chrono>
#include <condition_variable>

#include "../core/taylor_opcodes.h"
#include <cstdio>
#include <cstddef>
#include <mutex>
#include <thread>
#ifdef __APPLE__
#include <mach-o/dyld.h>  /* _NSGetExecutablePath */
#endif

using namespace llvm;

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

// STDLIB LINKAGE: Flag to track whether the program uses stdlib
// When set, the generated code will call __eshkol_lib_init__ for homoiconic display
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

/* Module privacy is an internal linkage detail, not part of the source-level
 * name users should see in diagnostics. Private definitions are qualified as
 * __<module>__<symbol>; peel that prefix only when both delimiters exist. */
static std::string source_symbol_name(const std::string& name) {
    if (!name.starts_with("__")) return name;
    const size_t separator = name.find("__", 2);
    if (separator == std::string::npos || separator + 2 >= name.size()) return name;
    return name.substr(separator + 2);
}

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
class ScopedAstProvenance {
public:
    explicit ScopedAstProvenance(uint32_t source_file_id) {
        if (source_file_id == 0) return;
        if (source_file_id == g_source_file_id_active) return;
        const char* name = eshkol_source_file_name(source_file_id);
        if (!name || !*name) return;
        if (g_source_filepath == name) {
            // Same file under a different route in. Record the id so the next
            // node from this file settles on the integer compare above instead
            // of resolving the name again.
            g_source_file_id_active = source_file_id;
            return;
        }
        // Resolve the text BEFORE rebinding g_source_filepath: sourceTextForFile
        // short-circuits on `path == g_source_filepath` to reuse the ambient
        // text, so assigning the new path first made that test trivially true
        // and handed back the OUTGOING file's text — the caret then rendered a
        // line from the wrong file (or nothing, when the new line number ran
        // past the old file's end).
        const char* host = eshkol_source_file_host_path(source_file_id);
        std::string text = sourceTextForFile(std::string(host && *host ? host : name));
        saved_path_ = std::move(g_source_filepath);
        saved_host_ = std::move(g_source_hostpath);
        saved_text_ = std::move(g_source_text);
        saved_file_id_ = g_source_file_id_active;
        active_ = true;
        g_source_filepath = name;
        g_source_hostpath = host ? host : "";
        g_source_text = std::move(text);
        g_source_file_id_active = source_file_id;
    }
    ~ScopedAstProvenance() {
        if (!active_) return;
        g_source_filepath = std::move(saved_path_);
        g_source_hostpath = std::move(saved_host_);
        g_source_text = std::move(saved_text_);
        g_source_file_id_active = saved_file_id_;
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
    struct ExternalFuncInfo {
        size_t num_params;      // Number of fixed parameters
        bool is_variadic;       // Whether function accepts variadic arguments
    };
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

static constexpr size_t LIB_INIT_AST_CHUNK_SIZE = 4;
static constexpr size_t LIB_INIT_LAMBDA_SEXPR_CHUNK_SIZE = 4;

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
                eshkol::hott::HoleSynthesizer hole_synthesizer;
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
                eshkol::effects::checkProgram(asts_to_use, num_asts_to_use, type_checker);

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

            if (verifyModule(*module, &error_stream)) {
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

void EshkolLLVMCodeGen::createDisplayTensorRecursiveFunction() {
        // Recursive helper function for displaying tensors with proper dimensional nesting
        // Signature: void displayTensorRecursive(double* elements, uint64_t* dims, uint64_t num_dims, uint64_t current_dim, uint64_t offset)
        
        
        std::vector<Type*> params;
        params.push_back(PointerType::getUnqual(*context));  // double* elements
        params.push_back(PointerType::getUnqual(*context));  // uint64_t* dims
        params.push_back(int64_type);        // uint64_t num_dims
        params.push_back(int64_type);        // uint64_t current_dim
        params.push_back(int64_type);        // uint64_t offset
        
        FunctionType* func_type = FunctionType::get(
            void_type,
            params,
            false  // not varargs
        );
        
        display_tensor_recursive_func = Function::Create(
            func_type,
            Function::InternalLinkage,
            "displayTensorRecursive",
            module.get()
        );
        
        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", display_tensor_recursive_func);
        
        // Save old insertion point
        IRBuilderBase::InsertPoint old_ip = builder->saveIP();
        DebugLoc old_debug_loc = builder->getCurrentDebugLocation();
        builder->SetInsertPoint(entry);
        // Runtime helper with no DISubprogram; drop any inherited location.
        anchorDebugLocationToCurrentFunction();

        // Get parameters
        auto arg_it = display_tensor_recursive_func->arg_begin();
        Value* elements = &*arg_it++;
        elements->setName("elements");
        Value* dims = &*arg_it++;
        dims->setName("dims");
        Value* num_dims = &*arg_it++;
        num_dims->setName("num_dims");
        Value* current_dim = &*arg_it++;
        current_dim->setName("current_dim");
        Value* offset = &*arg_it;
        offset->setName("offset");
        
        Function* printf_func = function_table["printf"];
        
        // Check: current_dim == num_dims - 1? (base case)
        Value* num_dims_minus_1 = builder->CreateSub(num_dims, ConstantInt::get(int64_type, 1));
        Value* is_base_case = builder->CreateICmpEQ(current_dim, num_dims_minus_1);
        
        BasicBlock* base_case = BasicBlock::Create(*context, "base_case", display_tensor_recursive_func);
        BasicBlock* recursive_case = BasicBlock::Create(*context, "recursive_case", display_tensor_recursive_func);
        BasicBlock* func_exit = BasicBlock::Create(*context, "exit", display_tensor_recursive_func);
        
        builder->CreateCondBr(is_base_case, base_case, recursive_case);
        
        // === BASE CASE: Print innermost dimension ===
        builder->SetInsertPoint(base_case);
        builder->CreateCall(printf_func, {codegenString("(")});
        
        // Get dimension size at current_dim
        Value* dim_size_ptr = builder->CreateGEP(int64_type, dims, current_dim);
        Value* dim_size = builder->CreateLoad(int64_type, dim_size_ptr);
        
        // Loop: print elements
        BasicBlock* base_loop_cond = BasicBlock::Create(*context, "base_loop_cond", display_tensor_recursive_func);
        BasicBlock* base_loop_body = BasicBlock::Create(*context, "base_loop_body", display_tensor_recursive_func);
        BasicBlock* base_loop_exit = BasicBlock::Create(*context, "base_loop_exit", display_tensor_recursive_func);
        
        Value* base_i = builder->CreateAlloca(int64_type, nullptr, "base_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), base_i);
        builder->CreateBr(base_loop_cond);
        
        builder->SetInsertPoint(base_loop_cond);
        Value* i_val = builder->CreateLoad(int64_type, base_i);
        Value* i_less = builder->CreateICmpULT(i_val, dim_size);
        builder->CreateCondBr(i_less, base_loop_body, base_loop_exit);
        
        builder->SetInsertPoint(base_loop_body);
        // Add space before non-first elements
        Value* i_is_zero = builder->CreateICmpEQ(i_val, ConstantInt::get(int64_type, 0));
        BasicBlock* skip_space = BasicBlock::Create(*context, "skip_space", display_tensor_recursive_func);
        BasicBlock* print_space = BasicBlock::Create(*context, "print_space", display_tensor_recursive_func);
        BasicBlock* print_elem = BasicBlock::Create(*context, "print_elem", display_tensor_recursive_func);
        
        builder->CreateCondBr(i_is_zero, skip_space, print_space);
        
        builder->SetInsertPoint(print_space);
        builder->CreateCall(printf_func, {codegenString(" ")});
        builder->CreateBr(print_elem);
        
        builder->SetInsertPoint(skip_space);
        builder->CreateBr(print_elem);
        
        builder->SetInsertPoint(print_elem);
        // Print element at offset + i
        // Elements are stored as int64 (bit representation of doubles), need to bitcast
        Value* elem_idx = builder->CreateAdd(offset, i_val);
        Value* elem_ptr = builder->CreateGEP(int64_type, elements, elem_idx);
        Value* elem_bits = builder->CreateLoad(int64_type, elem_ptr);
        Value* elem_val = builder->CreateBitCast(elem_bits, double_type);
        builder->CreateCall(printf_func, {codegenString("%g"), elem_val});
        
        // Increment i
        Value* i_next = builder->CreateAdd(i_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(i_next, base_i);
        builder->CreateBr(base_loop_cond);
        
        builder->SetInsertPoint(base_loop_exit);
        builder->CreateCall(printf_func, {codegenString(")")});
        builder->CreateBr(func_exit);
        
        // === RECURSIVE CASE: Process outer dimension ===
        builder->SetInsertPoint(recursive_case);
        builder->CreateCall(printf_func, {codegenString("(")});
        
        // Calculate stride = product of dims[current_dim+1..num_dims-1]
        Value* stride = builder->CreateAlloca(int64_type, nullptr, "stride");
        builder->CreateStore(ConstantInt::get(int64_type, 1), stride);
        
        // Compute stride using loop
        Value* next_dim = builder->CreateAdd(current_dim, ConstantInt::get(int64_type, 1));
        
        BasicBlock* stride_loop_cond = BasicBlock::Create(*context, "stride_cond", display_tensor_recursive_func);
        BasicBlock* stride_loop_body = BasicBlock::Create(*context, "stride_body", display_tensor_recursive_func);
        BasicBlock* stride_loop_exit = BasicBlock::Create(*context, "stride_exit", display_tensor_recursive_func);
        
        Value* k = builder->CreateAlloca(int64_type, nullptr, "k");
        builder->CreateStore(next_dim, k);
        builder->CreateBr(stride_loop_cond);
        
        builder->SetInsertPoint(stride_loop_cond);
        Value* k_val = builder->CreateLoad(int64_type, k);
        Value* k_less = builder->CreateICmpULT(k_val, num_dims);
        builder->CreateCondBr(k_less, stride_loop_body, stride_loop_exit);
        
        builder->SetInsertPoint(stride_loop_body);
        Value* dim_k_ptr = builder->CreateGEP(int64_type, dims, k_val);
        Value* dim_k = builder->CreateLoad(int64_type, dim_k_ptr);
        Value* current_stride = builder->CreateLoad(int64_type, stride);
        Value* new_stride = builder->CreateMul(current_stride, dim_k);
        builder->CreateStore(new_stride, stride);
        Value* k_next = builder->CreateAdd(k_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(k_next, k);
        builder->CreateBr(stride_loop_cond);
        
        builder->SetInsertPoint(stride_loop_exit);
        Value* final_stride = builder->CreateLoad(int64_type, stride);
        
        // Get current dimension size
        Value* curr_dim_ptr = builder->CreateGEP(int64_type, dims, current_dim);
        Value* curr_dim_size = builder->CreateLoad(int64_type, curr_dim_ptr);
        
        // Loop over current dimension, recursing for each slice
        BasicBlock* rec_loop_cond = BasicBlock::Create(*context, "rec_loop_cond", display_tensor_recursive_func);
        BasicBlock* rec_loop_body = BasicBlock::Create(*context, "rec_loop_body", display_tensor_recursive_func);
        BasicBlock* rec_loop_exit = BasicBlock::Create(*context, "rec_loop_exit", display_tensor_recursive_func);
        
        Value* rec_i = builder->CreateAlloca(int64_type, nullptr, "rec_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), rec_i);
        builder->CreateBr(rec_loop_cond);
        
        builder->SetInsertPoint(rec_loop_cond);
        Value* i_val_rec = builder->CreateLoad(int64_type, rec_i);
        Value* i_less_rec = builder->CreateICmpULT(i_val_rec, curr_dim_size);
        builder->CreateCondBr(i_less_rec, rec_loop_body, rec_loop_exit);
        
        builder->SetInsertPoint(rec_loop_body);
        // Add space before non-first slices
        Value* i_is_zero_rec = builder->CreateICmpEQ(i_val_rec, ConstantInt::get(int64_type, 0));
        BasicBlock* skip_space_rec = BasicBlock::Create(*context, "skip_space_rec", display_tensor_recursive_func);
        BasicBlock* print_space_rec = BasicBlock::Create(*context, "print_space_rec", display_tensor_recursive_func);
        BasicBlock* make_recursive_call = BasicBlock::Create(*context, "recursive_call", display_tensor_recursive_func);
        
        builder->CreateCondBr(i_is_zero_rec, skip_space_rec, print_space_rec);
        
        builder->SetInsertPoint(print_space_rec);
        builder->CreateCall(printf_func, {codegenString(" ")});
        builder->CreateBr(make_recursive_call);
        
        builder->SetInsertPoint(skip_space_rec);
        builder->CreateBr(make_recursive_call);
        
        builder->SetInsertPoint(make_recursive_call);
        // RECURSIVE CALL: Process next dimension at offset + i*stride
        Value* new_offset = builder->CreateAdd(offset, builder->CreateMul(i_val_rec, final_stride));
        builder->CreateCall(display_tensor_recursive_func, {
            elements,
            dims,
            num_dims,
            next_dim,
            new_offset
        });
        
        // Increment i
        Value* i_next_rec = builder->CreateAdd(i_val_rec, ConstantInt::get(int64_type, 1));
        builder->CreateStore(i_next_rec, rec_i);
        builder->CreateBr(rec_loop_cond);
        
        builder->SetInsertPoint(rec_loop_exit);
        builder->CreateCall(printf_func, {codegenString(")")});
        builder->CreateBr(func_exit);
        
        // Exit point
        builder->SetInsertPoint(func_exit);
        builder->CreateRetVoid();
        
        // Restore insertion point
        builder->restoreIP(old_ip);
        builder->SetCurrentDebugLocation(old_debug_loc);
        anchorDebugLocationToCurrentFunction();

        function_table["displayTensorRecursive"] = display_tensor_recursive_func;
        eshkol_debug("Created recursive N-dimensional tensor display helper function");
    }

void EshkolLLVMCodeGen::collectRedefinedTopLevelNames(const eshkol_ast_t* asts, size_t num_asts) {
        redefined_toplevel_names.clear();
        toplevel_callee_names.clear();
        toplevel_asts_for_reassignment = asts;
        num_toplevel_asts_for_reassignment = asts ? num_asts : 0;
        reassigned_toplevel_memo.clear();
        if (!asts) return;

        std::unordered_map<std::string, unsigned> counts;
        for (size_t i = 0; i < num_asts; i++) {
            if (asts[i].type != ESHKOL_OP) continue;
            if (asts[i].operation.op != ESHKOL_DEFINE_OP) continue;
            if (asts[i].operation.define_op.is_external) continue;
            const char* name = asts[i].operation.define_op.name;
            if (!name || !name[0]) continue;
            const auto& def = asts[i].operation.define_op;
            if (def.is_function ||
                (def.value && def.value->type == ESHKOL_OP &&
                 def.value->operation.op == ESHKOL_LAMBDA_OP)) {
                toplevel_callee_names.insert(name);
            }
            counts[name]++;
        }

        for (const auto& entry : counts) {
            if (entry.second > 1) {
                redefined_toplevel_names.insert(entry.first);
                eshkol_debug("R7RS 5.3.1: '%s' is defined %u times at top level - "
                             "binding through a single mutable location",
                             entry.first.c_str(), entry.second);
            }
        }

        // Compute call-target mutation facts while the complete expanded AST
        // is still intact. Later codegen mutates some AST nodes; repeatedly
        // walking the unit from a fast path both did needless work and let a
        // query observe a partially lowered tree. astSetsVar already carries
        // the compiler's lexical-shadowing rules, so this caches only its
        // answers and introduces no second binding-name analysis.
        for (const std::string& name : toplevel_callee_names) {
            bool reassigned = isRedefinedTopLevelName(name.c_str());
            for (size_t i = 0; i < num_toplevel_asts_for_reassignment && !reassigned; ++i) {
                reassigned = astSetsVar(&toplevel_asts_for_reassignment[i], name);
            }
            reassigned_toplevel_memo.emplace(name, reassigned);
        }
    }

bool EshkolLLVMCodeGen::isRedefinedTopLevelName(const char* name) const {
        return name && name[0] &&
               redefined_toplevel_names.find(name) != redefined_toplevel_names.end();
    }

bool EshkolLLVMCodeGen::isReassignedTopLevelName(const char* name) {
        if (!name || !name[0]) return false;
        if (!g_repl_mode_enabled && toplevel_callee_names.count(name) == 0) return false;
        if (isRedefinedTopLevelName(name)) return true;
        auto memo_it = reassigned_toplevel_memo.find(name);
        if (memo_it != reassigned_toplevel_memo.end()) return memo_it->second;
        if (!g_repl_mode_enabled) return false;
        bool reassigned = false;
        const std::string var(name);
        for (size_t i = 0; i < num_toplevel_asts_for_reassignment && !reassigned; i++) {
            reassigned = astSetsVar(&toplevel_asts_for_reassignment[i], var);
        }
        reassigned_toplevel_memo.emplace(var, reassigned);
        return reassigned;
    }

bool EshkolLLVMCodeGen::lookupVariadicProcedure(const std::string& name,
                                 uint64_t* fixed_params_out) {
        auto it = variadic_function_info.find(name);
        if (it != variadic_function_info.end() && it->second.second) {
            if (fixed_params_out) *fixed_params_out = it->second.first;
            return true;
        }
        if (g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            auto rit = g_repl_variadic_functions.find(name);
            if (rit != g_repl_variadic_functions.end() && rit->second.second) {
                if (fixed_params_out) *fixed_params_out = rit->second.first;
                return true;
            }
        }
        return false;
    }

Value* EshkolLLVMCodeGen::emitFunctionAsCallableValue(Function* func, uint64_t num_params,
                                       bool is_variadic,
                                       uint64_t fixed_params,
                                       uint8_t return_category) {
        if (!func) return nullptr;

        Value* func_ptr_int = builder->CreatePtrToInt(func, intptr_type);
        Value* arena_ptr = getArenaPtr();

        // Pack closure info: no captures (bits 0-31), arity (bits 32-47),
        // variadic (bit 63). For a variadic procedure the arity slot carries
        // the FIXED parameter count, which is what the dispatcher unpacks.
        uint64_t arity_field = is_variadic ? fixed_params : num_params;
        uint64_t packed_info = (arity_field & 0xFFFF) << 32;
        if (is_variadic) packed_info |= (uint64_t)1 << 63;
        Value* packed_info_val = ConstantInt::get(int64_type, packed_info);

        Value* sexpr_ptr = intPtrConst(0);
        uint64_t return_type_info_val =
            ESHKOL_CLOSURE_RETURN_TYPE_INFO(return_category, arity_field, 0);
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));

        Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                 {arena_ptr, func_ptr_int, packed_info_val,
                                                  sexpr_ptr, return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);
        return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

Value* EshkolLLVMCodeGen::emitNamedFunctionAsCallableValue(Function* func,
                                            const std::string& user_name,
                                            uint64_t num_params) {
        uint64_t fixed_params = 0;
        bool is_variadic = lookupVariadicProcedure(user_name, &fixed_params);
        if (!is_variadic && func) {
            is_variadic = lookupVariadicProcedure(func->getName().str(), &fixed_params);
        }
        if (!func) return nullptr;
        const uint64_t arity = is_variadic ? fixed_params : num_params;
        if (user_name.empty()) return emitFunctionAsCallableValue(func, num_params, is_variadic, fixed_params);

        // A reference to a declared function denotes one procedure object. Its
        // environment is empty, so its header and descriptor can live with the
        // module. Fresh lambda expressions still allocate through the arena.
        const std::string key = "__eshkol_named_procedure." + func->getName().str() +
            "." + std::to_string(arity) + (is_variadic ? ".rest" : ".fixed");
        GlobalVariable* object = module->getNamedGlobal(key);
        if (!object) {
            const DataLayout& layout = module->getDataLayout();
            Constant* address = ConstantExpr::getPtrToInt(func, intptr_type);
            if (layout.getPointerSizeInBits() == 32) {
                // The C descriptor stores a uint64_t function address even on
                // wasm32. Use a pointer-width relocation and a zero high word.
                Constant* zero = ConstantInt::get(int32_type, 0);
                Constant* words[] = {address, zero};
                if (layout.isBigEndian()) std::swap(words[0], words[1]);
                address = ConstantArray::get(ArrayType::get(int32_type, 2), words);
            }
            auto* pointer = PointerType::getUnqual(*context);
            auto* null_pointer = ConstantPointerNull::get(pointer);
            auto* payload_type = StructType::get(*context, {address->getType(), pointer, int64_type,
                pointer, int8_type, int8_type, int8_type, int8_type, int32_type});
            auto* payload = ConstantStruct::get(payload_type, {
                address, null_pointer, ConstantInt::get(int64_type, 0), null_pointer,
                ConstantInt::get(int8_type, CLOSURE_RETURN_UNKNOWN), ConstantInt::get(int8_type, arity),
                ConstantInt::get(int8_type, is_variadic ? CLOSURE_FLAG_VARIADIC : 0),
                ConstantInt::get(int8_type, 0), ConstantInt::get(int32_type, arity >> 8)});
            auto* header_type = StructType::get(*context, {int8_type, int8_type, Type::getInt16Ty(*context), int32_type});
            auto* header = ConstantStruct::get(header_type, {
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_LAMBDA_SEXPR), ConstantInt::get(int8_type, 0),
                ConstantInt::get(Type::getInt16Ty(*context), 0),
                ConstantInt::get(int32_type, layout.getTypeAllocSize(payload_type).getFixedValue())});
            auto* object_type = StructType::get(*context, {header_type, payload_type});
            auto linkage = func->hasLocalLinkage() ? GlobalValue::InternalLinkage : GlobalValue::LinkOnceODRLinkage;
            object = new GlobalVariable(*module, object_type, false, linkage,
                                        ConstantStruct::get(object_type, {header, payload}), key);
            object->setAlignment(Align(8));
        }
        return packPtrToTaggedValue(builder->CreateStructGEP(object->getValueType(), object, 1),
                                    ESHKOL_VALUE_CALLABLE);
    }

void EshkolLLVMCodeGen::emitMutableProcedureStoreForFunctionDefine(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP ||
            ast->operation.op != ESHKOL_DEFINE_OP ||
            !ast->operation.define_op.is_function ||
            ast->operation.define_op.is_external) {
            return;
        }

        const char* name = ast->operation.define_op.name;
        if (library_mode || !isReassignedTopLevelName(name)) return;

        auto declared_it = declared_functions_by_ast.find(ast);
        if (declared_it == declared_functions_by_ast.end() || !declared_it->second) {
            eshkol_debug("Mutable procedure binding: no declared function for '%s' - "
                         "skipping location store", name);
            return;
        }

        std::string storage_name =
            userGlobalStorageName(name, g_repl_mode_enabled, library_mode);
        GlobalVariable* location = module->getNamedGlobal(storage_name);
        if (!location) {
            eshkol_debug("Mutable procedure binding: no location global for '%s' (%s)",
                         name, storage_name.c_str());
            return;
        }

        // SW-27: a redefined name bound to a REST-ARG procedure is stored
        // through this location as a value, so it needs the variadic shape
        // for the same reason any other function-as-value reference does.
        uint64_t arity = ast->operation.define_op.num_params;
        Value* callable = ast->operation.define_op.is_variadic
            ? emitFunctionAsCallableValue(declared_it->second, arity,
                                          /*is_variadic=*/true, arity)
            : emitNamedFunctionAsCallableValue(declared_it->second,
                                               name ? name : "", arity);
        if (!callable) return;

        builder->CreateStore(callable, location);
        // The location is the binding: keep both symbol tables pointing at it so
        // every later reference (call or value read) loads from it.
        symbol_table[name] = location;
        global_symbol_table[name] = location;
        function_arity_table[name] = arity;
        eshkol_debug("Mutable procedure binding: stored '%s' (arity=%llu) into "
                     "binding location %s", name,
                     (unsigned long long)arity, storage_name.c_str());
    }

DISubprogram* EshkolLLVMCodeGen::createDefineSubprogram(Function* function,
                                        const char* func_name,
                                        unsigned line_no,
                                        uint64_t num_params,
                                        bool is_variadic,
                                        bool is_definition) {
        if (!emit_debug_info_ || !di_builder_ || !di_file_ || !function || !func_name) {
            return nullptr;
        }

        // Subroutine type: return + parameters, all left unspecified (Eshkol
        // values are dynamically tagged, so there is no single DWARF type).
        SmallVector<Metadata*, 8> di_param_types;
        di_param_types.push_back(nullptr);            // return type
        for (uint64_t i = 0; i < num_params; ++i) {
            di_param_types.push_back(nullptr);        // parameter types
        }
        if (is_variadic) {
            di_param_types.push_back(nullptr);        // rest parameter
        }
        DISubroutineType* di_func_type = di_builder_->createSubroutineType(
            di_builder_->getOrCreateTypeArray(di_param_types));

        // The linkage name must match the LLVM symbol or the verifier rejects the
        // attachment ("!dbg attachment points at wrong subprogram for function").
        // In REPL mode the symbol is the versioned `f__rvN` name.
        return di_builder_->createFunction(
            di_file_,                    // Scope (file)
            func_name,                   // Source-level name
            function->getName(),         // Linkage name
            di_file_,                    // File
            line_no,                     // Line number
            di_func_type,                // Type
            line_no,                     // Scope line
            DINode::FlagPrototyped,
            is_definition ? DISubprogram::SPFlagDefinition
                          : DISubprogram::SPFlagZero);
    }

void EshkolLLVMCodeGen::anchorDebugLocation(unsigned line, unsigned column) {
        if (!emit_debug_info_) return;
        BasicBlock* bb = builder->GetInsertBlock();
        if (!bb) return;
        Function* fn = bb->getParent();
        DISubprogram* sp = fn ? fn->getSubprogram() : nullptr;
        if (!sp) {
            // Synthetic helper with no debug info of its own (__lambda_init__,
            // display thunks, worker trampolines). It must not inherit a
            // location scoped to a real function's subprogram.
            if (builder->getCurrentDebugLocation()) {
                builder->SetCurrentDebugLocation(DebugLoc());
            }
            return;
        }

        DebugLoc cur = builder->getCurrentDebugLocation();
        bool scope_ok = false;
        if (cur) {
            if (auto* local = dyn_cast_or_null<DILocalScope>(cur->getScope())) {
                scope_ok = (local->getSubprogram() == sp);
            }
        }

        unsigned l = line;
        if (l == 0) {
            if (scope_ok) return;            // already valid here; leave it alone
            l = sp->getScopeLine();
            if (l == 0) l = sp->getLine();
            if (l == 0) l = 1;
        }
        if (scope_ok && cur.getLine() == l && cur.getCol() == column) return;
        builder->SetCurrentDebugLocation(DILocation::get(*context, l, column, sp));
    }

void EshkolLLVMCodeGen::anchorDebugLocationToCurrentFunction() { anchorDebugLocation(0, 0); }

void EshkolLLVMCodeGen::createFunctionDeclaration(const eshkol_ast_t* ast) {
        if (ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP ||
            !ast->operation.define_op.is_function) {
            return;
        }

        const char* func_name = ast->operation.define_op.name;
        uint64_t num_params = ast->operation.define_op.num_params;
        bool is_variadic = ast->operation.define_op.is_variadic && ast->operation.define_op.rest_param;

        // Create polymorphic function type - all parameters and return type are tagged_value
        std::vector<Type*> param_types(num_params, tagged_value_type);

        // VARIADIC FIX: Add extra parameter for rest list
        if (is_variadic) {
            param_types.push_back(tagged_value_type);  // rest parameter (list of remaining args)
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type, // return tagged_value
            param_types,
            false // not varargs - we handle variadics by passing a list
        );

        // REPL HOT RELOAD: In REPL mode, give each top-level function definition
        // a unique LLVM symbol name (e.g. "f__rv0", "f__rv1") so the JIT does not
        // collapse redefinitions via linkonce/weak "first def wins". Calls reach
        // the latest version through the __repl_fwd_<name> slot indirection that
        // registerContextFunction sets up below. Use ExternalLinkage on the
        // versioned name (each version is a unique JIT symbol).
        //
        // The function/variable namespaces are mutually exclusive — defining
        // `f` as a function clears any prior variable registration so reads
        // and calls of `f` see a function, not a stale value or closure.
        const auto& def_op = ast->operation.define_op;
        const bool explicit_c_export =
            def_op.export_symbol || def_op.export_name != nullptr || def_op.is_weak;
        std::string llvm_func_name = explicit_c_export
            ? std::string(func_name)
            : mangleSchemeFunctionLinkerName(func_name);
        GlobalValue::LinkageTypes link = publicDefinitionLinkage(library_mode);
        if (g_repl_mode_enabled) {
            int v = g_repl_define_counter.fetch_add(1, std::memory_order_relaxed);
            llvm_func_name = std::string(func_name) + "__rv" + std::to_string(v);
            link = GlobalValue::ExternalLinkage;
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            g_repl_user_function_names.insert(func_name);
            g_repl_user_variable_names.erase(func_name);
            g_repl_symbol_addresses.erase(func_name);
        } else if (!library_mode && !def_op.is_external && !explicit_c_export &&
                   llvm_func_name != "main" && llvm_func_name != "scheme_main" &&
                   llvm_func_name != "_start") {
            // Standalone executable definitions stay internal to the module so
            // user-defined Scheme procedures never interpose on libc/POSIX or
            // runtime symbols during linking.
            link = GlobalValue::InternalLinkage;
        }

        Function* function = Function::Create(
            func_type,
            link,
            llvm_func_name,
            module.get()
        );
        applyDefineFunctionAttributes(ast->operation.define_op, function);

        // Set parameter names
        auto arg_it = function->arg_begin();
        if (ast->operation.define_op.parameters) {
            for (uint64_t i = 0; i < num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                if (ast->operation.define_op.parameters[i].type == ESHKOL_VAR &&
                    ast->operation.define_op.parameters[i].variable.id) {
                    arg_it->setName(ast->operation.define_op.parameters[i].variable.id);
                }
            }
        }
        // Set name for rest parameter
        if (is_variadic && arg_it != function->arg_end()) {
            arg_it->setName(ast->operation.define_op.rest_param);
        }

        // VARIADIC FIX: Register variadic function info
        //
        // REDEFINE-SHADOW FIX: When a user redefines a stdlib function with a
        // different (variadic vs fixed-arity) signature, the call sites
        // dispatch through `variadic_function_info` (line ~14233), not the
        // fresh signature on the LLVM Function we just created.  If we
        // *don't* update or clear this map, the second `(define …)` keeps
        // the stdlib's variadic entry — the codegen lowers calls with
        // stdlib's calling convention, the linker resolves to the user's
        // strong external (after ce4ec65), and we get a no-capture arity
        // mismatch warning at compile and a runtime "Type error in =" or
        // crash.  Reproducer: tests/features/ultimate_math_stress.esk
        // before its workaround commit defining `gradient-descent` (4
        // fixed args) on top of stdlib's `(gradient-descent f x0 . opts)`
        // (variadic 2+rest).
        //
        // Always overwrite or erase so the latest define wins:
        if (is_variadic) {
            variadic_function_info[func_name] = std::make_pair(num_params, true);
            // REPL MODE: Also register in global REPL context for cross-evaluation calls
            if (g_repl_mode_enabled) {
                eshkol_repl_register_variadic_function(func_name, num_params, true);
            }
            // Persist variadic-ness in the LLVM function attribute so a
            // consumer reading stdlib.bc (e.g. the REPL's ReplJITContext
            // discovering stdlib.o symbols) can re-populate its variadic
            // registry. Without this, `(make-list 3 'x)` crossing from a
            // user REPL expression into a precompiled stdlib function has
            // no way to know it should cons args into a list first — it
            // emits fixed-arity IR and the stdlib body reads garbage for
            // `(cdr args)`.
            function->addFnAttr("eshkol-variadic",
                                std::to_string(num_params));
            eshkol_debug("Registered variadic function %s with %llu fixed params",
                        func_name, (unsigned long long)num_params);
        } else {
            // The new definition is fixed-arity.  Drop any leftover
            // variadic entry from a prior define (the redefine-shadow
            // case) so call-site dispatch uses the new signature.
            auto stale_var = variadic_function_info.find(func_name);
            if (stale_var != variadic_function_info.end()) {
                eshkol_debug("Clearing stale variadic entry for redefined function %s",
                             func_name);
                variadic_function_info.erase(stale_var);
            }
            if (g_repl_mode_enabled) {
                eshkol_repl_register_variadic_function(func_name, num_params, false);
            }
        }

        // FUNCTION-AS-VALUE FIX: Record arity for closure wrapping when function is used as value
        function_arity_table[func_name] = num_params;

        // ESH-0078: Record the function's source body AST so an AD operator
        // applied to this function by name (e.g. (gradient L x)) can run the
        // same source-level tensor-flow analysis inline lambdas get.
        if (ast->operation.define_op.value) {
            function_body_ast[func_name] = ast->operation.define_op.value;
        }
        // ESH-0187: record the full define node (params + body) for P2 mono.
        function_def_ast[func_name] = ast;

        // DWARF DEBUG INFO: attach a *declaration* subprogram. This function has
        // no body yet, and may never get one (`:external` defines resolve to the
        // pre-linked stdlib object). codegenFunctionDefinition upgrades this to a
        // definition subprogram at the moment it creates the entry block -- see
        // createDefineSubprogram for why the flavour must track the body.
        if (emit_debug_info_ && di_builder_ && di_file_) {
            unsigned line_no = ast->line > 0 ? ast->line : 1;
            DISubprogram* di_sp = createDefineSubprogram(
                function, func_name, line_no, num_params, is_variadic,
                /*is_definition=*/false);
            if (di_sp) {
                function->setSubprogram(di_sp);
                eshkol_debug("Attached declaration DISubprogram to %s at line %u",
                             func_name, line_no);
            }
        }

        registerContextFunction(func_name, function);
        declared_functions_by_ast[ast] = function;
        eshkol_debug("Created polymorphic function declaration: %s with %llu tagged_value parameters%s",
                    func_name, (unsigned long long)num_params, is_variadic ? " (variadic)" : "");
    }

void EshkolLLVMCodeGen::preGenerateTopLevelLambdas(const eshkol_ast_t* asts, size_t num_asts) {
        // Create a temporary init function to use as insertion point for any capture loads
        FunctionType* init_type = FunctionType::get(void_type, false);
        Function* init_func = Function::Create(init_type, Function::InternalLinkage,
                                                "__lambda_init__", module.get());
        BasicBlock* init_entry = BasicBlock::Create(*context, "entry", init_func);
        bool generated_any = false;

        IRBuilderBase::InsertPoint saved_point = builder->saveIP();
        Function* saved_function = current_function;

        builder->SetInsertPoint(init_entry);
        current_function = init_func;
        // __lambda_init__ has no DISubprogram; drop any inherited location.
        anchorDebugLocationToCurrentFunction();

        for (size_t i = 0; i < num_asts; i++) {
            // Look for (define var (lambda ...)) patterns
            if (asts[i].type == ESHKOL_OP &&
                asts[i].operation.op == ESHKOL_DEFINE_OP &&
                !asts[i].operation.define_op.is_external &&
                !asts[i].operation.define_op.is_function) {

                const char* var_name = asts[i].operation.define_op.name;
                const eshkol_ast_t* value = asts[i].operation.define_op.value;

                // Check if value is a lambda expression
                if (value && value->type == ESHKOL_OP &&
                    value->operation.op == ESHKOL_LAMBDA_OP) {

                    eshkol_debug("Pre-generating lambda for top-level define: %s", var_name);
                    generated_any = true;

                    // Generate the lambda function
                    Value* lambda_func = codegenLambda(&value->operation);

                    // A reassigned name gets no static alias and no source
                    // alias: neither describes the binding after the
                    // assignment (static_callee_binding.h).
                    if (lambda_func && isa<Function>(lambda_func) &&
                        !isReassignedTopLevelName(var_name)) {
                        Function* actual_func = cast<Function>(lambda_func);
                        // Store the function reference for gradient/derivative resolution
                        symbol_table[std::string(var_name) + "_func"] = actual_func;
                        global_symbol_table[std::string(var_name) + "_func"] = actual_func;
                        eshkol_debug("Pre-generated lambda stored as %s_func", var_name);

                        // HOMOICONIC FIX: Pre-create the var_sexpr global so display code can find it
                        // The actual S-expression value will be copied later during variable definition
                        std::string lambda_name = actual_func->getName().str();
                        std::string lambda_sexpr_key = lambda_name + "_sexpr";
                        std::string var_sexpr_key = std::string(var_name) + "_sexpr";

                        GlobalVariable* lambda_sexpr_global = module->getNamedGlobal(lambda_sexpr_key);
                        if (lambda_sexpr_global && !module->getNamedGlobal(var_sexpr_key)) {
                            // Create var_sexpr global (initial value will be set later)
                            new GlobalVariable(
                                *module, int64_type, false,
                                sexprGlobalLinkage(library_mode, GlobalValue::ExternalLinkage),
                                ConstantInt::get(int64_type, 0),
                                var_sexpr_key
                            );
                            eshkol_debug("Pre-created S-expression alias global: %s for %s",
                                        var_sexpr_key.c_str(), lambda_sexpr_key.c_str());
                        }
                    }
                }
            }
        }

        if (generated_any) {
            builder->CreateRetVoid();
        }

        // Restore state
        builder->restoreIP(saved_point);
        current_function = saved_function;

        if (!generated_any) {
            init_func->eraseFromParent();
        }
    }

void EshkolLLVMCodeGen::declareNestedFunctions(const eshkol_ast_t* ast) {
        if (!ast) return;
        thread_local size_t declare_depth = 0;
        if (declare_depth >= eshkol_reader_max_pass_depth()) return;
        struct DeclareDepthGuard {
            size_t& d;
            explicit DeclareDepthGuard(size_t& depth) : d(depth) { ++d; }
            ~DeclareDepthGuard() { --d; }
        } depth_guard(declare_depth);

        // Check if this is a function definition - just recurse, don't declare
        // (nested functions are handled at codegen time by codegenNestedFunctionDefinition)
        if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_DEFINE_OP &&
            ast->operation.define_op.is_function) {
            // Recurse into the function body to find deeper nested functions
            if (ast->operation.define_op.value) {
                declareNestedFunctions(ast->operation.define_op.value);
            }
        }

        // Recurse into operation operands
        if (ast->type == ESHKOL_OP) {
            {
                enum class AstRoute { Define, Sequence, Let, Call, Lambda, OtherOperations };
                switch (eshkol::routeAstOperation(ast->operation.op,
                    eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                        ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_COND_OP,
                        ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                        ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                        ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                        ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                        ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                        ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                        ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                        ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                        ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                        ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                        ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                        ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                        ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                        ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                        ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                        ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                        ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                        ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                        ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                        ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                        ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                        ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                        ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                        ESHKOL_THE_OP
                    >{}
                )) {
                case AstRoute::Define:
                    if (ast->operation.define_op.value) {
                        declareNestedFunctions(ast->operation.define_op.value);
                    }
                    break;
                case AstRoute::Sequence:
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        declareNestedFunctions(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;
                case AstRoute::Let:
                    // Check bindings for function definitions (bindings are cons cells: (var . value))
                    for (uint64_t i = 0; i < ast->operation.let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &ast->operation.let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            declareNestedFunctions(binding->cons_cell.cdr);
                        }
                    }
                    // Check body
                    if (ast->operation.let_op.body) {
                        declareNestedFunctions(ast->operation.let_op.body);
                    }
                    break;
                case AstRoute::Call:
                    if (ast->operation.call_op.func) {
                        declareNestedFunctions(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        declareNestedFunctions(&ast->operation.call_op.variables[i]);
                    }
                    break;
                case AstRoute::Lambda:
                    if (ast->operation.lambda_op.body) {
                        declareNestedFunctions(ast->operation.lambda_op.body);
                    }
                    break;
                case AstRoute::OtherOperations:
                    break;
            }
            }
        }
        // Also handle cons cells (for list structures)
        else if (ast->type == ESHKOL_CONS) {
            if (ast->cons_cell.car) declareNestedFunctions(ast->cons_cell.car);
            if (ast->cons_cell.cdr) declareNestedFunctions(ast->cons_cell.cdr);
        }
    }

bool EshkolLLVMCodeGen::isLibraryInitAST(const eshkol_ast_t& ast) const {
        if (ast.type != ESHKOL_OP) {
            return false;
        }
        if (ast.operation.op == ESHKOL_DEFINE_OP) {
            return !ast.operation.define_op.is_function;
        }
        return ast.operation.op == ESHKOL_SET_OP;
    }

void EshkolLLVMCodeGen::codegenLibraryInitAST(const eshkol_ast_t& ast) {
        codegenAST(&ast);
        if (ast.operation.op == ESHKOL_DEFINE_OP) {
            eshkol_debug("Library init: initialized global variable: %s",
                         ast.operation.define_op.name);
        } else if (ast.operation.op == ESHKOL_SET_OP) {
            eshkol_debug("Library init: executed set! for: %s",
                         ast.operation.set_op.name ? ast.operation.set_op.name : "(unknown)");
        }
    }

Function* EshkolLLVMCodeGen::createLibraryInitChunkFunction(
        FunctionType* init_type,
        size_t chunk_index,
        const eshkol_ast_t* asts,
        const std::vector<size_t>& init_indices,
        size_t begin_index,
        size_t end_index
) {
        std::string chunk_name = "__eshkol_lib_init_chunk_" + std::to_string(chunk_index);
        Function* chunk_func = Function::Create(init_type, Function::InternalLinkage,
                                                chunk_name, module.get());
        chunk_func->addFnAttr(Attribute::NoInline);

        BasicBlock* entry = BasicBlock::Create(*context, "entry", chunk_func);
        IRBuilderBase::InsertPoint saved_point = builder->saveIP();
        Function* saved_function = current_function;

        builder->SetInsertPoint(entry);
        current_function = chunk_func;

        Value* arena_param = chunk_func->arg_begin();
        arena_param->setName("arena");

        for (size_t i = begin_index; i < end_index; i++) {
            codegenLibraryInitAST(asts[init_indices[i]]);
        }

        if (builder->GetInsertBlock() && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRetVoid();
        }

        builder->restoreIP(saved_point);
        current_function = saved_function;
        return chunk_func;
    }

void EshkolLLVMCodeGen::emitLambdaSExprRegistration(const LambdaSExprMetadata& meta) {
        Value* sexpr_ptr = codegenLambdaToSExpr(meta.lambda_ast);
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
        global_symbol_table[sexpr_key] = sexpr_global;

        // Register this lambda in the registry for homoiconic display
        Function* lambda_func = resolveFunctionByLogicalName(meta.lambda_name);
        if (lambda_func) {
            Value* func_ptr_int = builder->CreatePtrToInt(lambda_func, intptr_type);
            Value* name_str = builder->CreateGlobalString(meta.lambda_name);
            builder->CreateCall(eshkol_lambda_registry_add_func,
                {func_ptr_int, toIntPtr(sexpr_ptr), name_str});
            eshkol_debug("Library init: registered lambda '%s' in homoiconic registry",
                         meta.lambda_name.c_str());
        }
    }

Function* EshkolLLVMCodeGen::createLibraryLambdaSExprChunkFunction(
        FunctionType* init_type,
        size_t chunk_index,
        size_t begin_index,
        size_t end_index
) {
        std::string chunk_name = "__eshkol_lib_init_sexpr_chunk_" + std::to_string(chunk_index);
        Function* chunk_func = Function::Create(init_type, Function::InternalLinkage,
                                                chunk_name, module.get());
        chunk_func->addFnAttr(Attribute::NoInline);

        BasicBlock* entry = BasicBlock::Create(*context, "entry", chunk_func);
        IRBuilderBase::InsertPointGuard insertion_guard(*builder);
        Function* saved_function = current_function;

        builder->SetInsertPoint(entry);
        builder->SetCurrentDebugLocation(DebugLoc());
        current_function = chunk_func;

        Value* arena_param = chunk_func->arg_begin();
        arena_param->setName("arena");

        for (size_t i = begin_index; i < end_index; i++) {
            emitLambdaSExprRegistration(pending_lambda_sexprs[i]);
        }

        builder->CreateRetVoid();
        current_function = saved_function;
        return chunk_func;
    }

void EshkolLLVMCodeGen::finalizeLibrarySymbols(const eshkol_ast_t* asts, size_t num_asts) {
        // Make named functions external linkage for library export
        // Keep lambda functions as internal to avoid conflicts with user code
        for (auto& pair : function_table) {
            if (pair.second && pair.first != "__lambda_init__") {
                if (pair.second->isDeclaration()) {
                    continue;
                }
                // Skip runtime functions that need external linkage (they're declarations, not definitions)
                if (pair.first.find("eshkol_") == 0 || pair.first.find("arena_") == 0) {
                    // Keep external linkage for runtime function declarations
                    continue;
                }
                // Only export user-defined named functions, not lambdas.
                //
                // Library mode wants WEAK linkage so user code can override
                // a stdlib symbol with their own definition without a
                // duplicate-symbol link error.  publicDefinitionLinkage(true)
                // returns LinkOnceODRLinkage on macOS/Linux and
                // WeakAnyLinkage on Windows (COFF treats linkonce_odr as a
                // strict ODR contract that's too strict for user override).
                //
                // Hardcoding ExternalLinkage here (the previous non-Windows
                // path) defeated the override; for example
                // tests/features/ultimate_math_stress.esk defining its own
                // vec-scale collided with lib/math/ode.esk's helper
                // vec-scale because both were strong external.
                if (!isLambdaName(pair.first)) {
                    bool has_explicit_linkage = false;
                    for (size_t i = 0; i < num_asts; ++i) {
                        if (asts[i].type == ESHKOL_OP &&
                            asts[i].operation.op == ESHKOL_DEFINE_OP &&
                            asts[i].operation.define_op.is_function &&
                            asts[i].operation.define_op.name &&
                            pair.first == asts[i].operation.define_op.name) {
                            has_explicit_linkage =
                                asts[i].operation.define_op.export_symbol ||
                                asts[i].operation.define_op.is_weak;
                            break;
                        }
                    }
                    if (!has_explicit_linkage) {
                        pair.second->setLinkage(publicDefinitionLinkage(true));
                    }
                } else {
                    pair.second->setLinkage(GlobalValue::InternalLinkage);
                }
            }
        }
        // Also make lambda sexpr globals internal
        for (auto& G : module->globals()) {
            std::string name = G.getName().str();
            if (isLambdaName(name) && name.find("_sexpr") != std::string::npos) {
                G.setLinkage(GlobalValue::InternalLinkage);
            }
        }

        // Resolve tail-transfer forwarders before shared-library or freestanding
        // export wrappers rename top-level definitions to internal ABI symbols.
        finalizeTailTransferThunks();
        finalizeWideVariadicDispatcher();
        emitSharedLibraryExportWrappers(asts, num_asts);
        emitFreestandingScalarExportWrappers(asts, num_asts);
    }

EshkolLLVMCodeGen::SharedLibraryExportAbi EshkolLLVMCodeGen::sharedLibraryExportAbi() const {
        const llvm::Triple triple = getModuleTargetTriple(*module);
        if (!triple.isArch64Bit()) {
            // 16-byte aggregates return via memory on i386/ARM32/wasm32 but
            // their arguments are passed by value on the stack, so neither
            // coercion above models the C ABI.
            return SharedLibraryExportAbi::Unsupported;
        }
        if (triple.isOSWindows() && triple.getArch() == llvm::Triple::x86_64) {
            return SharedLibraryExportAbi::MemorySret;
        }
        switch (triple.getArch()) {
            case llvm::Triple::aarch64:
            case llvm::Triple::aarch64_be:
            case llvm::Triple::x86_64:
            case llvm::Triple::riscv64:   // LP64D: two integer eightbytes -> a0:a1
            case llvm::Triple::ppc64le:   // ELFv2 -> r3:r4 (NOT ELFv1, which is memory)
            case llvm::Triple::loongarch64:
                return SharedLibraryExportAbi::RegisterPair;
            default:
                return SharedLibraryExportAbi::Unsupported;
        }
    }

std::string EshkolLLVMCodeGen::sharedLibraryImplSymbolName(const std::string& name) {
        return name + "__eshkol_internal_abi";
    }

Type* EshkolLLVMCodeGen::freestandingExportScalarType(eshkol::hott::TypeId t, bool allow_void) {
        if (auto shape = machineIntegerShape(t)) {
            return IntegerType::get(*context, shape->bits);
        }
        if (t == eshkol::hott::BuiltinTypes::Pointer) return ptr_type;
        if (allow_void && t == eshkol::hott::BuiltinTypes::Null) return void_type;
        return nullptr;
    }

void EshkolLLVMCodeGen::emitFreestandingScalarExportWrappers(const eshkol_ast_t* asts, size_t num_asts) {
        if (!freestanding_codegen_ || g_repl_mode_enabled) return;

        for (size_t i = 0; i < num_asts; ++i) {
            if (asts[i].type != ESHKOL_OP || asts[i].operation.op != ESHKOL_DEFINE_OP) continue;
            const auto& def = asts[i].operation.define_op;
            if (!def.is_function || !def.export_symbol || !def.name || def.is_variadic) continue;

            const std::string symbol = def.export_name ? def.export_name : def.name;
            Function* impl = module->getFunction(symbol);
            if (!impl || impl->isDeclaration()) continue;
            FunctionType* impl_type = impl->getFunctionType();
            if (impl_type->isVarArg() || impl_type->getReturnType() != tagged_value_type ||
                impl_type->getNumParams() != def.num_params) {
                continue;
            }

            // Every parameter and the return must carry a machine annotation.
            std::vector<Type*> native_params;
            std::vector<eshkol::hott::TypeId> param_hott;
            bool scalar_signature = def.return_type != nullptr;
            for (uint64_t p = 0; scalar_signature && p < def.num_params; ++p) {
                if (!def.param_types || !def.param_types[p]) { scalar_signature = false; break; }
                eshkol::hott::TypeId t = resolveDeclaredHottTypeId(def.param_types[p]);
                Type* native = freestandingExportScalarType(t, false);
                if (!native) { scalar_signature = false; break; }
                native_params.push_back(native);
                param_hott.push_back(t);
            }
            eshkol::hott::TypeId ret_hott = eshkol::hott::BuiltinTypes::Value;
            Type* native_ret = nullptr;
            if (scalar_signature) {
                ret_hott = resolveDeclaredHottTypeId(def.return_type);
                native_ret = freestandingExportScalarType(ret_hott, true);
                scalar_signature = native_ret != nullptr;
            }
            if (!scalar_signature) {
                eshkol_warn("freestanding export '%s' keeps Eshkol's internal calling "
                            "convention; annotate every parameter and the return with a "
                            "machine type (u8..u64, i8..i64, usize, isize, ptr, null) to "
                            "export it with the C ABI",
                            symbol.c_str());
                continue;
            }

            impl->setName(symbol + ".eshkol");
            impl->setLinkage(GlobalValue::InternalLinkage);
            impl->setSection("");

            Function* thunk = Function::Create(
                FunctionType::get(native_ret, native_params, false),
                def.is_weak ? GlobalValue::WeakAnyLinkage : GlobalValue::ExternalLinkage,
                symbol, module.get());
            if (thunk->getName() != symbol) {
                eshkol_error("freestanding export name '%s' is already taken", symbol.c_str());
                thunk->eraseFromParent();
                markFatalCodegenError();
                return;
            }
            if (def.link_section) thunk->setSection(def.link_section);
            if (def.has_alignment) thunk->setAlignment(Align(def.alignment));
            if (def.is_no_return) thunk->addFnAttr(Attribute::NoReturn);
            if (def.is_used) markGlobalValueUsed(thunk);
            thunk->addFnAttr(Attribute::NoUnwind);

            if (def.is_no_alloc) {
                thunk->addFnAttr("eshkol.no-alloc", "true");
                no_alloc_functions_.insert(thunk);
            }
            if (def.is_arch_hal) {
                thunk->addFnAttr("eshkol.arch-hal", "true");
                arch_hal_functions_.insert(thunk);
            }
            if (def.is_fpu_safe) {
                thunk->addFnAttr("eshkol.fpu-safe", "true");
                fpu_safe_functions_.insert(thunk);
            }

            if (def.is_naked) {
                if (def.num_params != 0 || !native_ret->isVoidTy()) {
                    eshkol_error("freestanding :naked export '%s' must take 0 parameters and return null",
                                 symbol.c_str());
                    thunk->eraseFromParent();
                    markFatalCodegenError();
                    return;
                }
                thunk->addFnAttr(Attribute::Naked);
                thunk->addFnAttr(Attribute::NoRedZone);
                thunk->addFnAttr(Attribute::NoImplicitFloat);
                naked_functions_.insert(thunk);
                if (def.is_no_alloc || freestanding_kernel_codegen_) {
                    no_alloc_functions_.insert(thunk);
                }

                IRBuilderBase::InsertPoint saved_point = builder->saveIP();
                DebugLoc saved_loc = builder->getCurrentDebugLocation();
                builder->SetCurrentDebugLocation(DebugLoc());
                builder->SetInsertPoint(BasicBlock::Create(*context, "entry", thunk));

                bool has_asm = false;
                for (BasicBlock& bb : *impl) {
                    for (Instruction& inst : bb) {
                        if (auto* cb = dyn_cast<CallBase>(&inst)) {
                            if (cb->isInlineAsm() && cb->arg_size() == 0 && cb->getType()->isVoidTy()) {
                                builder->CreateCall(cb->getFunctionType(), cb->getCalledOperand());
                                has_asm = true;
                                continue;
                            }
                            eshkol_error(":naked function '%s' may only contain 0-arg void unsafe-asm or target-intrinsic instructions",
                                         symbol.c_str());
                            markFatalCodegenError();
                            builder->restoreIP(saved_point);
                            builder->SetCurrentDebugLocation(saved_loc);
                            return;
                        }
                    }
                }
                if (!has_asm) {
                    eshkol_error(":naked function '%s' must emit at least one unsafe-asm or target-intrinsic instruction",
                                 symbol.c_str());
                    markFatalCodegenError();
                }
                if (def.is_no_return) {
                    builder->CreateUnreachable();
                } else {
                    builder->CreateRetVoid();
                }
                builder->restoreIP(saved_point);
                builder->SetCurrentDebugLocation(saved_loc);
                impl->eraseFromParent();
                continue;
            }

            if (def.is_interrupt) {
                thunk->addFnAttr(Attribute::NoRedZone);
                thunk->addFnAttr(Attribute::NoImplicitFloat);
                thunk->addFnAttr("eshkol.interrupt", "true");
                impl->addFnAttr(Attribute::NoRedZone);
                impl->addFnAttr(Attribute::NoImplicitFloat);
                impl->addFnAttr(Attribute::AlwaysInline);
                interrupt_functions_.insert(thunk);
                no_alloc_functions_.insert(thunk);
                const Triple triple(module->getTargetTriple());
                if (triple.isX86() && native_ret->isVoidTy() &&
                    def.num_params == 1 && native_params[0]->isPointerTy()) {
                    thunk->setCallingConv(CallingConv::X86_INTR);
                    StructType* frame_ty = StructType::get(
                        *context, {int64_type, int64_type, int64_type, int64_type, int64_type});
                    thunk->addParamAttr(0, Attribute::getWithByValType(*context, frame_ty));
                } else if (triple.isRISCV() && native_ret->isVoidTy() && def.num_params == 0) {
                    thunk->addFnAttr("interrupt", "machine");
                }
            }

            IRBuilderBase::InsertPoint saved_point = builder->saveIP();
            DebugLoc saved_loc = builder->getCurrentDebugLocation();
            builder->SetCurrentDebugLocation(DebugLoc());
            builder->SetInsertPoint(BasicBlock::Create(*context, "entry", thunk));

            std::vector<Value*> args;
            for (uint64_t p = 0; p < def.num_params; ++p) {
                Value* raw = thunk->getArg(p);
                Value* bits = raw->getType()->isPointerTy()
                    ? builder->CreatePtrToInt(raw, int64_type)
                    : builder->CreateIntCast(raw, int64_type,
                                             machineIntegerShape(param_hott[p])->is_signed);
                args.push_back(packInt64ToTaggedValue(bits, true));
            }
            Value* result = builder->CreateCall(impl, args);
            if (native_ret->isVoidTy()) {
                builder->CreateRetVoid();
            } else {
                Value* bits = unpackInt64FromTaggedValue(result);
                if (native_ret->isPointerTy()) {
                    builder->CreateRet(builder->CreateIntToPtr(toIntPtr(bits), ptr_type));
                } else {
                    builder->CreateRet(builder->CreateTrunc(bits, native_ret));
                }
            }

            builder->restoreIP(saved_point);
            builder->SetCurrentDebugLocation(saved_loc);
        }
    }

void EshkolLLVMCodeGen::emitSharedLibraryExportWrappers(const eshkol_ast_t* asts, size_t num_asts) {
        if (!shared_library_exports_) return;

        const SharedLibraryExportAbi abi = sharedLibraryExportAbi();
        if (abi == SharedLibraryExportAbi::Unsupported) {
            eshkol_error(
                "--shared-lib cannot export the C ABI for tagged values on "
                "target '%s': a 16-byte aggregate does not travel in two "
                "general-purpose registers there. Build a relocatable object "
                "instead (--shared-lib -c) or target a 64-bit platform.",
                getModuleTargetTriple(*module).str().c_str());
            fatal_codegen_error_ = true;
            return;
        }

        // Collect the export set from the AST so only genuine top-level
        // `(define (f …) …)` functions are wrapped — never lambdas, helper
        // thunks, or runtime declarations.
        std::vector<std::string> export_names;
        std::unordered_set<std::string> seen;
        for (size_t i = 0; i < num_asts; ++i) {
            if (asts[i].type != ESHKOL_OP ||
                asts[i].operation.op != ESHKOL_DEFINE_OP ||
                !asts[i].operation.define_op.is_function ||
                !asts[i].operation.define_op.name) {
                continue;
            }
            std::string name = asts[i].operation.define_op.name;
            if (seen.insert(name).second) {
                export_names.push_back(std::move(name));
            }
        }

        ArrayType* pair_type = ArrayType::get(int64_type, 2);
        const Align tagged_align(8);
        unsigned wrapped = 0;

        for (const std::string& name : export_names) {
            Function* impl = module->getFunction(name);
            if (!impl || impl->isDeclaration() || impl->hasLocalLinkage()) {
                continue;
            }
            FunctionType* impl_type = impl->getFunctionType();
            bool all_tagged = !impl_type->isVarArg() &&
                              impl_type->getReturnType() == tagged_value_type;
            for (Type* param : impl_type->params()) {
                if (param != tagged_value_type) {
                    all_tagged = false;
                    break;
                }
            }
            if (!all_tagged) {
                // A signature of plain scalars already speaks an ABI C can
                // call directly — LLVM's convention for an i64 or a double IS
                // the platform's — so there is nothing to coerce and nothing to
                // say.  But ANY aggregate left in a signature this pass did not
                // wrap (a partially-tagged specialization, a dual number, a
                // varargs export) has the same flatten-per-field problem the
                // pass exists to fix, and the pass does not know its C spelling,
                // so say so rather than export a convention we cannot vouch for.
                bool has_unknown_aggregate =
                    impl_type->getReturnType()->isAggregateType();
                for (Type* param : impl_type->params()) {
                    has_unknown_aggregate |= param->isAggregateType();
                }
                if (has_unknown_aggregate || impl_type->isVarArg()) {
                    eshkol_warn(
                        "--shared-lib: exported function '%s' has a signature "
                        "this compiler cannot map to the platform C ABI; it is "
                        "exported with Eshkol's internal convention and is not "
                        "safe to call from C",
                        name.c_str());
                }
                continue;
            }

            const unsigned arity = impl_type->getNumParams();

            // Move the body to the decorated symbol. Renaming an LLVM Function
            // rewrites the SYMBOL only — every existing use is by pointer, so
            // all in-module Eshkol call sites and every function-as-value
            // closure keep pointing at the real body with the internal
            // convention intact.
            impl->setName(sharedLibraryImplSymbolName(name));

            FunctionType* thunk_type = nullptr;
            if (abi == SharedLibraryExportAbi::RegisterPair) {
                std::vector<Type*> params(arity, pair_type);
                thunk_type = FunctionType::get(pair_type, params, false);
            } else {
                std::vector<Type*> params(arity + 1, ptr_type);
                thunk_type = FunctionType::get(void_type, params, false);
            }

            // The exported name must be a STRONG definition: it is the symbol
            // a host dlsym()s, and a weak one could be preempted by an
            // identically named weak definition elsewhere in the link.
            Function* thunk = Function::Create(thunk_type,
                                               GlobalValue::ExternalLinkage,
                                               name, module.get());
            if (thunk->getName() != name) {
                // Something already owns the exported name; do not silently
                // export a mangled alias.
                eshkol_error("--shared-lib: export name '%s' is already taken "
                             "by another symbol; cannot emit its C ABI thunk",
                             name.c_str());
                thunk->eraseFromParent();
                impl->setName(name);
                fatal_codegen_error_ = true;
                return;
            }
            // The thunk is emitted after the main codegen walk, so it must not
            // disturb the builder's insertion point or debug location.
            BasicBlock* saved_block = builder->GetInsertBlock();
            BasicBlock::iterator saved_point =
                saved_block ? builder->GetInsertPoint() : BasicBlock::iterator();
            DebugLoc saved_loc = builder->getCurrentDebugLocation();
            builder->SetCurrentDebugLocation(DebugLoc());

            BasicBlock* entry = BasicBlock::Create(*context, "entry", thunk);
            builder->SetInsertPoint(entry);

            std::vector<Value*> call_args;
            call_args.reserve(arity);

            if (abi == SharedLibraryExportAbi::RegisterPair) {
                // Inbound: [2 x i64] register pair -> struct, through memory.
                // Clang lowers the C-side coercion exactly this way, so the
                // two agree bit-for-bit including the padding bytes.
                for (unsigned i = 0; i < arity; ++i) {
                    AllocaInst* slot = builder->CreateAlloca(
                        tagged_value_type, nullptr,
                        "export_arg" + std::to_string(i) + "_slot");
                    slot->setAlignment(tagged_align);
                    builder->CreateAlignedStore(thunk->getArg(i), slot,
                                                tagged_align);
                    call_args.push_back(builder->CreateAlignedLoad(
                        tagged_value_type, slot, tagged_align,
                        "export_arg" + std::to_string(i)));
                }
            } else {
                // Windows x64: argument 0 is the sret pointer; each tagged
                // argument arrives as a pointer to the caller's temporary.
                thunk->addParamAttr(0, Attribute::getWithStructRetType(
                                           *context, tagged_value_type));
                thunk->addParamAttr(0, Attribute::NoAlias);
                thunk->addParamAttr(0, Attribute::getWithAlignment(
                                           *context, tagged_align));
                for (unsigned i = 0; i < arity; ++i) {
                    call_args.push_back(builder->CreateAlignedLoad(
                        tagged_value_type, thunk->getArg(i + 1), tagged_align,
                        "export_arg" + std::to_string(i)));
                }
            }

            CallInst* result = builder->CreateCall(impl_type, impl, call_args,
                                                   "export_result");
            result->setCallingConv(impl->getCallingConv());

            if (abi == SharedLibraryExportAbi::RegisterPair) {
                AllocaInst* ret_slot = builder->CreateAlloca(
                    tagged_value_type, nullptr, "export_ret_slot");
                ret_slot->setAlignment(tagged_align);
                builder->CreateAlignedStore(result, ret_slot, tagged_align);
                builder->CreateRet(builder->CreateAlignedLoad(
                    pair_type, ret_slot, tagged_align, "export_ret_pair"));
            } else {
                builder->CreateAlignedStore(result, thunk->getArg(0),
                                            tagged_align);
                builder->CreateRetVoid();
            }

            if (saved_block) {
                builder->SetInsertPoint(saved_block, saved_point);
            } else {
                builder->ClearInsertionPoint();
            }
            builder->SetCurrentDebugLocation(saved_loc);

            // The body keeps whatever linkage finalizeLibrarySymbols chose for
            // it (linkonce_odr / weak, so a user definition can still override
            // a stdlib one); the thunk owns the strong exported name.
            //
            // Pin the body's symbol. The thunk is its only caller, so once the
            // inliner folds the body in, a discardable linkonce_odr definition
            // with no remaining references is exactly what GlobalDCE deletes --
            // and `<name>__eshkol_internal_abi` is a documented entry point
            // (tooling, debuggers, and the ABI test's negative control all name
            // it). `llvm.used` keeps the symbol without blocking the inlining.
            markGlobalValueUsed(impl);
            wrapped++;
        }

        eshkol_info("Shared-library exports: wrapped %u function(s) in the "
                    "platform C ABI (%s)",
                    wrapped,
                    abi == SharedLibraryExportAbi::RegisterPair
                        ? "register pair"
                        : "sret/by-pointer");
    }

void EshkolLLVMCodeGen::markFreestandingNoUnwind() {
        if (!freestanding_codegen_) return;
        for (Function& function : *module) {
            if (function.isDeclaration()) continue;
            function.addFnAttr(Attribute::NoUnwind);
            if (freestanding_kernel_codegen_) {
                function.addFnAttr(Attribute::NoRedZone);
                function.addFnAttr(Attribute::NoImplicitFloat);
            }
        }
    }

void EshkolLLVMCodeGen::verifyFreestandingKernelSafety() {
        if (!freestanding_codegen_ && no_alloc_functions_.empty() && interrupt_functions_.empty()) {
            return;
        }

        auto isForbiddenOalrOrHostedAllocator = [](StringRef name) -> bool {
            return name == "eshkol_os_alloc_pages" ||
                   name == "eshkol_os_free_pages" ||
                   name == "eshkol_os_install_page_hooks" ||
                   name.starts_with("eshkol_os_oalr_") ||
                   name.starts_with("arena_") ||
                   name.starts_with("region_") ||
                   name.starts_with("eshkol_region_") ||
                   name == "malloc" || name == "calloc" ||
                   name == "realloc" || name == "free";
        };

        auto isAllowedNoAllocExternal = [&](const Function* callee) -> bool {
            if (!callee) return false;
            const StringRef name = callee->getName();
            if (isForbiddenOalrOrHostedAllocator(name)) return false;
            if (no_alloc_functions_.count(const_cast<Function*>(callee))) return true;
            if (callee->hasFnAttribute("eshkol.no-alloc")) return true;
            if (name.starts_with("llvm.")) return true;
            if (name.starts_with("eshkol_board_")) return true;
            if (name == "memcpy" || name == "memmove" || name == "memset" || name == "memcmp") {
                return true;
            }
            return false;
        };

        auto isFloatingPointInstruction = [](const Instruction& inst) -> bool {
            switch (inst.getOpcode()) {
                case Instruction::FAdd:
                case Instruction::FSub:
                case Instruction::FMul:
                case Instruction::FDiv:
                case Instruction::FRem:
                case Instruction::FNeg:
                case Instruction::FCmp:
                case Instruction::SIToFP:
                case Instruction::UIToFP:
                case Instruction::FPToSI:
                case Instruction::FPToUI:
                case Instruction::FPExt:
                case Instruction::FPTrunc:
                    return true;
                default:
                    return inst.getType() && inst.getType()->isFPOrFPVectorTy();
            }
        };

        for (Function& function : *module) {
            if (function.isDeclaration()) continue;
            const bool is_isr = interrupt_functions_.count(&function) != 0;
            const bool is_no_alloc = freestanding_kernel_codegen_ || is_isr ||
                                     no_alloc_functions_.count(&function) != 0;
            if (!is_no_alloc) continue;

            const bool is_fpu_safe = fpu_safe_functions_.count(&function) != 0;
            const bool require_no_fpu = (freestanding_kernel_codegen_ || is_isr) && !is_fpu_safe;
            const bool is_hal = arch_hal_functions_.count(&function) != 0;
            const std::string fn_name = function.getName().str();

            for (BasicBlock& bb : function) {
                for (Instruction& inst : bb) {
                    if (require_no_fpu && isFloatingPointInstruction(inst)) {
                        eshkol_error("kernel/interrupt function '%s' uses floating-point operation '%s' without :fpu-safe",
                                     fn_name.c_str(), inst.getOpcodeName());
                        markFatalCodegenError();
                    }

                    auto* cb = dyn_cast<CallBase>(&inst);
                    if (!cb) continue;
                    if (cb->isInlineAsm()) continue;

                    Function* callee = cb->getCalledFunction();
                    if (!callee) {
                        if (!is_hal) {
                            eshkol_error("NoAlloc/interrupt function '%s' performs unverified indirect call (only permitted in :arch-hal)",
                                         fn_name.c_str());
                            markFatalCodegenError();
                        }
                        continue;
                    }

                    if (callee->getName().starts_with("llvm.")) {
                        if (require_no_fpu) {
                            bool touches_fp = callee->getReturnType()->isFPOrFPVectorTy();
                            for (const Value* arg : cb->args()) {
                                if (arg->getType()->isFPOrFPVectorTy()) touches_fp = true;
                            }
                            if (touches_fp) {
                                eshkol_error("kernel/interrupt function '%s' calls floating-point intrinsic '%s' without :fpu-safe",
                                             fn_name.c_str(), callee->getName().str().c_str());
                                markFatalCodegenError();
                            }
                        }
                        continue;
                    }

                    if (callee->isDeclaration()) {
                        if (isForbiddenOalrOrHostedAllocator(callee->getName())) {
                            eshkol_error("NoAlloc/interrupt function '%s' calls forbidden allocating or unverified external symbol '%s' (OALR/page-allocator absolute region isolation)",
                                         fn_name.c_str(), callee->getName().str().c_str());
                            markFatalCodegenError();
                            continue;
                        }
                        if (!isAllowedNoAllocExternal(callee)) {
                            eshkol_error("NoAlloc/interrupt function '%s' calls forbidden allocating or unverified external symbol '%s'",
                                         fn_name.c_str(), callee->getName().str().c_str());
                            markFatalCodegenError();
                        }
                        continue;
                    }

                    const bool callee_no_alloc =
                        freestanding_kernel_codegen_ ||
                        no_alloc_functions_.count(callee) != 0 ||
                        interrupt_functions_.count(callee) != 0;
                    if (!callee_no_alloc) {
                        eshkol_error("NoAlloc/interrupt function '%s' calls non-NoAlloc function '%s'",
                                     fn_name.c_str(), callee->getName().str().c_str());
                        markFatalCodegenError();
                    }
                    if (is_isr && !is_fpu_safe && fpu_safe_functions_.count(callee) != 0) {
                        eshkol_error("interrupt function '%s' calls :fpu-safe function '%s' without :fpu-safe",
                                     fn_name.c_str(), callee->getName().str().c_str());
                        markFatalCodegenError();
                    }
                }
            }
        }
    }

void EshkolLLVMCodeGen::pruneUnusedFreestandingDeclarations() {
        if (!freestanding_codegen_) return;

        unsigned removed_functions = 0;
        unsigned removed_globals = 0;
        bool changed = true;
        while (changed) {
            changed = false;

            std::vector<Function*> functions_to_remove;
            for (Function& function : *module) {
                if (function.getName().starts_with("llvm.")) continue;
                if (!function.use_empty()) continue;
                if (function.isDeclaration() || function.hasLocalLinkage()) {
                    functions_to_remove.push_back(&function);
                }
            }
            for (Function* function : functions_to_remove) {
                function->eraseFromParent();
                removed_functions++;
                changed = true;
            }

            std::vector<GlobalVariable*> globals_to_remove;
            for (GlobalVariable& global : module->globals()) {
                if (global.getName().starts_with("llvm.")) continue;
                if (!global.use_empty()) continue;
                if (global.isDeclaration() || global.hasLocalLinkage()) {
                    globals_to_remove.push_back(&global);
                }
            }
            for (GlobalVariable* global : globals_to_remove) {
                global->eraseFromParent();
                removed_globals++;
                changed = true;
            }
        }

        if (removed_functions || removed_globals) {
            eshkol_debug("Freestanding cleanup removed %u unused functions and %u unused globals",
                         removed_functions, removed_globals);
        }
    }

void EshkolLLVMCodeGen::emitStackGuardCheck() {
        if (freestanding_codegen_ || module->getTargetTriple().isWasm()) {
            return;
        }
        Function* guard_func = module->getFunction("eshkol_stack_guard_check");
        if (!guard_func) {
            FunctionType* guard_type = FunctionType::get(void_type, false);
            guard_func = Function::Create(guard_type, Function::ExternalLinkage,
                "eshkol_stack_guard_check", module.get());
        }
        builder->CreateCall(guard_func);
    }

void EshkolLLVMCodeGen::emitRuntimeShutdownBeforeMainReturn() {
        if (g_repl_mode_enabled || module->getTargetTriple().isWasm()) {
            return;
        }
        FunctionType* runtime_shutdown_type = FunctionType::get(
            void_type, {builder->getInt32Ty()}, false);
        Function* runtime_shutdown_func = module->getFunction("eshkol_runtime_shutdown");
        if (!runtime_shutdown_func) {
            runtime_shutdown_func = Function::Create(
                runtime_shutdown_type, Function::ExternalLinkage,
                "eshkol_runtime_shutdown", module.get());
        }
        // ESHKOL_SHUTDOWN_NONE == 0 (inc/eshkol/core/runtime.h): this is the
        // program's own normal-completion exit, not an error/timeout/signal
        // path (eshkol_runtime_shutdown() is idempotent, so a SIGTERM/SIGINT
        // shutdown that already ran via FFI before main() returns is a
        // harmless no-op here).
        builder->CreateCall(runtime_shutdown_func,
            {ConstantInt::get(builder->getInt32Ty(), 0)});
    }

void EshkolLLVMCodeGen::createMainWrapper() {
        auto emitWasmAbiCheck = [this]() {
            llvm::Function* check = mem ? mem->getWasmAbiCheck() : nullptr;
            if (!check) return;
            llvm::IntegerType* i32 = types->getInt32Type();
            const uint64_t pointer_width =
                types->getIntPtrType()->getIntegerBitWidth() / 8;
            const uint64_t geometry[] = {
                ESHKOL_OBJECT_ABI_VERSION,
                pointer_width,
                ESHKOL_OBJECT_ABI_HEADER_SIZE,
                ESHKOL_OBJECT_ABI_HEADER_ALIGN,
                ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN,
                ESHKOL_OBJECT_ABI_SUBTYPE_OFF,
                ESHKOL_OBJECT_ABI_FLAGS_OFF,
                ESHKOL_OBJECT_ABI_REFCOUNT_OFF,
                ESHKOL_OBJECT_ABI_SIZE_OFF,
                ESHKOL_OBJECT_ABI_LAYOUT_ID_OFF,
                ESHKOL_OBJECT_ABI_OBJECT_ID_OFF,
                ESHKOL_OBJECT_ABI_HOME_OFF,
                ESHKOL_OBJECT_ABI_AUX_OFF,
                sizeof(eshkol_tagged_value_t),
                alignof(eshkol_tagged_value_t),
                offsetof(eshkol_tagged_value_t, type),
                offsetof(eshkol_tagged_value_t, flags),
                offsetof(eshkol_tagged_value_t, reserved),
                offsetof(eshkol_tagged_value_t, data),
                4
            };
            std::vector<Value*> args;
            args.reserve(sizeof(geometry) / sizeof(geometry[0]));
            for (uint64_t value : geometry) {
                args.push_back(ConstantInt::get(i32, value));
            }
            builder->CreateCall(check, args);
            // Separate extension: old objects retain the 20-field object guard.
            // These values describe the target's pointer width, not the host's.
            const uint64_t numeric_geometry[] = {
                sizeof(eshkol_bignum_t), offsetof(eshkol_bignum_t, sign),
                offsetof(eshkol_bignum_t, num_limbs), sizeof(eshkol_bignum_t),
                24 + 2 * pointer_width,
                offsetof(eshkol_rational_t, numerator),
                offsetof(eshkol_rational_t, denominator),
                offsetof(eshkol_rational_t, is_big),
                offsetof(eshkol_rational_t, reserved),
                offsetof(eshkol_rational_t, big_num), 24 + pointer_width
            };
            std::vector<llvm::Type*> numeric_types(11, i32);
            auto numeric_check = module->getOrInsertFunction(
                "eshkol_wasm_numeric_abi_check",
                FunctionType::get(types->getVoidType(), numeric_types, false));
            args.clear();
            for (uint64_t value : numeric_geometry)
                args.push_back(ConstantInt::get(i32, value));
            builder->CreateCall(numeric_check, args);
        };

        // Check if main function exists
        Function* main_func = function_table["main"];
        if (main_func) {
            // Rename the Scheme main function first to avoid name conflict
            main_func->setName("scheme_main");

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

            // DWARF DEBUG INFO: Attach DISubprogram to main function
            if (emit_debug_info_ && di_builder_ && di_file_) {
                SmallVector<Metadata*, 4> main_di_params;
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(nullptr); // char** as unspecified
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
            emitWasmAbiCheck();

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

            if (!g_repl_mode_enabled) {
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

            // OPTION 3: Generate S-expressions for all lambdas BEFORE any code runs
            // This ensures S-expressions are available when lambdas are displayed
            if (!pending_lambda_sexprs.empty()) {
                // Start at entry block, initialize arena
                builder->SetInsertPoint(main_entry);

                // REPL MODE FIX: Use shared arena instead of creating new one
                Value* arena_ptr;
                if (g_repl_mode_enabled) {
                    // Load the shared arena pointer from external symbol (single load)
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        "__repl_shared_arena"
                    );
                    arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                    eshkol_debug("Loaded shared REPL arena");
                } else {
                    // Normal mode: use the runtime-owned thread-safe global arena.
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
                    eshkol_debug("Loaded thread-safe global arena in main wrapper");
                }

                // Initialize lambda registry for homoiconic display
                builder->CreateCall(eshkol_lambda_registry_init_func);
                eshkol_debug("Initialized lambda registry for homoiconic display");

                emitPendingLambdaRegistrations(arena_ptr);

                // CRITICAL: Create S-expression aliases for variable-bound lambdas
                // Scan symbol_table for lambda function references (var_func) and create var_sexpr aliases
                eshkol_debug("Checking for S-expression aliases, global_symbol_table has %zu entries",
                            global_symbol_table.size());
                for (const auto& entry : global_symbol_table) {
                    if (entry.first.length() > 5 &&
                        entry.first.substr(entry.first.length() - 5) == "_func") {
                        eshkol_debug("  Found _func entry: %s, value=%p, isFunction=%d",
                                    entry.first.c_str(), (void*)entry.second,
                                    entry.second ? isa<Function>(entry.second) : 0);
                    }
                    if (entry.first.length() > 5 &&
                        entry.first.substr(entry.first.length() - 5) == "_func" &&
                        entry.second && isa<Function>(entry.second)) {

                        Function* func = cast<Function>(entry.second);
                        std::string func_name = func->getName().str();

                        // Extract variable name from "varname_func"
                        std::string var_name = entry.first.substr(0, entry.first.length() - 5);

                        // Look for lambda S-expression: lambda_N_sexpr
                        std::string lambda_sexpr_key = func_name + "_sexpr";
                        eshkol_debug("  Looking for %s in global_symbol_table", lambda_sexpr_key.c_str());
                        auto lambda_sexpr_it = global_symbol_table.find(lambda_sexpr_key);
                        
                        if (lambda_sexpr_it != global_symbol_table.end()) {
                            // Create or get alias global variable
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

                            // CRITICAL: Initialize alias with lambda S-expression value AT RUNTIME
                            Value* lambda_sexpr_val = builder->CreateLoad(int64_type,
                                                                          lambda_sexpr_it->second);
                            builder->CreateStore(lambda_sexpr_val, var_sexpr_global);
                            
                            global_symbol_table[var_sexpr_key] = var_sexpr_global;
                            eshkol_debug("Initialized S-expression alias: %s = value from %s",
                                        var_sexpr_key.c_str(), lambda_sexpr_key.c_str());
                        }
                    }
                }
            } else {
                // No lambdas - just initialize arena at entry
                builder->SetInsertPoint(main_entry);

                // REPL MODE FIX: Use shared arena instead of creating new one
                Value* arena_ptr;
                if (g_repl_mode_enabled) {
                    // Load the shared arena pointer from external symbol (single load)
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        "__repl_shared_arena"
                    );
                    arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                    eshkol_debug("Loaded shared REPL arena (no lambdas case)");
                } else {
                    // Normal mode: use the runtime-owned thread-safe global arena.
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
                    eshkol_debug("Loaded thread-safe global arena in main wrapper");
                }

                // Initialize lambda registry for homoiconic display
                builder->CreateCall(eshkol_lambda_registry_init_func);
                eshkol_debug("Initialized lambda registry (no lambdas case)");
            }

            // Call scheme_main
            Value* result = builder->CreateCall(main_func);
            
            // CRITICAL FIX: scheme_main returns tagged_value, need to unpack to int64 first
            Value* result_int64 = unpackInt64FromTaggedValue(result);

            // The runtime owns the global arena returned by get_global_arena().
            // Do not destroy it here: workers and runtime helpers may share it,
            // and process/runtime teardown owns its lifetime.
            if (!g_repl_mode_enabled) {
                eshkol_debug("Skipped runtime-owned global arena cleanup before main return");
            } else {
                eshkol_debug("Skipped arena cleanup in REPL mode to preserve s-expressions");
            }

            // ESH-0216: pair eshkol_runtime_init() with a matching
            // eshkol_runtime_shutdown() before main returns.
            emitRuntimeShutdownBeforeMainReturn();

            // Convert result to int32 and return
            Value* int32_result = builder->CreateTrunc(result_int64, int32_type);
            builder->CreateRet(int32_result);

            function_table["main"] = c_main;
        } else {
            eshkol_debug("No main function found, creating main for top-level expressions");
            // Create main function for top-level expressions with argc, argv
            std::vector<Type*> main_args = {int32_type, PointerType::getUnqual(*context)};
            FunctionType* main_type = FunctionType::get(int32_type, main_args, false);
            main_func = Function::Create(main_type, Function::ExternalLinkage, "main", module.get());

            // Name the arguments
            auto arg_it = main_func->arg_begin();
            Value* argc_val = arg_it++;
            argc_val->setName("argc");
            Value* argv_val = arg_it;
            argv_val->setName("argv");

            // DWARF DEBUG INFO: Attach DISubprogram to top-level main function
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
                main_func->setSubprogram(main_sp);
            }

            main_entry = BasicBlock::Create(*context, "entry", main_func);
            // Don't set terminator yet - we'll add expressions and then terminate

            function_table["main"] = main_func;

            // REPL MODE FIX: Use shared arena instead of creating new one
            builder->SetInsertPoint(main_entry);
            emitWasmAbiCheck();

            // DWARF DEBUG INFO: Set default debug location for top-level main
            if (emit_debug_info_ && main_func->getSubprogram()) {
                builder->SetCurrentDebugLocation(
                    DILocation::get(*context, 1, 0, main_func->getSubprogram()));
            }

            // Initialize stack size for deep recursion support (before any user code)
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

            if (!g_repl_mode_enabled) {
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
            Value* arena_ptr;
            if (g_repl_mode_enabled) {
                // Load the shared arena pointer from external symbol (single load)
                GlobalVariable* shared_arena_ref = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,  // not constant
                    GlobalValue::ExternalLinkage,
                    nullptr,  // no initializer (external)
                    "__repl_shared_arena"
                );
                arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                eshkol_debug("Loaded shared REPL arena (top-level expressions case)");
            } else {
                // Normal mode: use the runtime-owned thread-safe global arena.
                arena_ptr = builder->CreateCall(getGlobalArenaFunc(), {});

                // Also store in __repl_shared_arena for runtime functions
                GlobalVariable* shared_arena_ref2 = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__repl_shared_arena"
                );
                builder->CreateStore(arena_ptr, shared_arena_ref2);
                eshkol_debug("Loaded thread-safe global arena in main (top-level expressions case)");
            }

            // Initialize lambda registry for homoiconic display
            builder->CreateCall(eshkol_lambda_registry_init_func);
            eshkol_debug("Initialized lambda registry (top-level expressions case)");

            // Call library init function if program uses stdlib (linked with stdlib.o)
            // This registers library functions in the lambda registry for homoiconic display
            if (g_uses_stdlib) {
                // Declare and call __eshkol_lib_init__ - will be linked from stdlib.o
                Function* lib_init_func = module->getFunction("__eshkol_lib_init__");
                if (!lib_init_func) {
                    std::vector<Type*> lib_init_args = { PointerType::getUnqual(*context) };
                    FunctionType* lib_init_type = FunctionType::get(void_type, lib_init_args, false);
                    lib_init_func = Function::Create(lib_init_type, Function::ExternalLinkage,
                                                     "__eshkol_lib_init__", module.get());
                }
                Value* arena_for_lib = getArenaPtr();
                builder->CreateCall(lib_init_func, {arena_for_lib});
                eshkol_debug("Called library init function for stdlib");
            }

            emitPendingLambdaRegistrations(arena_ptr);
            main_entry = builder->GetInsertBlock();
        }
    }

void EshkolLLVMCodeGen::initializeArena() {
        // DEPRECATED: Arena initialization is now handled globally in createMainWrapper()
        // This function is kept for compatibility but does nothing
        // All functions now share the global arena automatically
        if (!global_arena) {
            eshkol_error("initializeArena() called but global_arena is null — "
                         "createMainWrapper() must be called first to initialize the arena");
            return;
        }
        eshkol_debug("initializeArena() called but using global arena (no-op)");
    }

Value* EshkolLLVMCodeGen::getArenaPtr() {
        // OALR Phase A (ADR-0001): route the current-allocation-arena read through
        // the eshkol_current_arena() accessor instead of loading the shared
        // __global_arena global directly. This makes allocation routing a
        // thread-local memory-context property: `with-region` redirects the
        // calling thread's allocation domain rather than writing a process-shared
        // slot. The accessor still defers to __global_arena while a work-stealing
        // construct is active, so this is in exact agreement with the #217
        // parallel-scope guard and with any allocation site still reading
        // __global_arena directly (both resolve to the same arena in every
        // context). The global_arena GlobalVariable is retained as the base /
        // immortal current-arena slot (still written at program/library init and
        // still read by not-yet-migrated backend modules).
        if (!global_arena) {
            eshkol_error("Global arena not initialized!");
            return nullptr;
        }
        FunctionCallee current_arena_fn = module->getOrInsertFunction(
            "eshkol_current_arena",
            FunctionType::get(PointerType::getUnqual(*context), {}, false));
        Value* current_arena = builder->CreateCall(current_arena_fn, {}, "cur_arena");
        FunctionCallee home_arena_fn = module->getOrInsertFunction(
            "eshkol_ad_home_arena",
            FunctionType::get(PointerType::getUnqual(*context),
                              {PointerType::getUnqual(*context)}, false));
        return builder->CreateCall(home_arena_fn, {current_arena}, "ad_home_arena");
    }

TypedValue EshkolLLVMCodeGen::promoteInt64ToDouble(const TypedValue& int64_val) {
        if (!int64_val.isInt64()) return int64_val;
        
        Value* double_val = builder->CreateSIToFP(int64_val.llvm_value, double_type);
        return TypedValue(double_val, ESHKOL_VALUE_DOUBLE, false); // Promoted values are inexact
    }

std::pair<TypedValue, TypedValue> EshkolLLVMCodeGen::promoteToCommonType(const TypedValue& left, const TypedValue& right) {
        // Handle NULL types - treat as int64(0)
        if (left.isNull() && right.isNull()) {
            TypedValue zero_left(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            TypedValue zero_right(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {zero_left, zero_right};
        }
        if (left.isNull()) {
            TypedValue zero_left(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {zero_left, right};
        }
        if (right.isNull()) {
            TypedValue zero_right(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {left, zero_right};
        }
        
        // Both int64: no promotion needed
        if (left.isInt64() && right.isInt64()) {
            return {left, right};
        }
        
        // Both double: no promotion needed
        if (left.isDouble() && right.isDouble()) {
            return {left, right};
        }
        
        // Mixed types: promote to double
        if (left.isInt64() && right.isDouble()) {
            return {promoteInt64ToDouble(left), right};
        }
        
        if (left.isDouble() && right.isInt64()) {
            return {left, promoteInt64ToDouble(right)};
        }
        
        // Error case: unsupported type combination
        eshkol_error("Unsupported type combination in arithmetic: %d and %d", left.type, right.type);
        return {left, right};
    }

eshkol::hott::TypeId EshkolLLVMCodeGen::inferredHottType(const eshkol_ast_t* ast) const {
        if (ast && ast->inferred_hott_type != 0) {
            return eshkol::hott::TypeId::unpack(ast->inferred_hott_type);
        }
        return eshkol::hott::BuiltinTypes::Value;
    }

eshkol::hott::TypeId EshkolLLVMCodeGen::inferredElementTypeOf(const eshkol_ast_t* coll_ast) const {
        if (coll_ast && coll_ast->type == ESHKOL_OP &&
            coll_ast->operation.op == ESHKOL_CALL_OP &&
            coll_ast->operation.call_op.func &&
            coll_ast->operation.call_op.func->type == ESHKOL_VAR &&
            coll_ast->operation.call_op.func->variable.id) {
            std::string fn = coll_ast->operation.call_op.func->variable.id;
            if (fn == "list" || fn == "vector" || fn == "cons") {
                uint64_t n = coll_ast->operation.call_op.num_vars;
                uint64_t take = (fn == "cons" && n > 0) ? 1 : n;
                std::vector<eshkol::hott::TypeId> element_types;
                for (uint64_t i = 0; i < take; i++) {
                    element_types.push_back(
                        inferredHottType(&coll_ast->operation.call_op.variables[i]));
                }
                if (!element_types.empty()) {
                    return ctx_->hottTypes().inferListElementType(element_types);
                }
            }
        }
        return eshkol::hott::BuiltinTypes::Value;
    }

TypedValue EshkolLLVMCodeGen::codegenTypedAST(const eshkol_ast_t* ast) {
        return codegenTypedASTTask(ast).run();
    }

ContinuationTask<TypedValue> EshkolLLVMCodeGen::codegenTypedASTTask(const eshkol_ast_t* ast) {
        if (!ast || codegen_depth_exceeded_) co_return TypedValue();

        const bool new_depth_level = (ast != codegen_depth_ast_);
        const size_t pass_depth_budget = eshkol_reader_max_pass_depth();
        if (new_depth_level && pass_depth_budget != 0 &&
            codegen_ast_depth_ >= pass_depth_budget) {
            codegen_depth_exceeded_ = true;
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        pass_depth_budget, message, sizeof(message));
            eshkol_error("expression nesting too deep: %s", message);
            markFatalCodegenError();
            co_return TypedValue();
        }
        struct ScopedTypedDepth {
            size_t& depth;
            const eshkol_ast_t*& current;
            const eshkol_ast_t* prev;
            bool counted;
            ScopedTypedDepth(size_t& d, const eshkol_ast_t*& c, const eshkol_ast_t* n, bool b)
                : depth(d), current(c), prev(c), counted(b) {
                if (counted) ++depth;
                current = n;
            }
            ~ScopedTypedDepth() {
                current = prev;
                if (counted) --depth;
            }
        } typed_depth_guard(codegen_ast_depth_, codegen_depth_ast_, ast, new_depth_level);
        
        switch (ast->type) {
            case ESHKOL_INT64:
                co_return TypedValue(
                    ConstantInt::get(int64_type, ast->int64_val),
                    ESHKOL_VALUE_INT64,
                    eshkol::hott::BuiltinTypes::Int64,  // HoTT type
                    true  // Integer literals are exact
                );

            case ESHKOL_DOUBLE:
                co_return TypedValue(
                    ConstantFP::get(double_type, ast->double_val),
                    ESHKOL_VALUE_DOUBLE,
                    eshkol::hott::BuiltinTypes::Float64,  // HoTT type
                    false  // Double literals are inexact
                );

            case ESHKOL_CHAR:
                co_return TypedValue(
                    ConstantInt::get(int64_type, ast->int64_val),
                    ESHKOL_VALUE_CHAR,
                    eshkol::hott::BuiltinTypes::Char,  // HoTT type
                    true  // Character literals are exact
                );

            case ESHKOL_BOOL:
                // Boolean literals #t and #f - return as i1 boolean with ESHKOL_VALUE_BOOL type
                // The i1 value will be extended to int64 when packed into a tagged_value
                co_return TypedValue(
                    ast->int64_val ? ConstantInt::getTrue(*context) : ConstantInt::getFalse(*context),
                    ESHKOL_VALUE_BOOL,
                    eshkol::hott::BuiltinTypes::Boolean,  // HoTT type
                    true  // Boolean literals are exact
                );

            case ESHKOL_OP: {
                // OALR FIX: Handle ownership operations by propagating type from inner expression
                if (ast->operation.op == ESHKOL_OWNED_OP && ast->operation.owned_op.value) {
                    // Evaluate once through the typed route, then apply the
                    // ownership effect to that already evaluated value.
                    TypedValue inner = (co_await codegenTypedASTTask(ast->operation.owned_op.value));
                    if (!inner.llvm_value) co_return TypedValue();
                    Value* tagged = typedValueToTaggedValue(inner);
                    Value* val = codegenOwnedValue(tagged);
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner.type, inner.hott_type,
                                         inner.is_exact);
                }
                if (ast->operation.op == ESHKOL_MOVE_OP && ast->operation.move_op.value) {
                    // (move expr) - keep the variable binding side effects while
                    // applying the wrapper to the typed value evaluated once.
                    const eshkol_ast_t* inner = ast->operation.move_op.value;

                    // For variables, check if they're stored in a tagged_value GlobalVariable
                    if (inner->type == ESHKOL_VAR && inner->variable.id) {
                        std::string var_name = inner->variable.id;
                        // The binding the name denotes here: the local scope
                        // first, then the module scope. Each table is searched
                        // with its own iterator and compared against its own
                        // end(); a name bound in neither yields no storage and
                        // takes the general route below, where the variable
                        // reference itself is resolved or reported.
                        Value* var_ptr = nullptr;
                        if (auto local_it = symbol_table.find(var_name);
                            local_it != symbol_table.end()) {
                            var_ptr = local_it->second;
                        } else if (auto global_it = global_symbol_table.find(var_name);
                                   global_it != global_symbol_table.end()) {
                            var_ptr = global_it->second;
                        }
                        if (var_ptr) {
                            if (GlobalVariable* gv = dyn_cast<GlobalVariable>(var_ptr)) {
                                // If stored as tagged_value, load it and return with preserved type
                                if (gv->getValueType() == tagged_value_type) {
                                    TypedValue inner_typed = (co_await codegenTypedASTTask(inner));
                                    if (!inner_typed.llvm_value) co_return TypedValue();
                                    Value* val = codegenMoveValue(&ast->operation,
                                        typedValueToTaggedValue(inner_typed));
                                    if (!val) co_return TypedValue();
                                    // Return the tagged_value directly - type info is inside
                                    // Use CONS_PTR so codegenVariableDefinition stores properly
                                    co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR, true);
                                }
                            }
                        }
                    }

                    // For other variables and expressions, preserve inferred
                    // type/exactness while applying move to one evaluation.
                    TypedValue inner_typed = (co_await codegenTypedASTTask(inner));
                    if (!inner_typed.llvm_value) co_return TypedValue();
                    Value* val = codegenMoveValue(&ast->operation,
                        typedValueToTaggedValue(inner_typed));
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner_typed.type,
                                         inner_typed.hott_type,
                                         inner_typed.is_exact);
                }
                if (ast->operation.op == ESHKOL_BORROW_OP && ast->operation.borrow_op.body) {
                    // (borrow val body...) - type is from last body expression
                    Value* val = (co_await codegenASTTask(ast));
                    if (!val) co_return TypedValue();
                    // Detect type from result
                    co_return detectValueType(val);
                }
                if (ast->operation.op == ESHKOL_SHARED_OP && ast->operation.shared_op.value) {
                    emitLanguageCoverage(ast);
                    // Evaluate once and apply shared ownership to that value.
                    TypedValue inner = (co_await codegenTypedASTTask(ast->operation.shared_op.value));
                    if (!inner.llvm_value) co_return TypedValue();
                    Value* val = codegenSharedValue(
                        typedValueToTaggedValue(inner));
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner.type, inner.hott_type,
                                         inner.is_exact);
                }

                // GRADIENT FIX: Handle LAMBDA_OP specially to preserve CLOSURE_PTR type
                // This is critical for (define f (lambda ...)) inside functions to work with gradient
                if (ast->operation.op == ESHKOL_LAMBDA_OP) {
                    Value* val = (co_await codegenASTTask(ast));
                    if (!val) co_return TypedValue();
                    // Lambda returns a closure (even with 0 captures for S-expression support)
                    co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                }

                // Check if this is an operation that returns a typed pointer
                if (ast->operation.op == ESHKOL_CALL_OP && ast->operation.call_op.func &&
                    ast->operation.call_op.func->type == ESHKOL_VAR && ast->operation.call_op.func->variable.id) {
                    std::string func_name = ast->operation.call_op.func->variable.id;

                    // Freestanding machine-integer operators keep their
                    // width and signedness as the result's HoTT type.
                    if (const char* machine_op = freestandingMachineIntegerCall(func_name)) {
                        co_return (co_await codegenMachineIntegerOpTask(
                            &ast->operation, machine_op, func_name.c_str()));
                    }

                    // HoTT TYPE TRACKING: Look up return type for builtin functions
                    eshkol::hott::TypeId return_hott_type = eshkol::hott::BuiltinTypes::Value;
                    auto return_type_it = function_return_types.find(func_name);
                    if (return_type_it != function_return_types.end()) {
                        return_hott_type = return_type_it->second;
                    }

                    // Operations that return cons pointers (or null for empty list)
                    // HoTT PARAMETERIZED TYPES: Track element types for List<T>
                    if (func_name == "list") {
                        // Infer element type from list arguments.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed types, do NOT
                        // re-generate operands here (codegenAST below builds them once).
                        std::vector<eshkol::hott::TypeId> element_types;
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            element_types.push_back(
                                inferredHottType(&ast->operation.call_op.variables[i]));
                        }
                        eshkol::hott::TypeId elem_type = ctx_->hottTypes().inferListElementType(element_types);
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "cons") {
                        // For cons, first arg determines element type.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed type, do NOT
                        // re-generate the operand here (codegenAST below builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredHottType(&ast->operation.call_op.variables[0]);
                        }
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "cdr") {
                        // Preserve element type from the input list.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the list operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "car") {
                        // car returns the element type from the list.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the list operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        // Return the element type (could be any type)
                        // For unknown element type, default to tagged_value type
                        eshkol_value_type_t runtime_type = static_cast<eshkol_value_type_t>(ctx_->hottTypes().toRuntimeType(elem_type));
                        co_return TypedValue(val, runtime_type, elem_type, true);
                    }

                    // Operations that return scheme vector pointers
                    // HoTT PARAMETERIZED TYPES: Track element types for Vector<T>
                    if (func_name == "vector") {
                        // Infer element type from vector arguments.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed types, do NOT
                        // re-generate operands here (codegenAST below builds them once).
                        std::vector<eshkol::hott::TypeId> element_types;
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            element_types.push_back(
                                inferredHottType(&ast->operation.call_op.variables[i]));
                        }
                        eshkol::hott::TypeId elem_type = ctx_->hottTypes().inferListElementType(element_types);
                        auto vec_type = ctx_->hottTypes().makeVectorType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Vector, vec_type, true);
                    }

                    if (func_name == "make-vector") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Vector, true);
                    }

                    if (func_name == "vector-ref") {
                        // vector-ref returns the element type from the vector.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the vector operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        eshkol_value_type_t runtime_type = static_cast<eshkol_value_type_t>(ctx_->hottTypes().toRuntimeType(elem_type));
                        co_return TypedValue(val, runtime_type, elem_type, true);
                    }

                    // Operations that return tensor pointers
                    if (func_name == "gradient" || func_name == "jacobian") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Tensor, true);
                    }

                    // Comparison functions return Boolean
                    if (func_name == "<" || func_name == ">" || func_name == "<=" ||
                        func_name == ">=" || func_name == "=" || func_name == "null?" ||
                        func_name == "pair?" || func_name == "list?" || func_name == "number?" ||
                        func_name == "zero?" || func_name == "positive?" || func_name == "negative?" ||
                        func_name == "even?" || func_name == "odd?" || func_name == "eq?" || func_name == "equal?" ||
                        func_name == "nan?" || func_name == "infinite?" || func_name == "finite?") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_BOOL,
                                         eshkol::hott::BuiltinTypes::Boolean, true);
                    }

                    // Math functions return Float64
                    if (func_name == "sin" || func_name == "cos" || func_name == "tan" ||
                        func_name == "exp" || func_name == "log" || func_name == "sqrt" ||
                        func_name == "fabs") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_DOUBLE,
                                         eshkol::hott::BuiltinTypes::Float64, false);
                    }

                    // Length returns Int64
                    if (func_name == "length" || func_name == "vector-length") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::Int64, true);
                    }

                    // Low-level pointer conversions
                    if (func_name == "compiler-fence" || func_name == "memory-fence") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "volatile-load") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], "volatile-load");
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "volatile-store!") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "atomic-load") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], "atomic-load");
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "atomic-store!") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "atomic-exchange!" ||
                        func_name == "atomic-compare-exchange!" ||
                        func_name == "atomic-fetch-add!" ||
                        func_name == "atomic-fetch-sub!" ||
                        func_name == "atomic-fetch-and!" ||
                        func_name == "atomic-fetch-or!" ||
                        func_name == "atomic-fetch-xor!") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], func_name.c_str());
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "target-intrinsic") {
                        auto intrinsic_info = resolveTargetIntrinsicCall(
                            &ast->operation, "target-intrinsic");
                        if (!intrinsic_info) {
                            co_return TypedValue();
                        }

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, intrinsic_info->return_type);
                    }
                    if (func_name == "unsafe-asm") {
                        auto asm_info = resolveUnsafeAsmCall(
                            &ast->operation, "unsafe-asm");
                        if (!asm_info) {
                            co_return TypedValue();
                        }

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, asm_info->return_type);
                    }
                    if (func_name == "sizeof" || func_name == "alignof" ||
                        func_name == "offsetof" || func_name == "bit-offset") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (func_name == "field-addr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "field-ref" || func_name == "volatile-field-ref") {
                        if (ast->operation.call_op.num_vars < 3) {
                            co_return TypedValue();
                        }
                        const HardwareLayoutDef* layout = nullptr;
                        const HardwareLayoutField* field = lookupLayoutField(
                            &ast->operation.call_op.variables[0],
                            &ast->operation.call_op.variables[2],
                            &layout, func_name.c_str());
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !field) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, field->scalar_info);
                    }
                    if (func_name == "addr-of") {
                        // SINGLE-EVAL FIX (ESH-0098): recover pointee type without
                        // re-generating the operand (codegenAST builds it once).
                        eshkol::hott::TypeId pointee_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars == 1) {
                            pointee_type = inferredHottType(&ast->operation.call_op.variables[0]);
                        }
                        auto ptr_type_info = ctx_->hottTypes().makePointerType(pointee_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, ptr_type_info, true);
                    }
                    if (func_name == "null-ptr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "ptr->usize") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (func_name == "usize->ptr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "ptr-add") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }

                    // CLOSURE FIX: Check if callee returns a lambda
                    // Case 1: Lambda calling lambda (make-adder pattern)
                    auto callee_it = global_symbol_table.find(func_name + "_func");
                    if (callee_it != global_symbol_table.end() && callee_it->second &&
                        isa<Function>(callee_it->second) &&
                        !isShadowedByLocalRuntimeBinding(func_name)) {
                        Function* callee_func = cast<Function>(callee_it->second);
                        if (callee_func) {
                            std::string callee_lambda_name = callee_func->getName().str();
                            if (isLambdaName(callee_lambda_name)) {
                                // This callee is a lambda - check if it returns another lambda
                                // by looking for lambda_N+1 in function_table
                                std::string num_str = callee_lambda_name.substr(7);
                                try {
                                    int callee_num = std::stoi(num_str);
                                    std::string inner_lambda_name = "lambda_" + std::to_string(callee_num + 1);
                                    if (function_table.find(inner_lambda_name) != function_table.end()) {
                                        // Callee returns a lambda - mark the result appropriately
                                        Value* val = (co_await codegenASTTask(ast));
                                        if (!val) co_return TypedValue();
                                        co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                                    }
                                } catch (...) {}
                            }
                        }
                    }

                    // Case 2: Named function that is registered as returning a lambda
                    auto lambda_it = functions_returning_lambda.find(func_name);
                    if (lambda_it != functions_returning_lambda.end()) {
                        std::string lambda_name = lambda_it->second;
                        // Check if the lambda has captures (making it a closure)
                        auto captures_it = nested_function_captures.find(lambda_name);
                        bool has_captures = (captures_it != nested_function_captures.end() && !captures_it->second.empty());

                        eshkol_debug("Function %s returns lambda %s (has_captures=%d)",
                                    func_name.c_str(), lambda_name.c_str(), has_captures);
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();

                        // Return CLOSURE_PTR if the lambda has captures, LAMBDA_SEXPR otherwise
                        co_return TypedValue(val, has_captures ? ESHKOL_VALUE_CALLABLE : ESHKOL_VALUE_CALLABLE, true);
                    }

                    // Case 3: Named function that contains a nested lambda (e.g., make-adder)
                    // Check if any lambda was created inside this function
                    auto func_it = function_table.find(func_name);
                    if (func_it != function_table.end()) {
                        // Look for lambdas or nested functions associated with this function
                        for (auto& entry : function_table) {
                            // Check for nested functions: func_name_nested_N
                            if (entry.first.find(func_name + "_nested_") == 0) {
                                Value* val = (co_await codegenASTTask(ast));
                                if (!val) co_return TypedValue();
                                co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                            }
                        }
                    }
                }

                // Fall through to default handling for other operations
                [[fallthrough]];
            }

            case ESHKOL_VAR:
            default: {
                // For variables and operations, generate LLVM value and detect type
                Value* val = (co_await codegenASTTask(ast));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return TypedValue(UndefValue::get(tagged_value_type),
                                      ESHKOL_VALUE_NULL,
                                      eshkol::hott::BuiltinTypes::Null,
                                      true);
                }
                if (!val) co_return TypedValue();

                // HoTT TYPE TRACKING: Look up compile-time type for variables
                eshkol::hott::TypeId hott_type = eshkol::hott::BuiltinTypes::Value;  // Default to unknown
                std::optional<eshkol::hott::ParameterizedType> param_type = std::nullopt;
                if (ast->type == ESHKOL_VAR && ast->variable.id) {
                    std::string var_name = ast->variable.id;

                    // Look up HoTT type from symbol tables
                    auto hott_it = symbol_hott_types.find(var_name);
                    if (hott_it != symbol_hott_types.end()) {
                        hott_type = hott_it->second;
                    } else {
                        auto global_hott_it = global_symbol_hott_types.find(var_name);
                        if (global_hott_it != global_symbol_hott_types.end()) {
                            hott_type = global_hott_it->second;
                        }
                    }

                    // Look up parameterized type (List<T>, Vector<T>) from symbol tables
                    auto param_it = symbol_param_types.find(var_name);
                    if (param_it != symbol_param_types.end()) {
                        param_type = param_it->second;
                    } else {
                        auto global_param_it = global_symbol_param_types.find(var_name);
                        if (global_param_it != global_symbol_param_types.end()) {
                            param_type = global_param_it->second;
                        }
                    }

                    // HOMOICONIC FIX: Check if this is a lambda variable by looking for _func entry
                    std::string func_key = var_name + "_func";
                    bool found_in_symbol_table = (symbol_table.find(func_key) != symbol_table.end());
                    bool found_in_global = (global_symbol_table.find(func_key) != global_symbol_table.end());
                    if ((found_in_symbol_table || found_in_global) &&
                        !isShadowedByLocalRuntimeBinding(var_name)) {
                        // This variable is a lambda - return with LAMBDA_SEXPR type
                        co_return TypedValue(val, ESHKOL_VALUE_CALLABLE,
                                         eshkol::hott::BuiltinTypes::Function, true);
                    }
                }

                // Detect type from LLVM Value type
                Type* llvm_type = val->getType();

                // Special handling for tagged_value: extract raw value based on HoTT type
                // This is critical for operations like string-ref that need raw integer indices
                if (llvm_type == tagged_value_type) {
                    // Use HoTT type from symbol table to determine how to extract value
                    using namespace eshkol::hott;

                    // For immediate integer-like types, extract raw integer.
                    if (isImmediateIntegerHottType(hott_type)) {
                        // Extract raw int64 from tagged value
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        if (param_type.has_value()) {
                            co_return TypedValue(raw_int, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                        }
                        co_return TypedValue(raw_int, ESHKOL_VALUE_INT64, hott_type, true);
                    }

                    // For Float64 types, extract raw double
                    if (hott_type == BuiltinTypes::Float64 || hott_type == BuiltinTypes::Real) {
                        Value* raw_double = unpackDoubleFromTaggedValue(val);
                        co_return TypedValue(raw_double, ESHKOL_VALUE_DOUBLE, hott_type, false);
                    }

                    // For Boolean types, extract raw boolean
                    if (hott_type == BuiltinTypes::Boolean) {
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        Value* raw_bool = builder->CreateTrunc(raw_int, int1_type);
                        co_return TypedValue(raw_bool, ESHKOL_VALUE_BOOL, hott_type, true);
                    }

                    if (hott_type == BuiltinTypes::Pointer) {
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        Value* raw_ptr = builder->CreateIntToPtr(
                            toIntPtr(raw_int), cast<PointerType>(ptr_type), "ptr_unbox");
                        co_return TypedValue(raw_ptr, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                    }

                    // For unknown types, return tagged value as-is
                    // Callers that need raw values must handle extraction themselves
                    if (param_type.has_value()) {
                        co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, true);
                } else if (llvm_type->isIntegerTy(64)) {
                    // Use tracked HoTT type if known, otherwise Int64
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::Int64;
                    }
                    if (param_type.has_value()) {
                        co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, true);
                } else if (llvm_type->isDoubleTy()) {
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::Float64;
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_DOUBLE, hott_type, false);
                } else if (llvm_type->isPointerTy()) {
                    if (hott_type == eshkol::hott::BuiltinTypes::Pointer) {
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                    }
                    // HOMOICONIC FIX: Handle Function* (lambdas) properly
                    if (isa<Function>(val)) {
                        Value* as_int = builder->CreatePtrToInt(val, int64_type);
                        co_return TypedValue(as_int, ESHKOL_VALUE_CALLABLE,
                                         eshkol::hott::BuiltinTypes::Function, true);
                    }
                    // Other pointer types - convert to CONS_PTR
                    Value* as_int = builder->CreatePtrToInt(val, int64_type);
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::List;
                    }
                    // Include parameterized type if available
                    if (param_type.has_value()) {
                        co_return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, hott_type, *param_type, true);
                    }
                    co_return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                } else {
                    // Non-numeric type (unknown)
                    co_return TypedValue(val, ESHKOL_VALUE_NULL, hott_type, true);
                }
            }
        }
    }

void EshkolLLVMCodeGen::pushFunctionContext() {
        FunctionContext ctx;
        function_contexts.push(ctx);
        eshkol_debug("Pushed function context (depth: %zu)", function_contexts.size());
    }

void EshkolLLVMCodeGen::popFunctionContext() {
        if (function_contexts.empty()) {
            eshkol_warn("Attempted to pop function context with no active context");
            return;
        }
        
        FunctionContext& ctx = function_contexts.top();
        
        // Clean up functions created in this context if needed
        for (const std::string& func_name : ctx.created_functions) {
            eshkol_debug("Context cleanup: function %s", func_name.c_str());
            // Note: Don't actually erase from function_table as functions may be reused
            // Just track for debugging purposes
        }
        
        function_contexts.pop();
        eshkol_debug("Popped function context (depth: %zu)", function_contexts.size());
    }

void EshkolLLVMCodeGen::registerContextFunction(const std::string& name, Function* func) {
        if (!function_contexts.empty()) {
            function_contexts.top().created_functions.push_back(name);
        }
        function_table[name] = func;

        // Only top-level externally visible REPL functions need cross-module
        // forward-ref slots. Local helper functions (for example builtin_* wrappers
        // on Windows) are resolved within the same module and cannot be looked up
        // by name after JIT insertion.
        if (g_repl_mode_enabled && !func->hasLocalLinkage()) {
            std::string global_ptr_name = "__repl_fwd_" + name;
            Type* func_ptr_type = ptr_type;

            // Create or update the global function pointer
            GlobalVariable* func_ptr_global = module->getGlobalVariable(global_ptr_name);
            if (!func_ptr_global) {
                // Create new global with the function pointer as initializer
                // Use WeakODRLinkage to allow duplicate definitions across REPL modules
                func_ptr_global = new GlobalVariable(
                    *module,
                    func_ptr_type,
                    false,  // not constant
                    GlobalValue::WeakODRLinkage,
                    func,   // initialize with function pointer
                    global_ptr_name
                );
            }
            eshkol_debug("REPL: Created forward reference pointer %s for function %s",
                        global_ptr_name.c_str(), name.c_str());
        }
    }

Function* EshkolLLVMCodeGen::resolveFunctionByLogicalName(const std::string& name) {
        auto it = function_table.find(name);
        if (it != function_table.end() && it->second) {
            return it->second;
        }
        return module->getFunction(name);
    }

Value* EshkolLLVMCodeGen::codegenArenaConsCell(Value* car_val, Value* cdr_val) {
        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for cons cell allocation");
            return nullptr;
        }
        
        // Allocate cons cell using arena
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsCellFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);
        
        // Store car value - arena_cons_cell_t has car at offset 0
        Value* car_ptr = builder->CreateStructGEP(
            StructType::get(int64_type, int64_type), 
            cons_ptr, 0
        );
        builder->CreateStore(car_val, car_ptr);
        
        // Store cdr value - arena_cons_cell_t has cdr at offset 1
        Value* cdr_ptr = builder->CreateStructGEP(
            StructType::get(int64_type, int64_type), 
            cons_ptr, 1
        );
        builder->CreateStore(cdr_val, cdr_ptr);
        
        // Return pointer to cons cell as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }

Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCell(const TypedValue& car_val, const TypedValue& cdr_val) {
        Value* result = codegenTaggedArenaConsCellCopying(typedValueToTaggedValue(car_val),
                                                          typedValueToTaggedValue(cdr_val));
        eshkol_debug("Created tagged cons cell (Phase 3B): car_type=%d, cdr_type=%d", car_val.type, cdr_val.type);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCellCopying(Value* car_tagged, Value* cdr_tagged) {
        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for tagged cons cell allocation");
            return nullptr;
        }

        // Allocate tagged cons cell with object header (consolidated pointer format)
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);

        // Store COMPLETE tagged_value structs directly using Phase 3B helpers!
        Value* is_car = ConstantInt::get(int1_type, 0);
        Value* is_cdr = ConstantInt::get(int1_type, 1);
        
        // Phase 3B FIX: Create allocas at function entry to ensure dominance
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        Function* func = builder->GetInsertBlock()->getParent();
        if (func && !func->empty()) {
            BasicBlock& entry = func->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }
        
        // Create pointers to tagged values for passing by reference
        Value* car_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "car_tagged_ptr");
        Value* cdr_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "cdr_tagged_ptr");
        
        // Restore insertion point for stores and calls
        builder->restoreIP(saved_ip);
        
        builder->CreateStore(car_tagged, car_ptr);
        builder->CreateStore(cdr_tagged, cdr_ptr);
        
        // Direct struct copy - this is the key optimization of Phase 3B!
        builder->CreateCall(getTaggedConsSetTaggedValueFunc(), {cons_ptr, is_car, car_ptr});
        builder->CreateCall(getTaggedConsSetTaggedValueFunc(), {cons_ptr, is_cdr, cdr_ptr});

        // Return pointer to cons cell as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }
Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCellFromTaggedValue(Value* car_tagged, Value* cdr_tagged) {
        if (!car_tagged || !cdr_tagged ||
            car_tagged->getType() != tagged_value_type ||
            cdr_tagged->getType() != tagged_value_type) {
            eshkol_error("cons cell construction requires two tagged values");
            return nullptr;
        }

        if (outlining_metadata_cons) {
            const char* name = "__eshkol_metadata_cons";
            auto* helper_type = FunctionType::get(int64_type,
                {tagged_value_type, tagged_value_type}, false);
            // A source procedure can legitimately have the helper's spelling.
            // Cache its compiler identity in module metadata, independently of
            // the user-visible symbol namespace. LLVM uniquifies its name.
            auto* helper_cache = module->getOrInsertNamedMetadata("eshkol.metadata.cons");
            Function* helper = nullptr;
            for (auto* entry : helper_cache->operands()) {
                if (entry->getNumOperands() != 1) continue;
                auto* value = dyn_cast<ValueAsMetadata>(entry->getOperand(0));
                auto* candidate = value ? dyn_cast<Function>(value->getValue()) : nullptr;
                if (candidate && candidate->getParent() == module.get() &&
                    candidate->getFunctionType() == helper_type &&
                    candidate->hasFnAttribute("eshkol.metadata.cons") &&
                    !candidate->isDeclaration()) {
                    helper = candidate;
                    break;
                }
            }
            if (!helper) {
                helper = Function::Create(helper_type, Function::InternalLinkage,
                                          name, module.get());
                helper->addFnAttr(Attribute::NoInline);
                helper->addFnAttr("eshkol.metadata.cons");
                auto saved_ip = builder->saveIP();
                auto saved_loc = builder->getCurrentDebugLocation();
                Function* saved_function = current_function;
                builder->SetInsertPoint(BasicBlock::Create(*context, "entry", helper));
                builder->SetCurrentDebugLocation(DebugLoc());
                current_function = helper;
                Value* cell = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(),
                                                {getArenaPtr()});
                ctx_->emitConstructorAllocationCheck(cell);
                tagged_->storeConsSlot(cell, false, helper->getArg(0));
                tagged_->storeConsSlot(cell, true, helper->getArg(1));
                builder->CreateRet(builder->CreatePtrToInt(cell, int64_type));
                helper_cache->addOperand(MDNode::get(*context,
                    {ValueAsMetadata::get(helper)}));
                current_function = saved_function;
                builder->restoreIP(saved_ip);
                builder->SetCurrentDebugLocation(saved_loc);
            }
            return builder->CreateCall(helper, {car_tagged, cdr_tagged});
        }

        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for tagged cons cell allocation");
            return nullptr;
        }

        // Allocate tagged cons cell with object header (consolidated pointer format)
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);

        // Both slots are stored whole (SW-183); see TaggedValueCodegen::storeConsSlot.
        tagged_->storeConsSlot(cons_ptr, false, car_tagged);
        tagged_->storeConsSlot(cons_ptr, true, cdr_tagged);

        // Return cons cell pointer as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }

Value* EshkolLLVMCodeGen::packInt64ToTaggedValue(Value* int64_val, bool is_exact) {
        return tagged_->packInt64(int64_val, is_exact);
    }

Value* EshkolLLVMCodeGen::packBoolToTaggedValue(Value* bool_val) {
        return tagged_->packBool(bool_val);
    }

Value* EshkolLLVMCodeGen::packDoubleToTaggedValue(Value* double_val) {
        return tagged_->packDouble(double_val);
    }

Value* EshkolLLVMCodeGen::packPtrToTaggedValue(Value* ptr_val, eshkol_value_type_t type, uint8_t flags) {
        return tagged_->packPtr(ptr_val, type, flags);
    }

Value* EshkolLLVMCodeGen::packPtrToTaggedValueWithFlags(Value* ptr_val, Value* type_val, Value* flags_val) {
        return tagged_->packPtrWithFlags(ptr_val, type_val, flags_val);
    }

Value* EshkolLLVMCodeGen::packNullToTaggedValue() {
        return tagged_->packNull();
    }

Value* EshkolLLVMCodeGen::packUnspecifiedToTaggedValue() {
        return tagged_->packUnspecified();
    }

Value* EshkolLLVMCodeGen::ensureTaggedValue(Value* val) {
        if (!val) return packNullToTaggedValue();

        Type* val_type = val->getType();

        // Already a tagged value struct?
        if (val_type == tagged_value_type) {
            return val;
        }

        // Raw integer (i64) - pack as INT64
        if (val_type->isIntegerTy(64)) {
            return packInt64ToTaggedValue(val, true);
        }

        // Raw double - pack as DOUBLE
        if (val_type->isDoubleTy()) {
            return packDoubleToTaggedValue(val);
        }

        // Raw pointer - pack as HEAP_PTR (assume it has a header)
        if (val_type->isPointerTy()) {
            return packPtrToTaggedValue(val, ESHKOL_VALUE_HEAP_PTR);
        }

        // For other types, assume it's already tagged or return null
        eshkol_debug("ensureTaggedValue: unexpected type, assuming tagged");
        return val;
    }

Value* EshkolLLVMCodeGen::codegenOptionalParameterConverter(Value* converter, Value* value,
                                             const char* context_name) {
        Value* converter_tagged = ensureTaggedValue(converter);
        Value* candidate = ensureTaggedValue(value);
        Value* converter_type = getBaseType(getTaggedValueType(converter_tagged));
        Value* has_converter = builder->CreateICmpNE(
            converter_type, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* call_converter_bb = BasicBlock::Create(*context,
            "parameter_converter_call", current_func);
        BasicBlock* identity_bb = BasicBlock::Create(*context,
            "parameter_converter_identity", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context,
            "parameter_converter_merge", current_func);
        builder->CreateCondBr(has_converter, call_converter_bb, identity_bb);

        builder->SetInsertPoint(identity_bb);
        builder->CreateBr(merge_bb);
        BasicBlock* identity_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(call_converter_bb);
        // Do not recursively emit the parameter-object dispatch while
        // compiling the converter invocation itself.  A converter is required
        // to be a procedure, and re-entering that dispatch here would make
        // every ordinary closure call instantiate an unbounded tree of
        // hypothetical parameter-set converter calls at compile time.
        Value* converted = codegenClosureCall(converter_tagged, {candidate},
                                              context_name, false);
        builder->CreateBr(merge_bb);
        BasicBlock* converter_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2,
                                              "parameter_converted");
        result->addIncoming(candidate, identity_exit);
        result->addIncoming(ensureTaggedValue(converted), converter_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenParameterConverterFor(Value* param_ptr, Value* value,
                                        const char* context_name) {
        Value* converter_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                      "parameter_converter");
        FunctionCallee converter_ref = module->getOrInsertFunction(
            "eshkol_parameter_converter_ref_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(converter_ref, {param_ptr, converter_slot});
        Value* converter = builder->CreateLoad(tagged_value_type, converter_slot);
        return codegenOptionalParameterConverter(converter, value, context_name);
    }

Value* EshkolLLVMCodeGen::codegenParameterRef(Value* param_ptr) {
        Value* result_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                   "parameter_ref");
        FunctionCallee ref = module->getOrInsertFunction(
            "eshkol_parameter_ref_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(ref, {param_ptr, result_slot});
        return builder->CreateLoad(tagged_value_type, result_slot);
    }

Value* EshkolLLVMCodeGen::codegenParameterSet(Value* param_ptr, Value* value) {
        Value* value_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                  "parameter_set_value");
        Value* tagged_value = ensureTaggedValue(value);
        builder->CreateStore(tagged_value, value_slot);
        FunctionCallee set = module->getOrInsertFunction(
            "eshkol_parameter_set_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(set, {param_ptr, value_slot});
        return tagged_value;
    }

Value* EshkolLLVMCodeGen::codegenParameterPush(Value* parameter, Value* value) {
        Value* parameter_tagged = ensureTaggedValue(parameter);
        Value* param_bits = unpackInt64FromTaggedValue(parameter_tagged);
        Value* param_ptr = builder->CreateIntToPtr(param_bits, ptr_type,
                                                   "parameter_push_handle");
        Value* value_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                  "parameter_push_value");
        Value* tagged_value = ensureTaggedValue(value);
        builder->CreateStore(tagged_value, value_slot);
        FunctionCallee push = module->getOrInsertFunction(
            "eshkol_parameter_push_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(push, {param_ptr, value_slot});
        return tagged_value;
    }

Value* EshkolLLVMCodeGen::codegenParameterPop(Value* parameter) {
        Value* parameter_tagged = ensureTaggedValue(parameter);
        Value* param_bits = unpackInt64FromTaggedValue(parameter_tagged);
        Value* param_ptr = builder->CreateIntToPtr(param_bits, ptr_type,
                                                   "parameter_pop_handle");
        FunctionCallee pop = module->getOrInsertFunction(
            "eshkol_parameter_pop",
            FunctionType::get(builder->getVoidTy(), {ptr_type}, false));
        builder->CreateCall(pop, {param_ptr});
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenMakeParameter(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
            eshkol_error("make-parameter requires an initial value and an optional converter");
            return packNullToTaggedValue();
        }

        Value* initial = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* converter = packNullToTaggedValue();
        if (op->call_op.num_vars == 2) {
            converter = ensureTaggedValue(codegenAST(&op->call_op.variables[1]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            initial = codegenOptionalParameterConverter(converter, initial,
                                                        "make-parameter-converter");
        }

        Value* initial_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                    "parameter_default");
        builder->CreateStore(initial, initial_slot);
        Value* arena_ptr = getArenaPtr();
        FunctionCallee make = module->getOrInsertFunction(
            "eshkol_make_parameter_ptr",
            FunctionType::get(ptr_type, {ptr_type, ptr_type}, false));
        Value* param_ptr = builder->CreateCall(make, {arena_ptr, initial_slot},
                                               "parameter_handle");

        Value* converter_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                      "parameter_converter_value");
        builder->CreateStore(converter, converter_slot);
        FunctionCallee set_converter = module->getOrInsertFunction(
            "eshkol_parameter_set_converter_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(set_converter, {param_ptr, converter_slot});
        return packPtrToTaggedValue(param_ptr, ESHKOL_VALUE_HEAP_PTR);
    }

Function* EshkolLLVMCodeGen::closureEntryPoint(Function* body, size_t num_captures) {
        if (!body || num_captures <= eshkol::kClosureCallCaptureSlots) return body;
        const std::string name = body->getName().str() + ".slots";
        FunctionType* body_type = body->getFunctionType();
        const size_t leading = body_type->getNumParams() - num_captures;
        Type* pointer_type = PointerType::getUnqual(*context);
        std::vector<Type*> types(body_type->param_begin(),
                                 body_type->param_begin() + leading);
        types.push_back(pointer_type);
        FunctionType* entry_type =
            FunctionType::get(body_type->getReturnType(), types, false);
        if (Function* existing = module->getFunction(name)) {
            // The name is derived from the body's, so an existing function is
            // this body's entry; its signature is checked all the same, since
            // a call through a mismatched entry would misplace every argument.
            if (existing->getFunctionType() == entry_type) return existing;
            eshkol_error("closure entry '%s' exists with a different signature",
                         name.c_str());
            markFatalCodegenError();
            return existing;
        }
        Function* entry = Function::Create(
            entry_type, Function::InternalLinkage, name, module.get());
        IRBuilder<> ir(*context);
        ir.SetInsertPoint(BasicBlock::Create(*context, "entry", entry));
        std::vector<Value*> forwarded;
        forwarded.reserve(leading + num_captures);
        auto parameter = entry->arg_begin();
        for (size_t i = 0; i < leading; ++i, ++parameter) forwarded.push_back(&*parameter);
        Value* slot0 = &*parameter;
        slot0->setName("capture_slots");
        for (size_t i = 0; i < num_captures; ++i) {
            forwarded.push_back(ir.CreateGEP(tagged_value_type, slot0,
                                             ConstantInt::get(int64_type, i)));
        }
        CallInst* call = ir.CreateCall(body, forwarded);
        call->setCallingConv(body->getCallingConv());
        ir.CreateRet(call);
        return entry;
    }

// Lower the capture-slot ABI once per argument count. Call sites pass the
// environment base and the evaluated user arguments to a module-local thunk.
Value* EshkolLLVMCodeGen::codegenClosureEntryCall(Value* function_ptr, Value* captures,
                                                  Value* capture_count,
                                                  const std::vector<Value*>& arguments) {
        const std::string arity = std::to_string(arguments.size());
        const std::string name = (wasm_codegen_ ? "__eshkol_wasm_closure_call_"
                                                : "__eshkol_native_closure_call_") + arity;
        // A Scheme procedure can have the same spelling. Retain the compiler's
        // function by identity in the module, independently of its printed name.
        const std::string key = (wasm_codegen_ ? "eshkol.wasm.closure.call."
                                               : "eshkol.native.closure.call.") + arity;
        auto* cache = module->getOrInsertNamedMetadata(key);
        Function* thunk;
        if (cache->getNumOperands()) {
            thunk = mdconst::extract<Function>(cache->getOperand(0)->getOperand(0));
        } else {
            Type* pointer_type = PointerType::getUnqual(*context);
            std::vector<Type*> types{pointer_type, pointer_type};
            if (wasm_codegen_) types.push_back(int64_type);
            types.insert(types.end(), arguments.size(), tagged_value_type);
            thunk = Function::Create(FunctionType::get(tagged_value_type, types, false),
                                     Function::InternalLinkage, name, module.get());
            cache->addOperand(MDNode::get(*context, ValueAsMetadata::get(thunk)));
            thunk->addFnAttr(Attribute::NoInline);
            IRBuilder<> ir(BasicBlock::Create(*context, "entry", thunk));
            auto parameter = thunk->arg_begin();
            Value* target = &*parameter++;
            Value* environment = &*parameter++;
            Value* count = wasm_codegen_ ? &*parameter++ : nullptr;
            std::vector<Value*> user_args;
            for (; parameter != thunk->arg_end(); ++parameter) user_args.push_back(&*parameter);

            auto call_with_slots = [&](unsigned slots) {
                std::vector<Value*> values = user_args;
                std::vector<Type*> signature(values.size(), tagged_value_type);
                for (unsigned i = 0; i < slots; ++i) {
                    values.push_back(ir.CreateGEP(tagged_value_type, environment,
                                                  ConstantInt::get(int64_type, i)));
                    signature.push_back(pointer_type);
                }
                auto* type = FunctionType::get(tagged_value_type, signature, false);
                ir.CreateRet(ir.CreateCall(type, target, values));
            };

            const unsigned slots = eshkol::kClosureCallCaptureSlots;
            if (wasm_codegen_) {
                // call_indirect requires an exact signature. An entry point for
                // a larger environment takes just the address of slot zero.
                auto* large = BasicBlock::Create(*context, "captures_base_only", thunk);
                auto* dispatch = ir.CreateSwitch(count, large, slots + 1);
                for (unsigned n = 0; n <= slots; ++n) {
                    auto* arm = BasicBlock::Create(*context, "captures_" + std::to_string(n), thunk);
                    dispatch->addCase(ConstantInt::get(int64_type, n), arm);
                    ir.SetInsertPoint(arm);
                    call_with_slots(n);
                }
                ir.SetInsertPoint(large);
                call_with_slots(1);
            } else {
                // Native caller-cleanup ABIs pass the full pointer tail. Each
                // body consumes its declared prefix, including the large-env adapter.
                call_with_slots(slots);
            }
        }
        std::vector<Value*> parameters{function_ptr, captures};
        if (wasm_codegen_) parameters.push_back(capture_count);
        parameters.insert(parameters.end(), arguments.begin(), arguments.end());
        return builder->CreateCall(thunk, parameters);
    }

Function* EshkolLLVMCodeGen::getProcedureCallErrorFunc() {
        Function* fn = module->getFunction("eshkol_procedure_call_error");
        if (!fn) {
            fn = Function::Create(FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), int64_type, int64_type, int64_type}, false),
                Function::ExternalLinkage, "eshkol_procedure_call_error", module.get());
            fn->setDoesNotReturn();
        }
        return fn;
    }

Value* EshkolLLVMCodeGen::codegenClosureCall(Value* func_result, const std::vector<Value*>& call_args,
                              const char* caller_info,
                              bool parameter_dispatch,
                              const ClosureSpreadArgs* spread,
                              const KnownCallableTarget* known, bool fixed_literal) {
        if (known) {
            return builder->CreateCall(known->signature, known->address, call_args);
        }
        func_result = ensureTaggedValue(func_result);
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* merge_bb = BasicBlock::Create(*context, "call_merge", current_func);

        // Spread mode: the arguments live in the caller's staging array rather
        // than in call_args, and the count is a runtime value. Load every slot
        // once here, in the block that dominates both the variadic and the
        // non-variadic dispatch, so each arm can share them (the static path
        // hoists its padded-array loads for the same reason).
        ArrayType* spread_args_type = spread
            ? ArrayType::get(tagged_value_type, spread->width) : nullptr;
        std::vector<Value*> spread_arg_vals;
        Value* spread_count = nullptr;
        Value* full_spread_count = nullptr;
        if (spread) {
            spread_arg_vals.reserve((size_t)spread->width);
            for (int i = 0; i < spread->width; i++) {
                spread_arg_vals.push_back(builder->CreateLoad(tagged_value_type,
                    builder->CreateGEP(spread_args_type, spread->args_ptr,
                        {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}),
                    "spread_arg"));
            }
            // Re-clamp here rather than trusting the caller: this value feeds
            // both dispatches, and neither may select an arm that does not exist.
            Value* supplied_count = spread->full_count ? spread->full_count : spread->count;
            full_spread_count = supplied_count;
            spread_count = builder->CreateSelect(
                builder->CreateICmpUGT(supplied_count,
                    ConstantInt::get(int64_type, spread->width)),
                    ConstantInt::get(int64_type, spread->width), spread->count,
                "spread_count");
        }
        // A spread call always carries at least one argument (the caller routes
        // the zero-argument case to a static call), so the "no arguments" forms
        // below stay bound to the static path.
        const bool have_first_arg = spread ? true : !call_args.empty();
        auto firstArg = [&]() -> Value* {
            return spread ? spread_arg_vals[0] : call_args[0];
        };

        // A parameter object is both a heap object and a procedure.  Dispatch
        // it before the ordinary closure path so it never gets interpreted as
        // an eshkol_closure_t.  Zero arguments read the real dynamic stack;
        // one or more preserve the historical setter behaviour using the first
        // argument, after its parameter-specific converter has run.
        Value* parameter_result = nullptr;
        BasicBlock* parameter_exit_bb = nullptr;
        if (parameter_dispatch) {
            Value* is_parameter = isHeapSubtype(func_result, HEAP_SUBTYPE_PARAMETER);
            BasicBlock* parameter_bb = BasicBlock::Create(*context, "call_parameter", current_func);
            BasicBlock* dispatch_bb = BasicBlock::Create(*context, "call_non_parameter", current_func);
            builder->CreateCondBr(is_parameter, parameter_bb, dispatch_bb);

            builder->SetInsertPoint(parameter_bb);
            Value* parameter_bits = unpackInt64FromTaggedValue(func_result);
            Value* parameter_ptr = builder->CreateIntToPtr(parameter_bits, ptr_type,
                                                           "call_parameter_handle");
            if (!have_first_arg) {
                parameter_result = codegenParameterRef(parameter_ptr);
            } else {
                Value* converted = codegenParameterConverterFor(
                    parameter_ptr, firstArg(), "parameter-procedure-converter");
                parameter_result = codegenParameterSet(parameter_ptr, converted);
            }
            builder->CreateBr(merge_bb);
            parameter_exit_bb = builder->GetInsertBlock();

            builder->SetInsertPoint(dispatch_bb);
        }
        // Check if the result is a CLOSURE_PTR (legacy) or CALLABLE (consolidated) or a direct function pointer
        // M1 Migration: Check both legacy and consolidated formats for backward compatibility
        Value* type_tag = getTaggedValueType(func_result);
        Value* base_type = getBaseType(type_tag);
        Value* is_legacy_closure = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_callable_type = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_closure = builder->CreateOr(is_legacy_closure, is_callable_type);

        BasicBlock* closure_bb = BasicBlock::Create(*context, "call_closure", current_func);
        BasicBlock* direct_bb = BasicBlock::Create(*context, "call_direct", current_func);

        builder->CreateCondBr(is_closure, closure_bb, direct_bb);

        // CLOSURE PATH: Extract func_ptr and captures, dispatch by capture count
        builder->SetInsertPoint(closure_bb);

        // Declare results vector early for arithmetic results and capture results
        std::vector<std::pair<BasicBlock*, Value*>> results;

        Value* closure_ptr_i64 = unpackInt64FromTaggedValue(func_result);
        Value* closure_ptr = builder->CreateIntToPtr(closure_ptr_i64, PointerType::getUnqual(*context));

        // CONTINUATION SHORT-CIRCUIT: Check if this is a continuation closure
        // before doing any normal dispatch. Reading header subtype at closure_ptr - 8.
        {
            Value* header_ptr = builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
            Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr);
            Value* is_continuation = builder->CreateICmpEQ(subtype_byte,
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_CONTINUATION));

            BasicBlock* continuation_invoke_bb = BasicBlock::Create(*context, "invoke_continuation", current_func);
            BasicBlock* normal_closure_dispatch = BasicBlock::Create(*context, "normal_closure_dispatch", current_func);
            builder->CreateCondBr(is_continuation, continuation_invoke_bb, normal_closure_dispatch);

            // Continuation invoke path:
            // 1. Load env ptr from closure (offset 8)
            // 2. Load state ptr from captures[0] (env + 8, after num_captures)
            // 3. Store the value at state + 8 (after jmp_buf_ptr)
            // 4. Load jmp_buf_ptr from state + 0
            // 5. longjmp back to the call/cc site
            builder->SetInsertPoint(continuation_invoke_bb);

            Value* cont_env_ptr_addr = builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, 8));
            Value* cont_env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), cont_env_ptr_addr);

            // captures[0] is at env + 8 (after size_t num_captures)
            Value* cap0_ptr = builder->CreateGEP(int8_type, cont_env_ptr,
                ConstantInt::get(int64_type, 8));
            Value* state_tagged = builder->CreateLoad(tagged_value_type, cap0_ptr);
            Value* state_int = unpackInt64FromTaggedValue(state_tagged);
            Value* state_ptr = builder->CreateIntToPtr(state_int, PointerType::getUnqual(*context));

            // Store value at state->value using the public runtime ABI layout.
            Value* value_slot = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, value)));
            Value* invoke_value = nullptr;
            if (!spread && call_args.size() == 1) {
                invoke_value = call_args[0];
            } else if (spread) {
                /* Spread calls carry a runtime-sized list. Direct calls use
                 * the complete frame below; retain the existing first-value
                 * behavior for the separate dynamic spread ABI. */
                invoke_value = have_first_arg ? firstArg() : packNullToTaggedValue();
            } else {
                Function* alloc_mv = module->getFunction("arena_allocate_multi_value");
                if (!alloc_mv) {
                    FunctionType* alloc_type = FunctionType::get(
                        builder->getPtrTy(), {builder->getPtrTy(), int64_type}, false);
                    alloc_mv = Function::Create(alloc_type, Function::ExternalLinkage,
                                                "arena_allocate_multi_value", module.get());
                }
                Value* mv_ptr = builder->CreateCall(
                    alloc_mv, {getArenaPtr(),
                               ConstantInt::get(int64_type, call_args.size())},
                    "continuation_values");
                const size_t value_offset = sizeof(size_t);
                for (size_t i = 0; i < call_args.size(); ++i) {
                    Value* element = ensureTaggedValue(call_args[i]);
                    Value* element_ptr = builder->CreateGEP(
                        int8_type, mv_ptr,
                        ConstantInt::get(int64_type,
                            value_offset + i * sizeof(eshkol_tagged_value_t)));
                    builder->CreateStore(element,
                        builder->CreatePointerCast(element_ptr, ptr_type));
                }
                invoke_value = packPtrToTaggedValue(mv_ptr, ESHKOL_VALUE_HEAP_PTR);
            }
            builder->CreateStore(invoke_value, value_slot);
            // SW-205: inside a parallel callback, a continuation owned by
            // another thread (or by the caller) is recorded at the callback's
            // unwind boundary and resumed by the caller after the join. This
            // call does not return in that case; otherwise it is a no-op.
            {
                Function* transfer_check = module->getFunction("eshkol_continuation_transfer_check");
                if (!transfer_check) {
                    transfer_check = Function::Create(
                        FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                        Function::ExternalLinkage, "eshkol_continuation_transfer_check", module.get());
                }
                builder->CreateCall(transfer_check, {state_ptr});
            }

            // Unwind dynamic-wind stack before longjmp
            // Load the dynamic-wind and promise marks from the same public
            // ABI rather than assuming host-specific padding.
            Value* wind_mark_ptr = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, wind_mark)));
            Value* wind_mark = builder->CreateLoad(PointerType::getUnqual(*context), wind_mark_ptr);

            // Reroot rather than merely unwind: a continuation captured
            // inside a `dynamic-wind` whose extent has since been left must
            // re-run that extent's `before` thunk on the way back in, not just
            // the `after` thunks of extents being left. Unwinding alone is
            // only correct for escapes, where the target is an ancestor.
            Function* unwind_func = module->getFunction("eshkol_reroot_dynamic_wind");
            if (!unwind_func) {
                FunctionType* unwind_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy()}, false);
                unwind_func = Function::Create(unwind_type, Function::ExternalLinkage,
                    "eshkol_reroot_dynamic_wind", module.get());
            }
            builder->CreateCall(unwind_func, {wind_mark});

            // A continuation may escape from the middle of a promise thunk.
            // Roll back every promise evaluation entered after the capture
            // point before longjmp, just as the exception runtime does.  The
            // saved mark follows wind_mark in eshkol_continuation_state_t.
            Value* promise_mark_ptr = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, promise_mark)));
            Value* promise_mark = builder->CreateLoad(
                PointerType::getUnqual(*context), promise_mark_ptr);
            Function* promise_unwind_func =
                module->getFunction("eshkol_promise_eval_unwind_to");
            if (!promise_unwind_func) {
                FunctionType* promise_unwind_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                promise_unwind_func = Function::Create(
                    promise_unwind_type, Function::ExternalLinkage,
                    "eshkol_promise_eval_unwind_to", module.get());
            }
            builder->CreateCall(promise_unwind_func, {promise_mark});

            // #341: a continuation may also escape from inside an open region —
            // a `with-region` body or a live `region-open` handle. Close every
            // region entered since capture, deep-promoting the value we just
            // stored into state->value out of each one first, so the delivered
            // value never points into an arena this jump is about to free. The
            // region mark lives on the same public ABI struct as wind_mark /
            // promise_mark, so the runtime reads it from `state` itself rather
            // than us loading and passing it.
            Function* region_unwind_func =
                module->getFunction("eshkol_region_unwind_for_continuation");
            if (!region_unwind_func) {
                FunctionType* region_unwind_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                region_unwind_func = Function::Create(
                    region_unwind_type, Function::ExternalLinkage,
                    "eshkol_region_unwind_for_continuation", module.get());
            }
            builder->CreateCall(region_unwind_func, {state_ptr});

            Function* restore_handlers_func = module->getFunction(
                "eshkol_continuation_restore_handlers");
            if (!restore_handlers_func) {
                FunctionType* restore_handlers_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                restore_handlers_func = Function::Create(
                    restore_handlers_type, Function::ExternalLinkage,
                    "eshkol_continuation_restore_handlers", module.get());
            }
            builder->CreateCall(restore_handlers_func, {state_ptr});

            // Hand off to the runtime, which restores the continuation's saved
            // stack image to its original addresses and then longjmps. Doing
            // the longjmp here instead would resume on whatever now occupies
            // the capturing frame's memory — the SW-51 crash. Continuations
            // captured without a usable image fall back to a plain longjmp
            // inside the helper, preserving escape-only behaviour exactly.
            Function* resume_func = module->getFunction("eshkol_continuation_resume");
            if (!resume_func) {
                FunctionType* resume_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy()}, false);
                resume_func = Function::Create(resume_type, Function::ExternalLinkage,
                    "eshkol_continuation_resume", module.get());
                resume_func->addFnAttr(Attribute::NoReturn);
            }
            builder->CreateCall(resume_func, {state_ptr});
            builder->CreateUnreachable();

            // Normal closure dispatch continues here
            builder->SetInsertPoint(normal_closure_dispatch);
        }

        // Load func_ptr from closure (offset 0)
        Value* func_ptr_from_closure = builder->CreateLoad(int64_type, closure_ptr);
        Value* actual_func_ptr = builder->CreateIntToPtr(func_ptr_from_closure, PointerType::getUnqual(*context));

        // VARIADIC ARITHMETIC FIX: Check if closure wraps a builtin arithmetic function
        // If so, we need to handle all arguments with polymorphic arithmetic instead of
        // using the fixed-arity function stored in the closure
        // Only do this check if we have arguments (skip for empty arg calls)
        //
        // Spread mode skips this fold, and that is a value-preserving skip, not
        // a dropped case. The fold exists so a 2-ary builtin closure can absorb
        // MORE than two arguments (`(fold + …)`); with exactly two it computes
        // polymorphicOp(a, b), which is verbatim the body of the function the
        // closure points at (createBuiltinArithmeticFunction emits
        // `builtin_<op>_2arg(a, b) = polymorphicOp(a, b)`), so calling through
        // the pointer gives the identical value. Those four closures are arity
        // 2, and a spread arm is only entered when the closure's declared arity
        // equals the arm, so no other arm can be one of them.
        if (!spread && !call_args.empty()) {
            Function* builtin_add = createBuiltinArithmeticFunction("+", 2);
            Function* builtin_sub = createBuiltinArithmeticFunction("-", 2);
            Function* builtin_mul = createBuiltinArithmeticFunction("*", 2);
            Function* builtin_div = createBuiltinArithmeticFunction("/", 2);

            BasicBlock* arith_add_bb = BasicBlock::Create(*context, "closure_arith_add", current_func);
            BasicBlock* arith_sub_check = BasicBlock::Create(*context, "closure_arith_sub_check", current_func);
            BasicBlock* arith_sub_bb = BasicBlock::Create(*context, "closure_arith_sub", current_func);
            BasicBlock* arith_mul_check = BasicBlock::Create(*context, "closure_arith_mul_check", current_func);
            BasicBlock* arith_mul_bb = BasicBlock::Create(*context, "closure_arith_mul", current_func);
            BasicBlock* arith_div_check = BasicBlock::Create(*context, "closure_arith_div_check", current_func);
            BasicBlock* arith_div_bb = BasicBlock::Create(*context, "closure_arith_div", current_func);
            BasicBlock* arith_regular = BasicBlock::Create(*context, "closure_arith_regular", current_func);

            // Check for builtin + (addition)
            Value* is_add = builder->CreateICmpEQ(actual_func_ptr, builtin_add);
            builder->CreateCondBr(is_add, arith_add_bb, arith_sub_check);

            // ADD path: use polymorphicAdd on all args
            builder->SetInsertPoint(arith_add_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicAdd(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                // Store result for phi - we'll add to results later
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin - (subtraction)
            builder->SetInsertPoint(arith_sub_check);
            Value* is_sub = builder->CreateICmpEQ(actual_func_ptr, builtin_sub);
            builder->CreateCondBr(is_sub, arith_sub_bb, arith_mul_check);

            builder->SetInsertPoint(arith_sub_bb);
            {
                Value* result;
                if (call_args.size() == 1) {
                    // Unary minus: (- x)
                    result = polymorphicUnaryNeg(call_args[0]);
                } else {
                    result = call_args[0];
                    for (size_t i = 1; i < call_args.size(); i++) {
                        result = polymorphicSub(result, call_args[i]);
                    }
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin * (multiplication)
            builder->SetInsertPoint(arith_mul_check);
            Value* is_mul = builder->CreateICmpEQ(actual_func_ptr, builtin_mul);
            builder->CreateCondBr(is_mul, arith_mul_bb, arith_div_check);

            builder->SetInsertPoint(arith_mul_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicMul(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin / (division)
            builder->SetInsertPoint(arith_div_check);
            Value* is_div = builder->CreateICmpEQ(actual_func_ptr, builtin_div);
            builder->CreateCondBr(is_div, arith_div_bb, arith_regular);

            builder->SetInsertPoint(arith_div_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicDiv(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Regular closure path continues from here
            builder->SetInsertPoint(arith_regular);
        }

        // Load env pointer from closure (offset 8)
        Value* env_ptr_addr = builder->CreateGEP(int8_type, closure_ptr,
            ConstantInt::get(int64_type, 8));
        Value* env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), env_ptr_addr);

        // HOMOICONICITY FIX: Check if env_ptr is null (0 captures case)
        Value* env_is_null = builder->CreateICmpEQ(env_ptr,
            ConstantPointerNull::get(PointerType::getUnqual(*context)));
        BasicBlock* env_valid = BasicBlock::Create(*context, "env_valid", current_func);
        BasicBlock* env_null = BasicBlock::Create(*context, "env_null", current_func);
        BasicBlock* env_checked = BasicBlock::Create(*context, "env_checked", current_func);

        builder->CreateCondBr(env_is_null, env_null, env_valid);

        // Null env path - 0 captures, but need to get arity and variadic flag from closure
        builder->SetInsertPoint(env_null);
        // Closure structure (eshkol_closure_t from eshkol.h):
        //   func_ptr(8) + env(8) + sexpr_ptr(8) + name(8) + return_type(1)
        //   + input_arity(1) + flags(1) + input_arity_high(1) + hott_type_id(4)
        // Offsets come from the struct itself rather than being written out.
        // Two bytes wide (ESHKOL_CLOSURE_ARITY), so a procedure with more than
        // 255 parameters is matched against its real arity rather than that
        // count modulo 256.
        Value* input_arity_i64 = loadClosureArity(closure_ptr);

        // VARIADIC FIX: Read flags from closure and check for CLOSURE_FLAG_VARIADIC (0x01)
        Value* flags_ptr = builder->CreateGEP(int8_type, closure_ptr,
            ConstantInt::get(int64_type, offsetof(eshkol_closure_t, flags)));
        Value* flags_byte = builder->CreateLoad(int8_type, flags_ptr);
        Value* flags_i64 = builder->CreateZExt(flags_byte, int64_type);
        Value* is_variadic_from_flags = builder->CreateAnd(flags_i64, ConstantInt::get(int64_type, 1)); // CLOSURE_FLAG_VARIADIC
        Value* variadic_bit = builder->CreateShl(is_variadic_from_flags, ConstantInt::get(int64_type, 63));

        // Pack: 0 captures (bits 0-31), input_arity in bits 32-47, variadic in bit 63
        Value* null_env_packed = builder->CreateOr(
            builder->CreateShl(input_arity_i64, ConstantInt::get(int64_type, 32)),
            variadic_bit);
        builder->CreateBr(env_checked);

        // Valid env path - load packed_info from env (offset 0)
        // Packed format: bits 0-31 = num_captures, bits 32-47 = fixed_params, bit 63 = is_variadic
        builder->SetInsertPoint(env_valid);
        Value* packed_info = builder->CreateLoad(int64_type, env_ptr);
        builder->CreateBr(env_checked);

        // Merge paths with phi node
        builder->SetInsertPoint(env_checked);
        PHINode* packed_phi = builder->CreatePHI(int64_type, 2, "packed_info");
        packed_phi->addIncoming(null_env_packed, env_null);
        packed_phi->addIncoming(packed_info, env_valid);

        // Unpack the fields
        Value* num_captures = builder->CreateAnd(packed_phi,
            ConstantInt::get(int64_type, UINT64_C(0xFFFFFFFF)), "num_captures");
        Value* fixed_params = builder->CreateAnd(
            builder->CreateLShr(packed_phi, ConstantInt::get(int64_type, 32)),
            ConstantInt::get(int64_type, 0xFFFF), "fixed_params");
        Value* is_variadic = builder->CreateAnd(
            builder->CreateLShr(packed_phi, ConstantInt::get(int64_type, 63)),
            ConstantInt::get(int64_type, 1), "is_variadic");

        // Load captures base (at offset 8 in env, after packed_info field)
        Value* captures_base = builder->CreateGEP(int8_type, env_ptr,
            ConstantInt::get(int64_type, 8));
        Value* captures_typed = builder->CreateBitCast(captures_base,
            PointerType::getUnqual(*context));

        // One call shape for every closure. The code address in a closure
        // object (closureEntryPoint) is either a body that takes one pointer
        // per capture slot, for at most MAX_CLOSURE_DISPATCH_CAPTURES
        // captures, or an entry function that takes the address of capture
        // slot 0 and forwards every slot address to a larger body. Either way
        // the first capture argument is &captures[0], so the dispatch below --
        // which passes the addresses of the first MAX slots after the user
        // arguments -- enters both with the same call, after the same arity
        // check and rest-list construction. The capture count never selects
        // a path.

        // THE CALL PROTOCOL (SW-216): a procedure is entered only with an
        // argument count its declaration accepts -- exactly fixed_params, or
        // at least fixed_params for a variadic one. Anything else raises one
        // catchable R7RS error with the canonical "Arity mismatch: " wording
        // (eshkol_procedure_call_error). This used to pad a short call with
        // null and silently drop a surplus argument, and a fixed-arity apply
        // had a separate overflow-only refusal; this check replaces both.
        Value* is_variadic_cond = builder->CreateICmpNE(is_variadic,
            ConstantInt::get(int64_type, 0));
        {
            Value* supplied = spread
                ? (full_spread_count ? full_spread_count : spread_count)
                : ConstantInt::get(int64_type, call_args.size());
            Value* bad_count = builder->CreateSelect(is_variadic_cond,
                builder->CreateICmpULT(supplied, fixed_params),
                builder->CreateICmpNE(supplied, fixed_params), "call_arity_bad");
            BasicBlock* arity_bad_bb = BasicBlock::Create(*context, "call_arity_bad", current_func);
            BasicBlock* arity_ok_bb = BasicBlock::Create(*context, "call_arity_ok", current_func);
            builder->CreateCondBr(bad_count, arity_bad_bb, arity_ok_bb);
            builder->SetInsertPoint(arity_bad_bb);
            Value* callee_slot = builder->CreateAlloca(tagged_value_type, nullptr, "call_arity_callee");
            builder->CreateStore(func_result, callee_slot);
            builder->CreateCall(getProcedureCallErrorFunc(),
                {callee_slot, fixed_params, supplied, is_variadic});
            builder->CreateUnreachable();
            builder->SetInsertPoint(arity_ok_bb);
        }
        // A literal fixed lambda cannot enter a variadic arm. Keep the
        // shared arity and capture checks, but omit that entire dispatcher.
        BasicBlock* variadic_bb = fixed_literal ? nullptr :
            BasicBlock::Create(*context, "variadic_closure", current_func);
        BasicBlock* non_variadic_bb = BasicBlock::Create(*context, "non_variadic_closure", current_func);
        if (fixed_literal) builder->CreateBr(non_variadic_bb);
        else builder->CreateCondBr(is_variadic_cond, variadic_bb, non_variadic_bb);
        std::vector<std::pair<BasicBlock*, Value*>> variadic_results;
        // A static call wider than the inline window takes the module-level
        // dispatcher below instead of emitting one arm per fixed arity here.
        // Below this width the arms stay at the call site: their cost is the
        // square of the argument count, which is still small here, and the
        // module needs no dispatcher at all. Above it one dispatcher carries
        // every arity, so the square is paid once per module instead of once
        // per call site.
        //
        // The dispatcher's staging window is the widest FIXED parameter list a
        // value call admits, so a call that passes more arguments than that --
        // a variadic procedure's rest list -- cannot go through it: the window
        // would bound the rest list and the callee would receive a truncated
        // one. Those calls keep the inline arms, whose count is bounded the
        // same way while the rest list is built from the call's own staging
        // array, which is as wide as the call.
        const int kInlineVariadicWindow = 64;
        const bool wide_variadic_call =
            !fixed_literal && !spread && (int)call_args.size() > kInlineVariadicWindow &&
            (int)call_args.size() <= kMaxVariadicFixedArms;

        // ===== VARIADIC PATH: Package extra args into rest list =====

        // A call wider than the inline window hands the whole dispatch to one
        // module-level entry instead of emitting it here. The arms are
        // quadratic in their count -- arm f enters the procedure with f
        // arguments -- so emitting them at every wide call site made the
        // compile cost grow with the square of the argument count; emitted
        // once per module, that cost is paid once, and a wide call site costs
        // one store per argument plus a call.
        if (wide_variadic_call) {
            builder->SetInsertPoint(variadic_bb);
            IRBuilderBase::InsertPoint wide_ip = builder->saveIP();
            BasicBlock& wide_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&wide_entry, wide_entry.begin());
            ArrayType* wide_args_type = ArrayType::get(tagged_value_type, call_args.size());
            Value* wide_args = builder->CreateAlloca(wide_args_type, nullptr, "wide_call_args");
            builder->restoreIP(wide_ip);
            for (size_t i = 0; i < call_args.size(); i++) {
                builder->CreateStore(call_args[i],
                    builder->CreateGEP(wide_args_type, wide_args,
                        {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
            }
            Value* wide_result = builder->CreateCall(
                getOrCreateWideVariadicDispatcher((int)call_args.size()),
                {func_result, wide_args, ConstantInt::get(int64_type, call_args.size())},
                "wide_call_result");
            builder->CreateBr(merge_bb);
            variadic_results.push_back({builder->GetInsertBlock(), wide_result});
        }

        if (!wide_variadic_call && !fixed_literal) {
            // Pre-allocate allocas at function entry to ensure dominance
            IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
            BasicBlock& entry_block = current_func->getEntryBlock();
            builder->SetInsertPoint(&entry_block, entry_block.begin());

            // Create allocas for each arg's car and cdr storage
            std::vector<Value*> arg_ptrs;
            std::vector<Value*> rest_ptrs;
            for (size_t i = 0; i < call_args.size(); i++) {
                arg_ptrs.push_back(builder->CreateAlloca(tagged_value_type, nullptr, "var_arg_ptr"));
                rest_ptrs.push_back(builder->CreateAlloca(tagged_value_type, nullptr, "var_rest_ptr"));
            }
            // Spread mode builds the rest list with a runtime loop instead of an
            // unrolled chain, so it needs one car slot, one accumulator and one
            // index rather than a slot pair per static argument.
            Value* spread_car_slot = nullptr;
            Value* spread_rest_slot = nullptr;
            Value* spread_rest_acc = nullptr;
            Value* spread_rest_idx = nullptr;
            // A static call wider than the unrolled limit builds its rest list
            // with the same runtime loop, reading the arguments from a staging
            // array: an unrolled chain per fixed-arity arm would cost O(N^2)
            // cons sites, and capping the arms at the limit left a closure with
            // more fixed parameters than the limit without an arm to enter.
            const int MAX_VARIADIC_FIXED_LIMIT = 16;
            const bool static_rest_loop =
                !spread && (int)call_args.size() > MAX_VARIADIC_FIXED_LIMIT;
            ArrayType* static_args_type = static_rest_loop
                ? ArrayType::get(tagged_value_type, call_args.size()) : nullptr;
            Value* static_args_array = nullptr;
            if (static_rest_loop) {
                static_args_array = builder->CreateAlloca(static_args_type, nullptr, "var_static_args");
            }
            if (spread || static_rest_loop) {
                spread_car_slot = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_car");
                spread_rest_slot = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_cdr");
                spread_rest_acc = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_rest");
                spread_rest_idx = builder->CreateAlloca(int64_type, nullptr, "var_spread_i");
            }

            // Restore insertion point
            builder->restoreIP(saved_ip);
            builder->SetInsertPoint(variadic_bb);

            // Generate a dispatch table for variadic closure calls. The closure
            // metadata supplies fixed_params dynamically, but the LLVM function
            // type must be concrete. Specialize on fixed_params first so the rest
            // list is built once per fixed-arity arm, then specialize only the
            // final call by capture count.
            // One arm per fixed arity the call can enter: the staging width in
            // spread mode, the argument count for a static call, each bounded by
            // kMaxVariadicFixedArms.
            //
            // The bound is what keeps this dispatch LINEAR in the argument count.
            // Arm f enters the procedure with f arguments and gets its own cached
            // entry thunk, so the arms alone cost O(arms^2) IR; following the
            // argument count without a bound makes a call with tens of thousands
            // of arguments build billions of IR operands. With the bound, a wide
            // call costs one staging store per argument plus a fixed amount of
            // dispatch, and the default arm refuses a procedure whose fixed
            // parameter list is wider than the bound.
            const int max_variadic_fixed = std::min<int>(
                kMaxVariadicFixedArms, spread ? spread->width : (int)call_args.size());

            /* Spread mode: build the rest list ONCE, with a runtime loop bounded
             * below by the runtime `fixed_params`, instead of an unrolled cons chain
             * per fixed-arity arm. Arm f is reached only when fixed_params == f, so
             * a list consed from slots [fixed_params, count) is exactly the list
             * that arm's unrolled chain would have produced — same elements, same
             * order, built back to front the same way. Emitting it once is also what
             * keeps the arm count from multiplying the cons chains: the unrolled
             * form costs O(width²) cons sites per call.
             */
            Value* spread_rest_list = nullptr;
            if (spread && spread->list_int) {
                // Preserve the complete source list.  Advance exactly the
                // runtime fixed prefix; the resulting tagged pointer is already
                // the proper rest list and must not be rebuilt through the
                // bounded staging array.
                Value* cursor_ptr = builder->CreateAlloca(int64_type, nullptr, "var_list_cursor");
                Value* cursor_i = builder->CreateAlloca(int64_type, nullptr, "var_list_i");
                builder->CreateStore(spread->list_int, cursor_ptr);
                builder->CreateStore(ConstantInt::get(int64_type, 0), cursor_i);
                BasicBlock* skip_cond = BasicBlock::Create(*context, "var_list_skip_cond", current_func);
                BasicBlock* skip_body = BasicBlock::Create(*context, "var_list_skip_body", current_func);
                BasicBlock* skip_done = BasicBlock::Create(*context, "var_list_skip_done", current_func);
                builder->CreateBr(skip_cond);
                builder->SetInsertPoint(skip_cond);
                Value* skip_cursor = builder->CreateLoad(int64_type, cursor_ptr);
                Value* skip_index = builder->CreateLoad(int64_type, cursor_i);
                Value* can_skip = builder->CreateAnd(
                    builder->CreateICmpULT(skip_index, fixed_params),
                    builder->CreateICmpNE(skip_cursor, ConstantInt::get(int64_type, 0)));
                builder->CreateCondBr(can_skip, skip_body, skip_done);
                builder->SetInsertPoint(skip_body);
                Value* skip_cons = builder->CreateIntToPtr(skip_cursor, builder->getPtrTy());
                Value* skip_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
                    {skip_cons, ConstantInt::getTrue(*context)});
                builder->CreateStore(skip_next, cursor_ptr);
                builder->CreateStore(builder->CreateAdd(skip_index, ConstantInt::get(int64_type, 1)), cursor_i);
                builder->CreateBr(skip_cond);
                builder->SetInsertPoint(skip_done);
                Value* tail_ptr = builder->CreateLoad(int64_type, cursor_ptr);
                Value* tail_heap = packPtrToTaggedValue(tail_ptr, ESHKOL_VALUE_HEAP_PTR);
                Value* tail_null = packPtrToTaggedValue(
                    ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                spread_rest_list = builder->CreateSelect(
                    builder->CreateICmpEQ(tail_ptr, ConstantInt::get(int64_type, 0)),
                    tail_null, tail_heap, "var_list_tail");
            } else if (spread || static_rest_loop) {
                ArrayType* rest_src_type = spread ? spread_args_type : static_args_type;
                Value* rest_src = spread ? spread->args_ptr : static_args_array;
                Value* rest_src_count = spread
                    ? spread_count : ConstantInt::get(int64_type, call_args.size());
                if (static_rest_loop) {
                    for (size_t i = 0; i < call_args.size(); i++) {
                        builder->CreateStore(call_args[i], builder->CreateGEP(static_args_type,
                            static_args_array,
                            {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
                    }
                }
                Value* null_rest = packPtrToTaggedValue(
                    ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                builder->CreateStore(null_rest, spread_rest_acc);
                builder->CreateStore(
                    builder->CreateSub(rest_src_count, ConstantInt::get(int64_type, 1)),
                    spread_rest_idx);

                BasicBlock* rest_cond = BasicBlock::Create(*context, "var_spread_rest_cond", current_func);
                BasicBlock* rest_body = BasicBlock::Create(*context, "var_spread_rest_body", current_func);
                BasicBlock* rest_done = BasicBlock::Create(*context, "var_spread_rest_done", current_func);
                builder->CreateBr(rest_cond);

                builder->SetInsertPoint(rest_cond);
                Value* rest_i = builder->CreateLoad(int64_type, spread_rest_idx);
                // Signed: the index walks down to fixed_params - 1, and count may be 0.
                builder->CreateCondBr(builder->CreateICmpSGE(rest_i, fixed_params),
                                      rest_body, rest_done);

                builder->SetInsertPoint(rest_body);
                Value* rest_arena = getArenaPtr();
                Value* rest_cons = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {rest_arena});
                ctx_->emitConstructorAllocationCheck(rest_cons);
                Value* rest_elem = builder->CreateLoad(tagged_value_type,
                    builder->CreateGEP(rest_src_type, rest_src,
                        {ConstantInt::get(int64_type, 0), rest_i}));
                builder->CreateStore(rest_elem, spread_car_slot);
                builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                    {rest_cons, ConstantInt::get(int1_type, 0), spread_car_slot});
                builder->CreateStore(builder->CreateLoad(tagged_value_type, spread_rest_acc),
                                     spread_rest_slot);
                builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                    {rest_cons, ConstantInt::get(int1_type, 1), spread_rest_slot});
                builder->CreateStore(
                    packPtrToTaggedValue(builder->CreatePtrToInt(rest_cons, int64_type),
                                         ESHKOL_VALUE_HEAP_PTR),
                    spread_rest_acc);
                builder->CreateStore(builder->CreateSub(rest_i, ConstantInt::get(int64_type, 1)),
                                     spread_rest_idx);
                builder->CreateBr(rest_cond);

                builder->SetInsertPoint(rest_done);
                spread_rest_list = builder->CreateLoad(tagged_value_type, spread_rest_acc,
                                                       "var_spread_rest_list");
            }
            BasicBlock* variadic_switch_default = BasicBlock::Create(*context, "var_cap_default", current_func);
            SwitchInst* var_fixed_sw = builder->CreateSwitch(
                fixed_params,
                variadic_switch_default,
                max_variadic_fixed + 1);

            for (int fixed_count = 0; fixed_count <= max_variadic_fixed; fixed_count++) {
                BasicBlock* fixed_bb = BasicBlock::Create(*context,
                    "var_fixed_" + std::to_string(fixed_count), current_func);
                var_fixed_sw->addCase(ConstantInt::get(int64_type, fixed_count), fixed_bb);
                builder->SetInsertPoint(fixed_bb);

                Value* rest_list = spread_rest_list;
                if (!spread && !static_rest_loop) {
                    rest_list = packPtrToTaggedValue(
                        ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                    for (int64_t i = (int64_t)call_args.size() - 1; i >= fixed_count; i--) {
                        Value* arena_ptr = getArenaPtr();
                        Value* cons_cell = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
                        ctx_->emitConstructorAllocationCheck(cons_cell);

                        builder->CreateStore(call_args[(size_t)i], arg_ptrs[(size_t)i]);
                        builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                            {cons_cell, ConstantInt::get(int1_type, 0), arg_ptrs[(size_t)i]});

                        builder->CreateStore(rest_list, rest_ptrs[(size_t)i]);
                        builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                            {cons_cell, ConstantInt::get(int1_type, 1), rest_ptrs[(size_t)i]});

                        Value* cons_int = builder->CreatePtrToInt(cons_cell, int64_type);
                        rest_list = packPtrToTaggedValue(cons_int, ESHKOL_VALUE_HEAP_PTR);
                    }
                }

                const auto& supplied = spread ? spread_arg_vals : call_args;
                std::vector<Value*> user_args(supplied.begin(), supplied.begin() + fixed_count);
                user_args.push_back(rest_list);
                Value* result = codegenClosureEntryCall(actual_func_ptr, captures_typed,
                                                        num_captures, user_args);
                builder->CreateBr(merge_bb);
                variadic_results.push_back({builder->GetInsertBlock(), result});
            }

            builder->SetInsertPoint(variadic_switch_default);
            if (spread) {
                // Same refusal as the fixed-arity path: more fixed parameters
                // than this window has arms for.
                emitSpreadTooWideRaise(spread->width);
            } else {
                // The arity check above has already refused a call that supplies
                // fewer than fixed_params arguments, so the only way here is a
                // declared fixed parameter list wider than the ceiling. Refuse it
                // loudly; this arm used to yield tagged null, which gave the
                // caller a wrong answer with no diagnostic.
                ctx_->emitRaise(("call: the procedure declares more than " +
                                 std::to_string(kMaxVariadicFixedArms) +
                                 " fixed parameters before its rest parameter, "
                                 "more than a call through a procedure value "
                                 "dispatches on").c_str());
            }
        }

        // ===== NON-VARIADIC PATH: Call as before =====
        // (Capture-count overflow is already rejected by the shared guard before
        // the variadic/non-variadic split above.)
        builder->SetInsertPoint(non_variadic_bb);

        // Argument count already validated by the call protocol check above.

        // ARITY MISMATCH FIX (x86_64 crash prevention):
        // When call_args.size() < fixed_params, we need to pad with undefined values.
        // This happens when a closure is called with fewer arguments than it expects,
        // which is common in Y-combinator patterns like: (self) where self expects 1 arg.
        // On ARM64 this "works" due to ABI differences, but crashes on x86_64.

        // Pre-allocate padded argument array at function entry
        // Note: Keep this small to avoid generating too many switch cases.
        // Correct calls only need the static call-site arity; the extra cushion
        // preserves the existing partial-application/Y-combinator padding path
        // without emitting the full 16x32 worst-case matrix at every call site.
        const int MAX_CALL_ARGS_LIMIT = 16;
        // Spread mode dispatches over the caller's staging width, so its arms
        // cover every arity the caller can pass — the static cushion below is
        // for call sites whose argument count is fixed.
        // A static call site passes exactly call_args.size() values, so its
        // arms must reach that count whatever it is: the cushion is a lower
        // bound for padding, never an upper bound on the arguments a call
        // carries. Clamping a 17-argument call to 16 called the entry with
        // one argument short.
        const int max_call_args = spread
            ? spread->width
            : std::max<int>((int)call_args.size(),
                            std::min<int>(MAX_CALL_ARGS_LIMIT,
                                          std::max<int>((int)call_args.size(), 4)));
        // The dispatch count is max(fixed parameters, static argument count),
        // so arms below the static count can never be selected.
        const int first_arg_arm = spread ? 0 : (int)call_args.size();
        ArrayType* padded_args_type = ArrayType::get(tagged_value_type, max_call_args);
        Value* padded_args_array = nullptr;
        if (spread) {
            // The caller already provided the array, already padded with tagged
            // null past the live count.
            padded_args_array = spread->args_ptr;
        } else {
            IRBuilderBase::InsertPoint saved_ip_nonvar = builder->saveIP();
            BasicBlock& nonvar_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&nonvar_entry, nonvar_entry.begin());

            // Alloca array for padded arguments
            padded_args_array = builder->CreateAlloca(padded_args_type, nullptr, "padded_args");

            builder->restoreIP(saved_ip_nonvar);

            // Store actual call_args into array
            for (size_t i = 0; i < call_args.size() && i < (size_t)max_call_args; i++) {
                Value* slot_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                builder->CreateStore(call_args[i], slot_ptr);
            }

            // Fill remaining slots with undefined (null) values for arity mismatch handling
            Value* undef_val = packNullToTaggedValue();
            for (size_t i = call_args.size(); i < (size_t)max_call_args; i++) {
                Value* slot_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                builder->CreateStore(undef_val, slot_ptr);
            }
        }

        // Determine actual arg count to use: max(argument count, fixed_params).
        // Spread mode's argument count is a runtime value; everything downstream
        // already treats this as one.
        Value* call_args_count = spread
            ? (full_spread_count ? full_spread_count : spread_count)
            : ConstantInt::get(int64_type, call_args.size());
        Value* use_fixed = builder->CreateICmpUGT(fixed_params, call_args_count);
        Value* actual_arg_count = builder->CreateSelect(use_fixed, fixed_params, call_args_count,
            "actual_arg_count");

        // Clamp to this call site's emitted argument arms to prevent overflow
        Value* is_overflow = builder->CreateICmpUGT(actual_arg_count,
            ConstantInt::get(int64_type, max_call_args));
        if (spread) {
            // A procedure declaring more parameters than the staging window
            // has arms for cannot be entered from here; clamping would enter
            // it with too few arguments.
            BasicBlock* wide_bb = BasicBlock::Create(*context, "spread_too_wide", current_func);
            BasicBlock* fits_bb = BasicBlock::Create(*context, "spread_fits", current_func);
            builder->CreateCondBr(is_overflow, wide_bb, fits_bb);
            builder->SetInsertPoint(wide_bb);
            emitSpreadTooWideRaise(spread->width);
            builder->SetInsertPoint(fits_bb);
        }
        Value* clamped_arg_count = builder->CreateSelect(is_overflow,
            ConstantInt::get(int64_type, max_call_args), actual_arg_count);

        // Load the padded arguments in the common predecessor of the arity arms.
        std::vector<Value*> hoisted_arg_vals;
        if (spread) {
            // Already loaded once, before the variadic split, so both dispatches
            // share them.
            hoisted_arg_vals = spread_arg_vals;
        } else {
            hoisted_arg_vals.reserve((size_t)max_call_args);
            for (int i = 0; i < max_call_args; i++) {
                Value* arg_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                hoisted_arg_vals.push_back(builder->CreateLoad(tagged_value_type, arg_ptr));
            }
        }
        BasicBlock* nonvar_switch_default = BasicBlock::Create(*context, "cap_default", current_func);
        SwitchInst* sw = builder->CreateSwitch(clamped_arg_count, nonvar_switch_default,
            max_call_args + 1 - first_arg_arm);

        for (int arg_count = first_arg_arm; arg_count <= max_call_args; arg_count++) {
            BasicBlock* case_bb = BasicBlock::Create(*context,
                "args_" + std::to_string(arg_count), current_func);
            sw->addCase(ConstantInt::get(int64_type, arg_count), case_bb);

            builder->SetInsertPoint(case_bb);

            std::vector<Value*> user_args(hoisted_arg_vals.begin(), hoisted_arg_vals.begin() + arg_count);
            Value* result = codegenClosureEntryCall(actual_func_ptr, captures_typed,
                                                    num_captures, user_args);
            builder->CreateBr(merge_bb);
            results.push_back({builder->GetInsertBlock(), result});
        }

        // Default for an argument count outside the emitted arms.
        builder->SetInsertPoint(nonvar_switch_default);
        Value* default_result = packNullToTaggedValue();
        builder->CreateBr(merge_bb);
        results.push_back({nonvar_switch_default, default_result});

        // Combine variadic_results with results for the merge
        for (auto& p : variadic_results) {
            results.push_back(p);
        }

        // DIRECT PATH: Check if callable, otherwise return value as-is
        // This handles Y combinator patterns where non-functions may be "called"
        builder->SetInsertPoint(direct_bb);

        // NON-CALLABLE FIX: Check if this is actually a callable type
        // Only INT64 (function pointer) and LAMBDA_SEXPR should be called directly
        // CONS_PTR, STRING_PTR, NULL, BOOL, DOUBLE etc. should be returned as-is
        // A number is never a procedure: an integer operand used to be called
        // as a raw function pointer and fault at its own value (SW-204).
        Value* is_callable = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        BasicBlock* do_direct_call = BasicBlock::Create(*context, "do_direct_call", current_func);
        BasicBlock* return_as_is = BasicBlock::Create(*context, "return_as_is", current_func);
        builder->CreateCondBr(is_callable, do_direct_call, return_as_is);

        // A value that is not a procedure is never "called" into a result
        // (SW-204): applying it is a catchable R7RS error.
        builder->SetInsertPoint(return_as_is);
        {
            Value* callee_slot = builder->CreateAlloca(tagged_value_type, nullptr, "call_nonproc_callee");
            builder->CreateStore(func_result, callee_slot);
            builder->CreateCall(getProcedureCallErrorFunc(),
                {callee_slot, ConstantInt::get(int64_type, -1),
                 spread ? (full_spread_count ? full_spread_count : spread_count)
                        : ConstantInt::get(int64_type, call_args.size()),
                 ConstantInt::get(int64_type, 0)});
            builder->CreateUnreachable();
        }

        // Actually call the function pointer
        builder->SetInsertPoint(do_direct_call);
        Value* direct_func_ptr_i64 = unpackInt64FromTaggedValue(func_result);
        Value* direct_func_ptr = builder->CreateIntToPtr(direct_func_ptr_i64, PointerType::getUnqual(*context));

        // A raw function pointer has no closure metadata to read, so the call
        // shape is the argument count itself: static here, and in spread mode a
        // runtime count, which needs the same one-arm-per-count dispatch as the
        // closure path above.
        std::vector<std::pair<BasicBlock*, Value*>> direct_results;
        if (spread) {
            BasicBlock* direct_default = BasicBlock::Create(*context, "do_direct_default", current_func);
            SwitchInst* direct_sw = builder->CreateSwitch(spread_count, direct_default,
                max_call_args + 1);
            for (int arg_count = 0; arg_count <= max_call_args; arg_count++) {
                BasicBlock* arm = BasicBlock::Create(*context,
                    "do_direct_args_" + std::to_string(arg_count), current_func);
                direct_sw->addCase(ConstantInt::get(int64_type, arg_count), arm);
                builder->SetInsertPoint(arm);
                std::vector<Value*> direct_args(spread_arg_vals.begin(),
                                                spread_arg_vals.begin() + arg_count);
                std::vector<Type*> direct_types((size_t)arg_count, tagged_value_type);
                Value* r = builder->CreateCall(
                    FunctionType::get(tagged_value_type, direct_types, false),
                    direct_func_ptr, direct_args);
                builder->CreateBr(merge_bb);
                direct_results.push_back({builder->GetInsertBlock(), r});
            }
            builder->SetInsertPoint(direct_default);
            direct_results.push_back({direct_default, packNullToTaggedValue()});
            builder->CreateBr(merge_bb);
        } else {
            std::vector<Type*> direct_param_types(call_args.size(), tagged_value_type);
            FunctionType* direct_func_type = FunctionType::get(tagged_value_type, direct_param_types, false);

            Value* direct_result = builder->CreateCall(direct_func_type, direct_func_ptr, call_args);
            builder->CreateBr(merge_bb);
            direct_results.push_back({builder->GetInsertBlock(), direct_result});
        }

        // MERGE: PHI node to select result from all paths
        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type,
                                          results.size() + direct_results.size()
                                              + (parameter_dispatch ? 1 : 0),
                                          "call_result");
        for (auto& [bb, val] : results) {
            phi->addIncoming(val, bb);
        }
        for (auto& [bb, val] : direct_results) {
            phi->addIncoming(val, bb);
        }
        if (parameter_dispatch) {
            phi->addIncoming(ensureTaggedValue(parameter_result), parameter_exit_bb);
        }

        return phi;
    }

bool EshkolLLVMCodeGen::checkProcedureParameterCount(uint64_t num_params, const char* name) {
        if (num_params <= (uint64_t)kMaxProcedureParameters) return true;
        // One wording for every engine and both declaration forms: a program
        // refused here is refused by the bytecode compiler in the same terms.
        eshkol_error_at(
            g_source_filepath.empty() ? nullptr : g_source_filepath.c_str(),
            current_source_line, current_source_column,
            g_source_text.empty() ? nullptr : g_source_text.c_str(),
            "A procedure takes at most %d parameters; %s declares %llu",
            kMaxProcedureParameters, name ? name : "this procedure",
            (unsigned long long)num_params);
        markFatalCodegenError();
        return false;
    }

Value* EshkolLLVMCodeGen::loadClosureArity(Value* closure_ptr) {
        auto byte_at = [&](size_t offset) {
            return builder->CreateZExt(
                builder->CreateLoad(int8_type,
                    builder->CreateGEP(int8_type, closure_ptr,
                                       ConstantInt::get(int64_type, offset))),
                int64_type);
        };
        return builder->CreateOr(
            byte_at(offsetof(eshkol_closure_t, input_arity)),
            builder->CreateShl(byte_at(offsetof(eshkol_closure_t, input_arity_high)),
                               ConstantInt::get(int64_type, 8)),
            "closure_arity");
    }

Function* EshkolLLVMCodeGen::getOrCreateWideVariadicDispatcher(int args_at_this_site) {
        const char* name = "__eshkol_wide_variadic_call";
        FunctionType* type = FunctionType::get(
            tagged_value_type, {tagged_value_type, ptr_type, int64_type}, false);
        if (Function* existing = module->getFunction(name)) {
            // The body is emitted at module finalisation, by which time every
            // wide site has been counted. If one is ever defined earlier, a
            // site wider than the width it was built with cannot be
            // dispatched through it: compare against the width recorded at
            // definition, not the running maximum, or the check can never
            // fire.
            if (!existing->isDeclaration() &&
                std::min(kMaxVariadicFixedArms, args_at_this_site) >
                    wide_variadic_defined_width_) {
                eshkol_error("wide-call dispatcher was defined for %d arguments, "
                             "too narrow for a call passing %d",
                             wide_variadic_defined_width_, args_at_this_site);
                markFatalCodegenError();
                return nullptr;
            }
            wide_variadic_max_args_ = std::max(wide_variadic_max_args_, args_at_this_site);
            return existing->getFunctionType() == type ? existing : nullptr;
        }
        wide_variadic_max_args_ = std::max(wide_variadic_max_args_, args_at_this_site);
        // Declared here, defined by finalizeWideVariadicDispatcher() once the
        // module's widest call is known: the arms it needs are quadratic in
        // their count, so a module whose widest call is a hundred arguments
        // must not pay for the arms a two-hundred-argument call would need.
        Function* dispatcher = Function::Create(type, Function::InternalLinkage, name,
                                                module.get());
        dispatcher->addFnAttr(Attribute::NoInline);
        dispatcher->getArg(0)->setName("procedure");
        dispatcher->getArg(1)->setName("argv");
        dispatcher->getArg(2)->setName("argc");
        return dispatcher;
    }

Function* EshkolLLVMCodeGen::getOrCreateWideApplyDispatcher() {
        const char* name = "__eshkol_wide_apply_call";
        FunctionType* type = FunctionType::get(
            tagged_value_type,
            {tagged_value_type, ptr_type, int64_type, int64_type}, false);
        if (Function* existing = module->getFunction(name)) {
            return existing->getFunctionType() == type ? existing : nullptr;
        }
        Function* dispatcher = Function::Create(type, Function::InternalLinkage, name,
                                                module.get());
        dispatcher->addFnAttr(Attribute::NoInline);
        dispatcher->getArg(0)->setName("procedure");
        dispatcher->getArg(1)->setName("argv");
        dispatcher->getArg(2)->setName("argc");
        dispatcher->getArg(3)->setName("list");

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());
        Function* prev_function = current_function;
        current_function = dispatcher;

        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", dispatcher));
        // The staging window carries the fixed arguments an arm needs -- no
        // procedure has more fixed parameters than a value call dispatches on
        // -- while the REST list is the original list's own tail, advanced
        // past that procedure's fixed count. Nothing is copied twice and
        // nothing is dropped, however long the list is.
        ArrayType* staging = ArrayType::get(tagged_value_type, kMaxVariadicFixedArms);
        Value* argv = builder->CreatePointerCast(dispatcher->getArg(1),
                                                 PointerType::getUnqual(staging));
        Value* argc = dispatcher->getArg(2);
        Value* staged = builder->CreateSelect(
            builder->CreateICmpUGT(argc, ConstantInt::get(int64_type, kMaxVariadicFixedArms)),
            ConstantInt::get(int64_type, kMaxVariadicFixedArms), argc, "staged_count");
        ClosureSpreadArgs spread{argv, staged, kMaxVariadicFixedArms,
                                 dispatcher->getArg(3), argc};
        Value* result = codegenClosureCall(dispatcher->getArg(0), {}, "apply-list",
                                           false, &spread);
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRet(result ? result : packNullToTaggedValue());
        }

        current_function = prev_function;
        builder->SetCurrentDebugLocation(saved_debug_loc);
        return dispatcher;
    }

void EshkolLLVMCodeGen::finalizeWideVariadicDispatcher() {
        Function* dispatcher = module->getFunction("__eshkol_wide_variadic_call");
        if (!dispatcher || !dispatcher->isDeclaration()) return;
        const int width = std::min(kMaxVariadicFixedArms,
                                   std::max(1, wide_variadic_max_args_));
        wide_variadic_defined_width_ = width;

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());
        Function* prev_function = current_function;
        current_function = dispatcher;

        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", dispatcher));
        // The staging array the caller filled, addressed as the widest call in
        // this module; `argc` says how much of it is live, and the spread path
        // reads no further.
        ArrayType* staging = ArrayType::get(tagged_value_type, width);
        Value* args_ptr = builder->CreatePointerCast(dispatcher->getArg(1),
                                                     PointerType::getUnqual(staging));
        ClosureSpreadArgs spread{args_ptr, dispatcher->getArg(2), width,
                                 nullptr, dispatcher->getArg(2)};
        Value* result = codegenClosureCall(dispatcher->getArg(0), {}, "wide-variadic-call",
                                           false, &spread);
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRet(result ? result : packNullToTaggedValue());
        }

        current_function = prev_function;
        builder->SetCurrentDebugLocation(saved_debug_loc);
    }

Value* EshkolLLVMCodeGen::requireListArgument(Value* list, const char* who) {
        if (!list) return list;
        // One predicate decides what a list is, in the runtime, for every
        // caller: it accepts both cons tags, null-checks the header before
        // reading it, and raises naming the procedure. The walkers below treat
        // a cursor that is not a cons as the end of their input, so without
        // this a non-list argument either answers silently or is walked as a
        // cons address.
        Value* tagged = ensureTaggedValue(list);
        Value* slot = builder->CreateAlloca(tagged_value_type, nullptr, "list_arg_check");
        builder->CreateStore(tagged, slot);
        Function* check = module->getFunction("eshkol_require_list_argument");
        if (!check) {
            check = Function::Create(
                FunctionType::get(void_type, {ptr_type, ptr_type}, false),
                Function::ExternalLinkage, "eshkol_require_list_argument", module.get());
        }
        builder->CreateCall(check, {slot, builder->CreateGlobalString(who ? who : "iteration")});
        return list;
    }

void EshkolLLVMCodeGen::emitSpreadTooWideRaise(int width) {
        // Reached by apply and by any other call through a procedure value, so
        // the wording names neither.
        ctx_->emitRaise(("call: the procedure declares more than " + std::to_string(width) +
                         " fixed parameters, more than a call through a procedure "
                         "value dispatches on; call it by name").c_str());
    }

Value* EshkolLLVMCodeGen::codegenClosureSpreadCall(Value* closure, Value* slots, Value* count, int width) {
        Function* function = builder->GetInsertBlock()->getParent();
        BasicBlock* empty = BasicBlock::Create(*context, "spread_empty", function);
        BasicBlock* nonempty = BasicBlock::Create(*context, "spread_nonempty", function);
        BasicBlock* done = BasicBlock::Create(*context, "spread_done", function);
        builder->CreateCondBr(builder->CreateICmpEQ(count, ConstantInt::get(int64_type, 0)),
                              empty, nonempty);
        builder->SetInsertPoint(empty);
        Value* empty_result = codegenClosureCall(closure, {}, "apply");
        BasicBlock* empty_exit = builder->GetInsertBlock();
        builder->CreateBr(done);
        builder->SetInsertPoint(nonempty);
        ClosureSpreadArgs spread{slots, count, width};
        Value* spread_result = codegenClosureCall(closure, {}, "apply", true, &spread);
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(done);
        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "spread_result");
        result->addIncoming(empty_result, empty_exit);
        result->addIncoming(spread_result, spread_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenClosureListCall(Value* closure, Value* list_int) {
        constexpr int PREFIX_WINDOW = 16;
        Function* function = builder->GetInsertBlock()->getParent();
        BasicBlock* pre = builder->GetInsertBlock();
        BasicBlock* empty_call = BasicBlock::Create(*context, "apply_list_empty", function);
        BasicBlock* nonempty_call = BasicBlock::Create(*context, "apply_list_nonempty", function);
        BasicBlock* merge_call = BasicBlock::Create(*context, "apply_list_merge", function);
        builder->CreateCondBr(builder->CreateICmpEQ(list_int, ConstantInt::get(int64_type, 0)),
                              empty_call, nonempty_call);
        builder->SetInsertPoint(empty_call);
        Value* empty_result = codegenClosureCall(closure, {}, "apply-list-empty");
        BasicBlock* empty_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);
        builder->SetInsertPoint(nonempty_call);
        ArrayType* args_type = ArrayType::get(tagged_value_type, PREFIX_WINDOW);
        IRBuilderBase::InsertPoint saved = builder->saveIP();
        builder->SetInsertPoint(&function->getEntryBlock(), function->getEntryBlock().begin());
        Value* args = builder->CreateAlloca(args_type, nullptr, "apply_list_prefix");
        Value* total_ptr = builder->CreateAlloca(int64_type, nullptr, "apply_list_total");
        Value* tail_ptr = builder->CreateAlloca(int64_type, nullptr, "apply_list_tail");
        builder->restoreIP(saved);
        builder->CreateStore(Constant::getNullValue(args_type), args);
        BasicBlock* cond = BasicBlock::Create(*context, "apply_list_cond", function);
        BasicBlock* body = BasicBlock::Create(*context, "apply_list_body", function);
        BasicBlock* done = BasicBlock::Create(*context, "apply_list_done", function);
        pre = builder->GetInsertBlock();
        builder->CreateBr(cond);
        builder->SetInsertPoint(cond);
        PHINode* i = builder->CreatePHI(int64_type, 2, "apply_list_i");
        PHINode* cur = builder->CreatePHI(int64_type, 2, "apply_list_cur");
        i->addIncoming(ConstantInt::get(int64_type, 0), pre);
        cur->addIncoming(list_int, pre);
        Value* keep = builder->CreateAnd(
            builder->CreateICmpULT(i, ConstantInt::get(int64_type, PREFIX_WINDOW)),
            builder->CreateICmpNE(cur, ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(keep, body, done);
        builder->SetInsertPoint(body);
        Value* cell = builder->CreateIntToPtr(cur, builder->getPtrTy());
        Value* elem = extractConsCarAsTaggedValue(cell);
        builder->CreateStore(elem, builder->CreateGEP(args_type, args,
            {ConstantInt::get(int64_type, 0), i}));
        Value* next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {cell, ConstantInt::getTrue(*context)});
        Value* next_i = builder->CreateAdd(i, ConstantInt::get(int64_type, 1));
        BasicBlock* back = builder->GetInsertBlock();
        builder->CreateBr(cond);
        i->addIncoming(next_i, back);
        cur->addIncoming(next, back);
        builder->SetInsertPoint(done);
        // Count the complete proper list separately from the bounded prefix;
        // fixed-arity dispatch must observe overflow instead of mistaking a
        // 256-element list for a 16-element call.
        builder->CreateStore(i, total_ptr);
        builder->CreateStore(cur, tail_ptr);
        BasicBlock* total_cond = BasicBlock::Create(*context, "apply_list_total_cond", function);
        BasicBlock* total_body = BasicBlock::Create(*context, "apply_list_total_body", function);
        BasicBlock* total_done = BasicBlock::Create(*context, "apply_list_total_done", function);
        builder->CreateBr(total_cond);
        builder->SetInsertPoint(total_cond);
        Value* total_cur = builder->CreateLoad(int64_type, tail_ptr);
        builder->CreateCondBr(builder->CreateICmpNE(total_cur, ConstantInt::get(int64_type, 0)), total_body, total_done);
        builder->SetInsertPoint(total_body);
        Value* total_cell = builder->CreateIntToPtr(total_cur, builder->getPtrTy());
        Value* total_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {total_cell, ConstantInt::getTrue(*context)});
        builder->CreateStore(total_next, tail_ptr);
        Value* total_old = builder->CreateLoad(int64_type, total_ptr);
        builder->CreateStore(builder->CreateAdd(total_old, ConstantInt::get(int64_type, 1)), total_ptr);
        builder->CreateBr(total_cond);
        builder->SetInsertPoint(total_done);
        Value* total = builder->CreateLoad(int64_type, total_ptr);

        // A list longer than the inline window may be the fixed arguments of a
        // procedure that declares more of them than this window has arms for.
        // Those go through the module's one dispatcher, which carries an arm
        // for every arity a value call admits: without it, applying a
        // procedure of twenty parameters to twenty arguments raised, while
        // calling the same procedure directly, or by name, passed them.
        BasicBlock* wide_bb = BasicBlock::Create(*context, "apply_list_wide", function);
        BasicBlock* narrow_bb = BasicBlock::Create(*context, "apply_list_narrow", function);
        Value* wide_enough =
            builder->CreateICmpUGT(total, ConstantInt::get(int64_type, PREFIX_WINDOW));
        builder->CreateCondBr(wide_enough, wide_bb, narrow_bb);

        builder->SetInsertPoint(wide_bb);
        // The dispatcher reads an arm's fixed arguments from one staging array
        // as wide as the arities it dispatches on, so that prefix is copied
        // into one here; the list itself travels with it, and a variadic
        // procedure's rest list is that list's own tail past its fixed count.
        // A list longer than the window therefore costs nothing extra and
        // loses nothing.
        ArrayType* wide_type = ArrayType::get(tagged_value_type, kMaxVariadicFixedArms);
        IRBuilderBase::InsertPoint wide_saved = builder->saveIP();
        builder->SetInsertPoint(&function->getEntryBlock(), function->getEntryBlock().begin());
        Value* wide_args = builder->CreateAlloca(wide_type, nullptr, "apply_list_wide_args");
        builder->restoreIP(wide_saved);
        builder->CreateStore(Constant::getNullValue(wide_type), wide_args);
        BasicBlock* wide_cond = BasicBlock::Create(*context, "apply_wide_cond", function);
        BasicBlock* wide_body = BasicBlock::Create(*context, "apply_wide_body", function);
        BasicBlock* wide_call = BasicBlock::Create(*context, "apply_wide_call", function);
        BasicBlock* wide_pre = builder->GetInsertBlock();
        builder->CreateBr(wide_cond);
        builder->SetInsertPoint(wide_cond);
        PHINode* wide_i = builder->CreatePHI(int64_type, 2, "apply_wide_i");
        PHINode* wide_cur = builder->CreatePHI(int64_type, 2, "apply_wide_cur");
        wide_i->addIncoming(ConstantInt::get(int64_type, 0), wide_pre);
        wide_cur->addIncoming(list_int, wide_pre);
        // Stage only what an arm can read: the window's width, or the whole
        // list when it is shorter.
        Value* wide_staged_limit = builder->CreateSelect(
            builder->CreateICmpUGT(total,
                ConstantInt::get(int64_type, kMaxVariadicFixedArms)),
            ConstantInt::get(int64_type, kMaxVariadicFixedArms), total);
        builder->CreateCondBr(
            builder->CreateAnd(builder->CreateICmpULT(wide_i, wide_staged_limit),
                               builder->CreateICmpNE(wide_cur,
                                   ConstantInt::get(int64_type, 0))),
            wide_body, wide_call);
        builder->SetInsertPoint(wide_body);
        Value* wide_cell = builder->CreateIntToPtr(wide_cur, builder->getPtrTy());
        builder->CreateStore(extractConsCarAsTaggedValue(wide_cell),
            builder->CreateGEP(wide_type, wide_args,
                {ConstantInt::get(int64_type, 0), wide_i}));
        Value* wide_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {wide_cell, ConstantInt::getTrue(*context)});
        // Both incoming values are built before the branch: an instruction
        // created afterwards would land past the block's terminator.
        Value* wide_next_i = builder->CreateAdd(wide_i, ConstantInt::get(int64_type, 1));
        BasicBlock* wide_back = builder->GetInsertBlock();
        builder->CreateBr(wide_cond);
        wide_i->addIncoming(wide_next_i, wide_back);
        wide_cur->addIncoming(wide_next, wide_back);
        builder->SetInsertPoint(wide_call);
        Value* wide_result = builder->CreateCall(
            getOrCreateWideApplyDispatcher(),
            {ensureTaggedValue(closure), wide_args, total, list_int},
            "apply_wide_result");
        BasicBlock* wide_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);

        builder->SetInsertPoint(narrow_bb);
        ClosureSpreadArgs spread{args, i, PREFIX_WINDOW, list_int, total};
        Value* spread_result = codegenClosureCall(closure, {}, "apply-list", true, &spread);
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);
        builder->SetInsertPoint(merge_call);
        PHINode* result = builder->CreatePHI(tagged_value_type, 3, "apply_list_result");
        result->addIncoming(empty_result, empty_exit);
        result->addIncoming(spread_result, spread_exit);
        result->addIncoming(wide_result, wide_exit);
        return result;
    }

Function* EshkolLLVMCodeGen::getOrCreateGradSpreadHelper() {
        const char* helper_name = "__eshkol_ad_gradient_spread_call";
        if (Function* existing = module->getFunction(helper_name)) {
            return existing;
        }

        // (closure, whole-point vector, dual-element array, declared arity)
        FunctionType* helper_type = FunctionType::get(
            tagged_value_type,
            {tagged_value_type, tagged_value_type, PointerType::getUnqual(*context), int64_type},
            false);
        // Module-local: the only callers are this module's gradient sites, so it
        // never needs to be a discardable-or-not linkonce/weak definition.
        Function* helper = Function::Create(helper_type, Function::InternalLinkage,
                                           helper_name, module.get());
        Value* closure_arg = helper->getArg(0);
        Value* vector_arg = helper->getArg(1);
        Value* elems_arg = helper->getArg(2);
        Value* arity_arg = helper->getArg(3);
        closure_arg->setName("closure");
        vector_arg->setName("point_vector");
        elems_arg->setName("dual_elems");
        arity_arg->setName("declared_arity");

        IRBuilderBase::InsertPoint saved = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", helper);
        builder->SetInsertPoint(entry);

        ArrayType* args_type = ArrayType::get(tagged_value_type, GRAD_MAX_ARITY);
        Value* args_array = builder->CreateAlloca(args_type, nullptr, "grad_spread_args");
        Value* null_tagged = packNullToTaggedValue();
        for (int i = 0; i < GRAD_MAX_ARITY; i++) {
            builder->CreateStore(null_tagged, builder->CreateGEP(args_type, args_array,
                {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
        }

        BasicBlock* over_bb = BasicBlock::Create(*context, "grad_arity_over", helper);
        BasicBlock* within_bb = BasicBlock::Create(*context, "grad_arity_ok", helper);
        BasicBlock* vector_bb = BasicBlock::Create(*context, "grad_call_vector", helper);
        BasicBlock* spread_bb = BasicBlock::Create(*context, "grad_call_spread", helper);
        BasicBlock* done_bb = BasicBlock::Create(*context, "grad_call_done", helper);

        Value* over_ceiling = builder->CreateAnd(
            builder->CreateICmpUGT(arity_arg, ConstantInt::get(int64_type, GRAD_MAX_ARITY)),
            builder->CreateICmpNE(arity_arg, ConstantInt::get(int64_type, GRAD_VARIADIC_ARITY)));
        builder->CreateCondBr(over_ceiling, over_bb, within_bb);

        builder->SetInsertPoint(over_bb);
        {
            Function* arity_err_fn = module->getFunction("eshkol_type_error_with_operand");
            if (!arity_err_fn) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()}, false);
                arity_err_fn = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_type_error_with_operand", module.get());
                arity_err_fn->setDoesNotReturn();
            }
            Value* slot = builder->CreateAlloca(tagged_value_type, nullptr, "grad_arity_err_slot");
            builder->CreateStore(closure_arg, slot);
            Value* proc = builder->CreateGlobalString("gradient", "grad_arity_proc");
            Value* expected = builder->CreateGlobalString(
                "callable whose argument count is at most "
                + std::to_string(GRAD_MAX_ARITY)
                + " (a loss with more coordinates must take its point as one "
                  "vector argument)",
                "grad_arity_expected");
            builder->CreateCall(arity_err_fn, {proc, expected, slot});
            builder->CreateUnreachable();
        }

        // Arity 1 is the vectorized single-argument loss; arity 0 (unreadable)
        // and the variadic sentinel legitimately want that same form. A
        // closure flagged VARIADIC is always spread: the caller passes the
        // point's dimension as its arity (SW-248), and a one-coordinate point
        // is one scalar argument to it, not a vector -- `(gradient * '(3.0))`
        // through a wrapper is #(1).
        builder->SetInsertPoint(within_bb);
        Value* closure_flags = builder->CreateLoad(int8_type, builder->CreateGEP(int8_type,
            builder->CreateIntToPtr(unpackInt64FromTaggedValue(closure_arg), builder->getPtrTy()),
            ConstantInt::get(int64_type, 34)));
        Value* closure_is_variadic = builder->CreateICmpNE(
            builder->CreateAnd(closure_flags, ConstantInt::get(int8_type, CLOSURE_FLAG_VARIADIC)),
            ConstantInt::get(int8_type, 0));
        Value* wants_vector = builder->CreateAnd(builder->CreateNot(closure_is_variadic),
            builder->CreateOr(
                builder->CreateICmpULE(arity_arg, ConstantInt::get(int64_type, 1)),
                builder->CreateICmpEQ(arity_arg, ConstantInt::get(int64_type, GRAD_VARIADIC_ARITY))));
        builder->CreateCondBr(wants_vector, vector_bb, spread_bb);

        builder->SetInsertPoint(vector_bb);
        Value* vector_result = ensureTaggedValue(codegenClosureCall(closure_arg,
            std::vector<Value*>{vector_arg}, "autodiff"));
        BasicBlock* vector_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        // Arity 2..GRAD_MAX_ARITY: stage that many dual elements and let the
        // closure dispatcher spread them (see ClosureSpreadArgs).
        builder->SetInsertPoint(spread_bb);
        Value* copy_idx = builder->CreateAlloca(int64_type, nullptr, "grad_spread_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), copy_idx);
        BasicBlock* copy_cond = BasicBlock::Create(*context, "grad_spread_copy_cond", helper);
        BasicBlock* copy_body = BasicBlock::Create(*context, "grad_spread_copy_body", helper);
        BasicBlock* copy_done = BasicBlock::Create(*context, "grad_spread_copy_done", helper);
        builder->CreateBr(copy_cond);

        builder->SetInsertPoint(copy_cond);
        Value* ci = builder->CreateLoad(int64_type, copy_idx);
        builder->CreateCondBr(builder->CreateICmpULT(ci, arity_arg), copy_body, copy_done);

        builder->SetInsertPoint(copy_body);
        // Reads exactly the elements the inlined per-arity cases read: the
        // dual vector's slots [0, arity).
        Value* src = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type, elems_arg, ci));
        builder->CreateStore(src, builder->CreateGEP(args_type, args_array,
            {ConstantInt::get(int64_type, 0), ci}));
        builder->CreateStore(builder->CreateAdd(ci, ConstantInt::get(int64_type, 1)), copy_idx);
        builder->CreateBr(copy_cond);

        builder->SetInsertPoint(copy_done);
        ClosureSpreadArgs spread_args;
        spread_args.args_ptr = args_array;
        spread_args.count = arity_arg;
        spread_args.width = GRAD_MAX_ARITY;
        Value* spread_result = ensureTaggedValue(codegenClosureCall(closure_arg,
            std::vector<Value*>{}, "autodiff", true, &spread_args));
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "grad_call_result");
        result->addIncoming(vector_result, vector_exit);
        result->addIncoming(spread_result, spread_exit);
        builder->CreateRet(result);

        if (saved.isSet()) builder->restoreIP(saved);
        return helper;
    }

Value* EshkolLLVMCodeGen::codegenGradientSpreadCall(Value* closure_val, Value* point_vector,
                                     Value* dual_elems, Value* declared_arity) {
        Function* helper = getOrCreateGradSpreadHelper();
        return builder->CreateCall(helper, {ensureTaggedValue(closure_val),
                                            ensureTaggedValue(point_vector),
                                            dual_elems, declared_arity});
    }

Value* EshkolLLVMCodeGen::getTaggedValueType(Value* tagged_val) {
        return tagged_->getType(tagged_val);
    }

Value* EshkolLLVMCodeGen::getBaseType(Value* type_tag) {
        // type >= 8 ? type : (type & 0x0F)
        Value* is_not_immediate = builder->CreateICmpUGE(type_tag,
            ConstantInt::get(int8_type, 8));
        Value* masked = builder->CreateAnd(type_tag,
            ConstantInt::get(int8_type, 0x0F));
        return builder->CreateSelect(is_not_immediate, type_tag, masked);
    }

Value* EshkolLLVMCodeGen::unpackInt64FromTaggedValue(Value* tagged_val) {
        return tagged_->unpackInt64(tagged_val);
    }

Value* EshkolLLVMCodeGen::unpackDoubleFromTaggedValue(Value* tagged_val) {
        return tagged_->unpackDouble(tagged_val);
    }

Value* EshkolLLVMCodeGen::unpackPtrFromTaggedValue(Value* tagged_val) {
        return tagged_->unpackPtr(tagged_val);
    }

Value* EshkolLLVMCodeGen::getObjectSubtype(Value* ptr_val) {
        // Ensure we have a pointer
        Value* ptr;
        if (ptr_val->getType()->isIntegerTy()) {
            ptr = builder->CreateIntToPtr(ptr_val, builder->getPtrTy());
        } else {
            ptr = ptr_val;
        }
        // Header is at ptr - 8, subtype is the first byte
        Value* header_ptr = builder->CreateGEP(int8_type, ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        return builder->CreateLoad(int8_type, header_ptr);
    }

Value* EshkolLLVMCodeGen::isHeapSubtype(Value* tagged_val, uint8_t expected_subtype) {
        Value* type = getTaggedValueType(tagged_val);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

        // Get current function from builder
        Function* func = builder->GetInsertBlock()->getParent();

        // If not HEAP_PTR, return false
        BasicBlock* current_bb = builder->GetInsertBlock();
        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_heap_subtype", func);
        BasicBlock* done = BasicBlock::Create(*context, "done_heap_check", func);

        builder->CreateCondBr(is_heap, check_subtype, done);

        builder->SetInsertPoint(check_subtype);
        Value* ptr_val = unpackInt64FromTaggedValue(tagged_val);
        Value* subtype = getObjectSubtype(ptr_val);
        Value* matches = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, expected_subtype));
        builder->CreateBr(done);
        BasicBlock* subtype_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(int1_type, 2);
        result->addIncoming(ConstantInt::getFalse(*context), current_bb);
        result->addIncoming(matches, subtype_exit);

        return result;
    }

Value* EshkolLLVMCodeGen::isCallableSubtype(Value* tagged_val, uint8_t expected_subtype) {
        Value* type = getTaggedValueType(tagged_val);
        Value* base_type = getBaseType(type);
        Value* is_callable = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        // Get current function from builder
        Function* func = builder->GetInsertBlock()->getParent();

        // If not CALLABLE, return false
        BasicBlock* current_bb = builder->GetInsertBlock();
        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_callable_subtype", func);
        BasicBlock* done = BasicBlock::Create(*context, "done_callable_check", func);

        builder->CreateCondBr(is_callable, check_subtype, done);

        builder->SetInsertPoint(check_subtype);
        Value* ptr_val = unpackInt64FromTaggedValue(tagged_val);
        Value* subtype = getObjectSubtype(ptr_val);
        Value* matches = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, expected_subtype));
        builder->CreateBr(done);
        BasicBlock* subtype_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(int1_type, 2);
        result->addIncoming(ConstantInt::getFalse(*context), current_bb);
        result->addIncoming(matches, subtype_exit);

        return result;
    }

Value* EshkolLLVMCodeGen::extractCarAsTaggedValue(Value* cons_ptr_int) {
        // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
        return tagged_->loadConsSlot(safeExtractInt64(cons_ptr_int), false);
    }

Value* EshkolLLVMCodeGen::extractCdrAsTaggedValue(Value* cons_ptr_int) {
        // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
        return tagged_->loadConsSlot(safeExtractInt64(cons_ptr_int), true);
    }

Value* EshkolLLVMCodeGen::safeExtractInt64(Value* val) {
        return tagged_->safeExtractInt64(val);
    }

Value* EshkolLLVMCodeGen::emitFloorQuotient(Value* a, Value* b) {
        // i128 has its own fixed-width division domain. Dispatch it directly
        // so floor-quotient cannot accidentally re-enter a generic quotient
        // path before the modulo-adjusted numerator is formed.
        Value* any_i128 = arith_->emitIsI128Check(a, b);
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* i128_bb = BasicBlock::Create(*context, "floor_quot_i128", func);
        BasicBlock* normal_bb = BasicBlock::Create(*context, "floor_quot_normal", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "floor_quot_merge", func);
        builder->CreateCondBr(any_i128, i128_bb, normal_bb);

        builder->SetInsertPoint(i128_bb);
        Value* i128_q = arith_->emitI128BinaryCall(a, b, 5);
        BasicBlock* i128_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(normal_bb);
        Value* m = arith_->mod(a, b);
        Value* normal_q = arith_->div(arith_->sub(a, m), b);
        BasicBlock* normal_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "floor_quotient_result");
        result->addIncoming(i128_q, i128_exit);
        result->addIncoming(normal_q, normal_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::extractConsCarAsTaggedValue(Value* cons_ptr) {
        // The pointer-typed spelling of extractCarAsTaggedValue. It used to carry
        // its own copy of the closed representation list, and the three copies had
        // drifted apart: the car reader knew bool and char, the cdr reader bool
        // only, and this one char only. There is one slot loader now.
        if (!cons_ptr) return nullptr;
        Value* cons_ptr_int = cons_ptr->getType()->isPointerTy()
            ? builder->CreatePtrToInt(cons_ptr, int64_type)
            : cons_ptr;
        return extractCarAsTaggedValue(cons_ptr_int);
    }

Value* EshkolLLVMCodeGen::createErasedPlaceholder() {
        // Create a null tagged_value as a unit placeholder
        // This is for cases where the type system requires a value but the proof is erased
        return tagged_->packNull();
    }

bool EshkolLLVMCodeGen::isImmediateIntegerHottType(eshkol::hott::TypeId type_id) const {
        using namespace eshkol::hott;
        return type_id == BuiltinTypes::Int8 ||
               type_id == BuiltinTypes::Int16 ||
               type_id == BuiltinTypes::Int32 ||
               type_id == BuiltinTypes::Int64 ||
               type_id == BuiltinTypes::ISize ||
               type_id == BuiltinTypes::Natural ||
               type_id == BuiltinTypes::UInt8 ||
               type_id == BuiltinTypes::UInt16 ||
               type_id == BuiltinTypes::UInt32 ||
               type_id == BuiltinTypes::UInt64 ||
               type_id == BuiltinTypes::USize ||
               type_id == BuiltinTypes::Char;
    }

std::optional<EshkolLLVMCodeGen::LowLevelValueTypeInfo> EshkolLLVMCodeGen::resolveLowLevelTypeInfo(const eshkol_ast_t* type_ast,
                                                                 const char* builtin_name,
                                                                 const char* role,
                                                                 bool allow_null) const {
        using namespace eshkol::hott;

        if (!type_ast || type_ast->type != ESHKOL_VAR || !type_ast->variable.id) {
            eshkol_error("%s expects a %s type name", builtin_name, role);
            return std::nullopt;
        }

        auto type_id = ctx_->hottTypes().lookupType(type_ast->variable.id);
        if (!type_id) {
            eshkol_error("%s received unknown %s type '%s'",
                         builtin_name, role, type_ast->variable.id);
            return std::nullopt;
        }

        switch (type_id->id) {
            case BuiltinTypes::Int8.id:
                return LowLevelValueTypeInfo{*type_id, int8_type, true, false, false};
            case BuiltinTypes::Int16.id:
                return LowLevelValueTypeInfo{*type_id, int16_type, true, false, false};
            case BuiltinTypes::Int32.id:
                return LowLevelValueTypeInfo{*type_id, int32_type, true, false, false};
            case BuiltinTypes::Int64.id:
                return LowLevelValueTypeInfo{*type_id, int64_type, true, false, false};
            case BuiltinTypes::ISize.id:
                return LowLevelValueTypeInfo{*type_id, intptr_type, true, false, false};
            case BuiltinTypes::UInt8.id:
                return LowLevelValueTypeInfo{*type_id, int8_type, false, false, false};
            case BuiltinTypes::UInt16.id:
                return LowLevelValueTypeInfo{*type_id, int16_type, false, false, false};
            case BuiltinTypes::UInt32.id:
                return LowLevelValueTypeInfo{*type_id, int32_type, false, false, false};
            case BuiltinTypes::UInt64.id:
                return LowLevelValueTypeInfo{*type_id, int64_type, false, false, false};
            case BuiltinTypes::USize.id:
                return LowLevelValueTypeInfo{*type_id, intptr_type, false, false, false};
            case BuiltinTypes::Pointer.id:
                return LowLevelValueTypeInfo{*type_id, ptr_type, false, true, false};
            case BuiltinTypes::Null.id:
                if (allow_null) {
                    return LowLevelValueTypeInfo{
                        *type_id, Type::getVoidTy(*context), false, false, true};
                }
                [[fallthrough]];
            default:
                eshkol_error("%s does not support %s type '%s'",
                             builtin_name, role, type_ast->variable.id);
                return std::nullopt;
        }
    }

std::optional<EshkolLLVMCodeGen::LowLevelValueTypeInfo> EshkolLLVMCodeGen::resolveMemoryAccessTypeInfo(
        const eshkol_ast_t* type_ast, const char* builtin_name) const {
        return resolveLowLevelTypeInfo(type_ast, builtin_name, "machine", false);
    }

TypedValue EshkolLLVMCodeGen::makeLowLevelTypedValue(Value* raw_value, const LowLevelValueTypeInfo& type_info) {
        using namespace eshkol::hott;

        if (!raw_value) return TypedValue();

        if (type_info.is_null) {
            return TypedValue(raw_value, ESHKOL_VALUE_NULL, BuiltinTypes::Null, true);
        }

        if (type_info.is_pointer) {
            auto ptr_type_info = ctx_->hottTypes().makePointerType(BuiltinTypes::Value);
            return TypedValue(raw_value, ESHKOL_VALUE_HEAP_PTR,
                             BuiltinTypes::Pointer, ptr_type_info, true);
        }

        Value* widened = raw_value;
        if (!widened->getType()->isIntegerTy(64)) {
            widened = builder->CreateIntCast(widened, int64_type, type_info.is_signed_integer,
                                             "low_level_value_cast");
        }
        return TypedValue(widened, ESHKOL_VALUE_INT64, type_info.hott_type, true);
    }

Value* EshkolLLVMCodeGen::coerceValueToLowLevelScalar(const TypedValue& tv,
                                       const LowLevelValueTypeInfo& type_info,
                                       const char* builtin_name) {
        if (!tv.llvm_value) {
            eshkol_error("%s received an empty value", builtin_name);
            return nullptr;
        }

        Value* raw_value = tv.llvm_value;
        Type* raw_type = raw_value->getType();

        if (type_info.is_pointer) {
            if (raw_type == tagged_value_type) {
                Value* ptr_bits = unpackInt64FromTaggedValue(raw_value);
                return builder->CreateIntToPtr(
                    toIntPtr(ptr_bits), cast<PointerType>(ptr_type), "low_level_ptr_from_tagged");
            }
            if (raw_type->isIntegerTy()) {
                return builder->CreateIntToPtr(
                    toIntPtr(raw_value), cast<PointerType>(ptr_type), "low_level_ptr_from_int");
            }
            if (raw_type->isPointerTy()) {
                return builder->CreatePointerCast(raw_value, cast<PointerType>(ptr_type),
                                                  "low_level_ptr_cast");
            }

            eshkol_error("%s expects a pointer-compatible value", builtin_name);
            return nullptr;
        }

        if (type_info.is_null) {
            eshkol_error("%s does not accept Null operands", builtin_name);
            return nullptr;
        }

        if (raw_type == tagged_value_type) {
            raw_value = unpackInt64FromTaggedValue(raw_value);
            raw_type = raw_value->getType();
        } else if (raw_type->isPointerTy()) {
            eshkol_error("%s expects an integer-compatible value", builtin_name);
            return nullptr;
        } else if (!raw_type->isIntegerTy()) {
            eshkol_error("%s expects an integer-compatible value", builtin_name);
            return nullptr;
        }

        if (raw_type != type_info.llvm_type) {
            raw_value = builder->CreateIntCast(raw_value, type_info.llvm_type,
                                               type_info.is_signed_integer, "low_level_scalar_cast");
        }
        return raw_value;
    }

std::optional<EshkolLLVMCodeGen::TargetIntrinsicCallInfo> EshkolLLVMCodeGen::resolveTargetIntrinsicCall(
        const eshkol_operations_t* op, const char* builtin_name) {
        if (!op || op->call_op.num_vars < 2) {
            eshkol_error("%s requires a return type, intrinsic name, and zero or more typed arguments",
                         builtin_name);
            return std::nullopt;
        }

        if ((op->call_op.num_vars % 2) != 0) {
            eshkol_error("%s requires argument type/value pairs after the intrinsic name",
                         builtin_name);
            return std::nullopt;
        }

        auto return_type = resolveLowLevelTypeInfo(
            &op->call_op.variables[0], builtin_name, "return", true);
        if (!return_type) {
            return std::nullopt;
        }

        const eshkol_ast_t& name_ast = op->call_op.variables[1];
        if (name_ast.type != ESHKOL_STRING || !name_ast.str_val.ptr) {
            eshkol_error("%s expects an LLVM intrinsic name string as its second argument",
                         builtin_name);
            return std::nullopt;
        }

        const std::string intrinsic_name = name_ast.str_val.ptr;

        // Typed privileged CPU intrinsics (`eshkol.cpu.*`): architecture-validated,
        // type-checked lowering to privileged ISA instructions without exposing raw
        // inline assembly outside `:arch-hal`.
        if (intrinsic_name.rfind("eshkol.cpu.", 0) == 0) {
            std::vector<LowLevelValueTypeInfo> arg_types;
            for (size_t i = 2; i + 1 < op->call_op.num_vars; i += 2) {
                auto arg_type = resolveLowLevelTypeInfo(
                    &op->call_op.variables[i], builtin_name, "argument", false);
                if (!arg_type) {
                    return std::nullopt;
                }
                arg_types.push_back(*arg_type);
            }

            const Triple triple(module->getTargetTriple());
            const bool is_x86_64 = triple.isX86() && triple.isArch64Bit();
            const bool is_aarch64 = triple.isAArch64();
            const bool is_arm = triple.isARM() || triple.isThumb();
            const bool is_riscv = triple.isRISCV();

            auto is_u8  = [](const LowLevelValueTypeInfo& t) { return !t.is_null && !t.is_pointer && !t.is_signed_integer && t.llvm_type->isIntegerTy(8); };
            auto is_u16 = [](const LowLevelValueTypeInfo& t) { return !t.is_null && !t.is_pointer && !t.is_signed_integer && t.llvm_type->isIntegerTy(16); };
            auto is_u32 = [](const LowLevelValueTypeInfo& t) { return !t.is_null && !t.is_pointer && !t.is_signed_integer && t.llvm_type->isIntegerTy(32); };
            auto is_u64 = [](const LowLevelValueTypeInfo& t) { return !t.is_null && !t.is_pointer && !t.is_signed_integer && t.llvm_type->isIntegerTy(64); };
            auto is_usize_or_u64 = [](const LowLevelValueTypeInfo& t) {
                return !t.is_null && !t.is_pointer && !t.is_signed_integer &&
                       (t.llvm_type->isIntegerTy(32) || t.llvm_type->isIntegerTy(64));
            };

            TargetIntrinsicCallInfo info;
            info.return_type = *return_type;
            info.arg_types = std::move(arg_types);
            info.is_inline_asm = true;
            info.asm_has_side_effects = true;

            if (intrinsic_name == "eshkol.cpu.wfi" || intrinsic_name == "eshkol.cpu.hlt") {
                if (!return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires signature (null)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                if (is_x86_64) {
                    info.asm_template = "hlt";
                    info.asm_constraints = "~{memory}";
                } else if (is_aarch64 || is_arm || is_riscv) {
                    info.asm_template = "wfi";
                    info.asm_constraints = "~{memory}";
                } else {
                    eshkol_error("%s '%s' is not supported on target '%s'", builtin_name, intrinsic_name.c_str(), triple.str().c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.pause") {
                if (!return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires signature (null)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                if (is_x86_64) {
                    info.asm_template = "pause";
                } else if (is_aarch64 || is_arm) {
                    info.asm_template = "yield";
                } else if (is_riscv) {
                    info.asm_template = "nop";
                } else {
                    info.asm_template = "";
                }
                info.asm_constraints = "~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.irq-disable" || intrinsic_name == "eshkol.cpu.cli") {
                if (!return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires signature (null)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                if (is_x86_64) {
                    info.asm_template = "cli";
                } else if (is_aarch64) {
                    info.asm_template = "msr daifset, #2";
                } else if (is_arm) {
                    info.asm_template = "cpsid i";
                } else if (is_riscv) {
                    info.asm_template = "csrci mstatus, 8";
                } else {
                    eshkol_error("%s '%s' is not supported on target '%s'", builtin_name, intrinsic_name.c_str(), triple.str().c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_constraints = "~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.irq-enable" || intrinsic_name == "eshkol.cpu.sti") {
                if (!return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires signature (null)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                if (is_x86_64) {
                    info.asm_template = "sti";
                } else if (is_aarch64) {
                    info.asm_template = "msr daifclr, #2";
                } else if (is_arm) {
                    info.asm_template = "cpsie i";
                } else if (is_riscv) {
                    info.asm_template = "csrsi mstatus, 8";
                } else {
                    eshkol_error("%s '%s' is not supported on target '%s'", builtin_name, intrinsic_name.c_str(), triple.str().c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_constraints = "~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.inb" || intrinsic_name == "eshkol.cpu.inw" || intrinsic_name == "eshkol.cpu.inl") {
                if (!is_x86_64) {
                    eshkol_error("%s '%s' is only valid on x86_64 targets", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                const bool ok_ret = (intrinsic_name == "eshkol.cpu.inb" && is_u8(*return_type)) ||
                                    (intrinsic_name == "eshkol.cpu.inw" && is_u16(*return_type)) ||
                                    (intrinsic_name == "eshkol.cpu.inl" && is_u32(*return_type));
                if (!ok_ret || info.arg_types.size() != 1 || !is_u16(info.arg_types[0])) {
                    eshkol_error("%s '%s' requires port u16 and matching scalar return type", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = (intrinsic_name == "eshkol.cpu.inb") ? "inb $1, $0"
                                  : (intrinsic_name == "eshkol.cpu.inw") ? "inw $1, $0"
                                                                         : "inl $1, $0";
                info.asm_constraints = "={ax},N{dx},~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.outb" || intrinsic_name == "eshkol.cpu.outw" || intrinsic_name == "eshkol.cpu.outl") {
                if (!is_x86_64) {
                    eshkol_error("%s '%s' is only valid on x86_64 targets", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                const bool ok_val = info.arg_types.size() == 2 && is_u16(info.arg_types[0]) &&
                                    ((intrinsic_name == "eshkol.cpu.outb" && is_u8(info.arg_types[1])) ||
                                     (intrinsic_name == "eshkol.cpu.outw" && is_u16(info.arg_types[1])) ||
                                     (intrinsic_name == "eshkol.cpu.outl" && is_u32(info.arg_types[1])));
                if (!return_type->is_null || !ok_val) {
                    eshkol_error("%s '%s' requires signature (null u16 <val>)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = (intrinsic_name == "eshkol.cpu.outb") ? "outb $1, $0"
                                  : (intrinsic_name == "eshkol.cpu.outw") ? "outw $1, $0"
                                                                          : "outl $1, $0";
                info.asm_constraints = "N{dx},{ax},~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.read-cr0" || intrinsic_name == "eshkol.cpu.read-cr2" || intrinsic_name == "eshkol.cpu.read-cr3") {
                if (!is_x86_64 || !is_u64(*return_type) || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires x86_64 target and signature (u64)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                const char* cr = (intrinsic_name == "eshkol.cpu.read-cr0") ? "%cr0"
                               : (intrinsic_name == "eshkol.cpu.read-cr2") ? "%cr2" : "%cr3";
                info.asm_template = std::string("movq ") + cr + ", $0";
                info.asm_constraints = "=r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.write-cr3") {
                if (!is_x86_64 || !return_type->is_null || info.arg_types.size() != 1 || !is_u64(info.arg_types[0])) {
                    eshkol_error("%s 'eshkol.cpu.write-cr3' requires x86_64 target and signature (null u64)", builtin_name);
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = "movq $0, %cr3";
                info.asm_constraints = "r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.invlpg") {
                if (!is_x86_64 || !return_type->is_null || info.arg_types.size() != 1 || !info.arg_types[0].is_pointer) {
                    eshkol_error("%s 'eshkol.cpu.invlpg' requires x86_64 target and signature (null ptr)", builtin_name);
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = "invlpg ($0)";
                info.asm_constraints = "r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.csrr-mstatus" || intrinsic_name == "eshkol.cpu.csrr-mcause" || intrinsic_name == "eshkol.cpu.csrr-mepc") {
                if (!is_riscv || !is_usize_or_u64(*return_type) || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires RISC-V target and unsigned integer return", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                const char* csr = (intrinsic_name == "eshkol.cpu.csrr-mstatus") ? "mstatus"
                                : (intrinsic_name == "eshkol.cpu.csrr-mcause")  ? "mcause" : "mepc";
                info.asm_template = std::string("csrr $0, ") + csr;
                info.asm_constraints = "=r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.csrw-mstatus") {
                if (!is_riscv || !return_type->is_null || info.arg_types.size() != 1 || !is_usize_or_u64(info.arg_types[0])) {
                    eshkol_error("%s 'eshkol.cpu.csrw-mstatus' requires RISC-V target and signature (null u32/u64)", builtin_name);
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = "csrw mstatus, $0";
                info.asm_constraints = "r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.sfence-vma") {
                if (!is_riscv || !return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s 'eshkol.cpu.sfence-vma' requires RISC-V target and signature (null)", builtin_name);
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = "sfence.vma zero, zero";
                info.asm_constraints = "~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.mrs-currentel" || intrinsic_name == "eshkol.cpu.mrs-cntpct") {
                if (!is_aarch64 || !is_u64(*return_type) || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires AArch64 target and signature (u64)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = (intrinsic_name == "eshkol.cpu.mrs-currentel")
                    ? "mrs $0, CurrentEL" : "mrs $0, cntpct_el0";
                info.asm_constraints = "=r,~{memory}";
                return info;
            }
            if (intrinsic_name == "eshkol.cpu.tlbi-vmalle1" || intrinsic_name == "eshkol.cpu.dsb-sy" || intrinsic_name == "eshkol.cpu.isb") {
                if (!(is_aarch64 || (is_arm && intrinsic_name != "eshkol.cpu.tlbi-vmalle1")) ||
                    !return_type->is_null || !info.arg_types.empty()) {
                    eshkol_error("%s '%s' requires ARM/AArch64 target and signature (null)", builtin_name, intrinsic_name.c_str());
                    markFatalCodegenError();
                    return std::nullopt;
                }
                info.asm_template = (intrinsic_name == "eshkol.cpu.tlbi-vmalle1") ? "tlbi vmalle1"
                                  : (intrinsic_name == "eshkol.cpu.dsb-sy")       ? "dsb sy" : "isb";
                info.asm_constraints = "~{memory}";
                return info;
            }

            eshkol_error("%s received unknown privileged CPU intrinsic '%s'", builtin_name, intrinsic_name.c_str());
            markFatalCodegenError();
            return std::nullopt;
        }

        Intrinsic::ID intrinsic_id = Intrinsic::lookupIntrinsicID(intrinsic_name);
        if (intrinsic_id == Intrinsic::not_intrinsic) {
            eshkol_error("%s received unknown LLVM intrinsic '%s'",
                         builtin_name, intrinsic_name.c_str());
            return std::nullopt;
        }

        if (Intrinsic::getBaseName(intrinsic_id) != intrinsic_name) {
            eshkol_error("%s expects the LLVM intrinsic base name '%s'",
                         builtin_name, Intrinsic::getBaseName(intrinsic_id).str().c_str());
            return std::nullopt;
        }

        std::vector<Type*> param_types;
        std::vector<LowLevelValueTypeInfo> arg_types;
        for (size_t i = 2; i + 1 < op->call_op.num_vars; i += 2) {
            auto arg_type = resolveLowLevelTypeInfo(
                &op->call_op.variables[i], builtin_name, "argument", false);
            if (!arg_type) {
                return std::nullopt;
            }
            arg_types.push_back(*arg_type);
            param_types.push_back(arg_type->llvm_type);
        }

        FunctionType* requested_type = FunctionType::get(
            return_type->llvm_type, param_types, false);

        // Prove the requested function type really is a legal instantiation of
        // this intrinsic BEFORE emitting the call, and recover the overload
        // types needed to declare it.  Emitting a mismatched intrinsic call
        // would be a miscompile, so this must fail closed.  The underlying LLVM
        // entry point differs by version (see llvm_compat.h): LLVM 24 removed
        // Intrinsic::matchIntrinsicSignature in favour of
        // Intrinsic::getIntrinsicSignature.
        SmallVector<Type*, 8> overload_types;
        if (!eshkol::llvm_compat::intrinsicSignatureMatches(
                intrinsic_id, requested_type, overload_types)) {
            eshkol_error("%s signature does not match LLVM intrinsic '%s'",
                         builtin_name, intrinsic_name.c_str());
            return std::nullopt;
        }

        Function* declaration = ESHKOL_GET_INTRINSIC(module.get(), intrinsic_id, overload_types);
        if (!declaration) {
            eshkol_error("%s could not declare LLVM intrinsic '%s'",
                         builtin_name, intrinsic_name.c_str());
            return std::nullopt;
        }

        return TargetIntrinsicCallInfo{*return_type, std::move(arg_types), declaration, false, "", "", true};
    }

std::optional<EshkolLLVMCodeGen::TargetIntrinsicCallInfo> EshkolLLVMCodeGen::resolveUnsafeAsmCall(
        const eshkol_operations_t* op, const char* builtin_name) {
        if (!current_function_is_arch_hal_) {
            const std::string owner = current_function ? current_function->getName().str() : "<top-level>";
            eshkol_error("%s is restricted to :arch-hal functions (rejected in '%s')",
                         builtin_name, owner.c_str());
            markFatalCodegenError();
            return std::nullopt;
        }

        if (!op || op->call_op.num_vars < 3) {
            eshkol_error("%s requires a return type, assembly template string, constraints string, and zero or more typed arguments",
                         builtin_name);
            markFatalCodegenError();
            return std::nullopt;
        }

        if (((op->call_op.num_vars - 3) % 2) != 0) {
            eshkol_error("%s requires argument type/value pairs after the constraints string",
                         builtin_name);
            markFatalCodegenError();
            return std::nullopt;
        }

        auto return_type = resolveLowLevelTypeInfo(
            &op->call_op.variables[0], builtin_name, "return", true);
        if (!return_type) {
            markFatalCodegenError();
            return std::nullopt;
        }

        const eshkol_ast_t& tmpl_ast = op->call_op.variables[1];
        const eshkol_ast_t& cons_ast = op->call_op.variables[2];
        if (tmpl_ast.type != ESHKOL_STRING || !tmpl_ast.str_val.ptr ||
            cons_ast.type != ESHKOL_STRING || !cons_ast.str_val.ptr) {
            eshkol_error("%s expects string literals for assembly template and constraints",
                         builtin_name);
            markFatalCodegenError();
            return std::nullopt;
        }

        std::vector<LowLevelValueTypeInfo> arg_types;
        for (size_t i = 3; i + 1 < op->call_op.num_vars; i += 2) {
            auto arg_type = resolveLowLevelTypeInfo(
                &op->call_op.variables[i], builtin_name, "argument", false);
            if (!arg_type) {
                markFatalCodegenError();
                return std::nullopt;
            }
            arg_types.push_back(*arg_type);
        }

        TargetIntrinsicCallInfo info;
        info.return_type = *return_type;
        info.arg_types = std::move(arg_types);
        info.declaration = nullptr;
        info.is_inline_asm = true;
        info.asm_template = tmpl_ast.str_val.ptr;
        info.asm_constraints = cons_ast.str_val.ptr;
        info.asm_has_side_effects = true;
        return info;
    }

CallInst* EshkolLLVMCodeGen::emitLowLevelInlineAsmCall(
        const TargetIntrinsicCallInfo& info,
        ArrayRef<Type*> arg_types,
        ArrayRef<Value*> args,
        const char* name) {
        FunctionType* asm_fn_type = FunctionType::get(
            info.return_type.llvm_type, arg_types, false);
        InlineAsm* ia = InlineAsm::get(
            asm_fn_type,
            info.asm_template,
            info.asm_constraints,
            info.asm_has_side_effects);
        return builder->CreateCall(asm_fn_type, ia, args, name);
    }

void EshkolLLVMCodeGen::registerHardwareLayoutsAndStaticAsserts(
        const eshkol_ast_t* asts, size_t num_asts) {
        if (!asts) return;
        for (size_t i = 0; i < num_asts; ++i) {
            if (asts[i].type != ESHKOL_OP || asts[i].operation.op != ESHKOL_CALL_OP) continue;
            const eshkol_operations_t* op = &asts[i].operation;
            if (!op->call_op.func || op->call_op.func->type != ESHKOL_VAR ||
                !op->call_op.func->variable.id) {
                continue;
            }
            const std::string fn = op->call_op.func->variable.id;
            if (fn == "define-layout") {
                registerHardwareLayout(op);
            } else if (fn == "static-assert") {
                evaluateStaticAssert(op);
            }
        }
    }

bool EshkolLLVMCodeGen::resolveLayoutTypeMetrics(
        const eshkol_ast_t* type_ast,
        uint64_t& out_size,
        uint64_t& out_align,
        const char* who) const {
        if (!type_ast) return false;
        const DataLayout& dl = module->getDataLayout();

        // Fixed inline array: (array <elem-type> <count>)
        if (type_ast->type == ESHKOL_OP && type_ast->operation.op == ESHKOL_CALL_OP &&
            type_ast->operation.call_op.func &&
            type_ast->operation.call_op.func->type == ESHKOL_VAR &&
            type_ast->operation.call_op.func->variable.id &&
            std::strcmp(type_ast->operation.call_op.func->variable.id, "array") == 0) {
            if (type_ast->operation.call_op.num_vars != 2) {
                eshkol_error("%s: (array <elem-type> <count>) requires 2 arguments", who);
                return false;
            }
            auto count_opt = evaluateConstLayoutExpr(&type_ast->operation.call_op.variables[1], who);
            if (!count_opt || *count_opt <= 0) {
                eshkol_error("%s: array count must be a positive compile-time integer", who);
                return false;
            }
            uint64_t elem_size = 0, elem_align = 1;
            if (!resolveLayoutTypeMetrics(&type_ast->operation.call_op.variables[0],
                                          elem_size, elem_align, who)) {
                return false;
            }
            out_size = elem_size * static_cast<uint64_t>(*count_opt);
            out_align = elem_align;
            return true;
        }

        if (type_ast->type != ESHKOL_VAR || !type_ast->variable.id) {
            eshkol_error("%s: expected a machine scalar type, layout name, or (array T N)", who);
            return false;
        }

        const std::string tname = type_ast->variable.id;
        auto it = hardware_layouts_.find(tname);
        if (it != hardware_layouts_.end()) {
            out_size = it->second.size;
            out_align = it->second.alignment;
            return true;
        }

        auto scalar = resolveLowLevelTypeInfo(type_ast, who, "layout", false);
        if (!scalar) return false;
        if (tname == "usize" || tname == "isize" || scalar->is_pointer) {
            const uint64_t ptr_sz = dl.getPointerSize();
            out_size = ptr_sz;
            out_align = ptr_sz;
        } else {
            out_size = dl.getTypeAllocSize(scalar->llvm_type);
            out_align = dl.getABITypeAlign(scalar->llvm_type).value();
        }
        return true;
    }

bool EshkolLLVMCodeGen::registerHardwareLayout(const eshkol_operations_t* op) {
        if (!op || op->call_op.num_vars < 2) {
            eshkol_error("define-layout requires a layout name and at least one field");
            markFatalCodegenError();
            return false;
        }
        const eshkol_ast_t& name_ast = op->call_op.variables[0];
        if (name_ast.type != ESHKOL_VAR || !name_ast.variable.id) {
            eshkol_error("define-layout expects a symbol name as its first argument");
            markFatalCodegenError();
            return false;
        }

        const std::string layout_name = name_ast.variable.id;
        if (hardware_layouts_.count(layout_name)) {
            return true; // already registered in Pass 0
        }

        HardwareLayoutDef def;
        def.name = layout_name;

        const DataLayout& dl = module->getDataLayout();
        auto align_up = [](uint64_t v, uint64_t a) -> uint64_t {
            if (a <= 1) return v;
            return (v + a - 1) & ~(a - 1);
        };

        // Parse optional layout modifiers before field descriptors
        size_t idx = 1;
        while (idx < op->call_op.num_vars &&
               op->call_op.variables[idx].type == ESHKOL_VAR &&
               op->call_op.variables[idx].variable.id &&
               op->call_op.variables[idx].variable.id[0] == ':') {
            const std::string mod = op->call_op.variables[idx].variable.id;
            if (mod == ":repr-c") {
                idx++;
            } else if (mod == ":packed") {
                def.is_packed = true;
                idx++;
            } else if (mod == ":side-effect-free-read") {
                def.side_effect_free_read = true;
                idx++;
            } else if (mod == ":align") {
                if (idx + 1 >= op->call_op.num_vars) {
                    eshkol_error("define-layout '%s': :align requires a power-of-two integer",
                                 layout_name.c_str());
                    markFatalCodegenError();
                    return false;
                }
                auto a_opt = evaluateConstLayoutExpr(&op->call_op.variables[idx + 1], "define-layout");
                if (!a_opt || *a_opt <= 0 || ((*a_opt & (*a_opt - 1)) != 0)) {
                    eshkol_error("define-layout '%s': :align must be a positive power-of-two integer",
                                 layout_name.c_str());
                    markFatalCodegenError();
                    return false;
                }
                def.explicit_align = static_cast<uint64_t>(*a_opt);
                idx += 2;
            } else {
                eshkol_error("define-layout '%s': unsupported layout modifier '%s'",
                             layout_name.c_str(), mod.c_str());
                markFatalCodegenError();
                return false;
            }
        }

        uint64_t cur_offset = 0;
        uint64_t max_align = 1;
        bool in_bf = false;
        uint64_t bf_unit_offset = 0;
        uint64_t bf_unit_size = 0;
        uint32_t bf_unit_bits = 0;
        uint32_t bf_next_bit = 0;

        for (; idx < op->call_op.num_vars; ++idx) {
            const eshkol_ast_t& f_ast = op->call_op.variables[idx];
            if (f_ast.type != ESHKOL_OP || f_ast.operation.op != ESHKOL_CALL_OP ||
                !f_ast.operation.call_op.func ||
                f_ast.operation.call_op.func->type != ESHKOL_VAR ||
                !f_ast.operation.call_op.func->variable.id ||
                f_ast.operation.call_op.num_vars < 1) {
                eshkol_error("define-layout '%s': each field must be (<name> <type> [:bits N])",
                             layout_name.c_str());
                markFatalCodegenError();
                return false;
            }

            const std::string fname = f_ast.operation.call_op.func->variable.id;
            if (def.field_index.count(fname)) {
                eshkol_error("define-layout '%s': duplicate field '%s'",
                             layout_name.c_str(), fname.c_str());
                markFatalCodegenError();
                return false;
            }

            HardwareLayoutField field;
            field.name = fname;
            const eshkol_ast_t* ftype_ast = &f_ast.operation.call_op.variables[0];

            // Optional `:bits N`
            if (f_ast.operation.call_op.num_vars == 3) {
                const eshkol_ast_t& bmod = f_ast.operation.call_op.variables[1];
                if (bmod.type != ESHKOL_VAR || !bmod.variable.id ||
                    std::strcmp(bmod.variable.id, ":bits") != 0) {
                    eshkol_error("define-layout '%s' field '%s': expected ':bits <width>'",
                                 layout_name.c_str(), fname.c_str());
                    markFatalCodegenError();
                    return false;
                }
                auto bw_opt = evaluateConstLayoutExpr(&f_ast.operation.call_op.variables[2], "define-layout");
                if (!bw_opt || *bw_opt <= 0) {
                    eshkol_error("define-layout '%s' field '%s': :bits width must be a positive integer",
                                 layout_name.c_str(), fname.c_str());
                    markFatalCodegenError();
                    return false;
                }
                field.is_bitfield = true;
                field.bit_width = static_cast<uint32_t>(*bw_opt);
            } else if (f_ast.operation.call_op.num_vars != 1) {
                eshkol_error("define-layout '%s' field '%s': invalid field descriptor",
                             layout_name.c_str(), fname.c_str());
                markFatalCodegenError();
                return false;
            }

            if (field.is_bitfield) {
                if (ftype_ast->type != ESHKOL_VAR || !ftype_ast->variable.id) {
                    eshkol_error("define-layout '%s' bitfield '%s' requires an unsigned scalar integer type",
                                 layout_name.c_str(), fname.c_str());
                    markFatalCodegenError();
                    return false;
                }
                const std::string tname = ftype_ast->variable.id;
                auto scalar = resolveLowLevelTypeInfo(ftype_ast, "define-layout", "bitfield", false);
                if (!scalar || scalar->is_pointer || scalar->is_signed_integer || scalar->is_null) {
                    eshkol_error("define-layout '%s' bitfield '%s' requires an unsigned integer base type (signed bitfields are rejected for cross-ISA ABI safety)",
                                 layout_name.c_str(), fname.c_str());
                    markFatalCodegenError();
                    return false;
                }
                const uint64_t unit_size = (tname == "usize")
                    ? dl.getPointerSize()
                    : dl.getTypeAllocSize(scalar->llvm_type);
                const uint64_t unit_align = (tname == "usize")
                    ? dl.getPointerSize()
                    : dl.getABITypeAlign(scalar->llvm_type).value();
                const uint32_t unit_bits = static_cast<uint32_t>(unit_size * 8);
                if (field.bit_width > unit_bits) {
                    eshkol_error("define-layout '%s' bitfield '%s': width %u exceeds storage unit '%s' (%u bits)",
                                 layout_name.c_str(), fname.c_str(), field.bit_width,
                                 tname.c_str(), unit_bits);
                    markFatalCodegenError();
                    return false;
                }

                field.type_name = tname;
                field.scalar_info = *scalar;
                if (tname == "usize") {
                    field.scalar_info.llvm_type = dl.getIntPtrType(*context);
                }
                field.elem_size = unit_size;
                field.total_size = unit_size;
                field.alignment = def.is_packed ? 1 : unit_align;

                if (in_bf && bf_unit_size == unit_size && (bf_next_bit + field.bit_width <= bf_unit_bits)) {
                    field.byte_offset = bf_unit_offset;
                    field.bit_offset = bf_next_bit;
                    bf_next_bit += field.bit_width;
                } else {
                    const uint64_t eff_align = def.is_packed ? 1 : unit_align;
                    bf_unit_offset = align_up(cur_offset, eff_align);
                    cur_offset = bf_unit_offset + unit_size;
                    max_align = std::max(max_align, eff_align);
                    bf_unit_size = unit_size;
                    bf_unit_bits = unit_bits;
                    bf_next_bit = field.bit_width;
                    in_bf = true;
                    field.byte_offset = bf_unit_offset;
                    field.bit_offset = 0;
                }
            } else {
                in_bf = false;
                const eshkol_ast_t* elem_ast = ftype_ast;
                if (ftype_ast->type == ESHKOL_OP && ftype_ast->operation.op == ESHKOL_CALL_OP &&
                    ftype_ast->operation.call_op.func &&
                    ftype_ast->operation.call_op.func->type == ESHKOL_VAR &&
                    ftype_ast->operation.call_op.func->variable.id &&
                    std::strcmp(ftype_ast->operation.call_op.func->variable.id, "array") == 0) {
                    if (ftype_ast->operation.call_op.num_vars != 2) {
                        eshkol_error("define-layout '%s' field '%s': (array T N) requires 2 arguments",
                                     layout_name.c_str(), fname.c_str());
                        markFatalCodegenError();
                        return false;
                    }
                    auto cnt_opt = evaluateConstLayoutExpr(&ftype_ast->operation.call_op.variables[1], "define-layout");
                    if (!cnt_opt || *cnt_opt <= 0) {
                        eshkol_error("define-layout '%s' field '%s': array length must be a positive integer",
                                     layout_name.c_str(), fname.c_str());
                        markFatalCodegenError();
                        return false;
                    }
                    field.is_array = true;
                    field.array_count = static_cast<uint64_t>(*cnt_opt);
                    elem_ast = &ftype_ast->operation.call_op.variables[0];
                }

                if (elem_ast->type != ESHKOL_VAR || !elem_ast->variable.id) {
                    eshkol_error("define-layout '%s' field '%s': invalid element type",
                                 layout_name.c_str(), fname.c_str());
                    markFatalCodegenError();
                    return false;
                }
                const std::string tname = elem_ast->variable.id;
                field.type_name = tname;

                uint64_t elem_size = 0, elem_align = 1;
                auto nested_it = hardware_layouts_.find(tname);
                if (nested_it != hardware_layouts_.end()) {
                    field.is_nested_layout = true;
                    elem_size = nested_it->second.size;
                    elem_align = nested_it->second.alignment;
                } else {
                    auto scalar = resolveLowLevelTypeInfo(elem_ast, "define-layout", "field", false);
                    if (!scalar) {
                        markFatalCodegenError();
                        return false;
                    }
                    field.scalar_info = *scalar;
                    if (tname == "usize" || tname == "isize" || scalar->is_pointer) {
                        elem_size = dl.getPointerSize();
                        elem_align = dl.getPointerSize();
                        if (!scalar->is_pointer) {
                            field.scalar_info.llvm_type = dl.getIntPtrType(*context);
                        }
                    } else {
                        elem_size = dl.getTypeAllocSize(scalar->llvm_type);
                        elem_align = dl.getABITypeAlign(scalar->llvm_type).value();
                    }
                }

                const uint64_t eff_align = def.is_packed ? 1 : elem_align;
                cur_offset = align_up(cur_offset, eff_align);
                field.byte_offset = cur_offset;
                field.elem_size = elem_size;
                field.total_size = elem_size * field.array_count;
                field.alignment = eff_align;
                cur_offset += field.total_size;
                max_align = std::max(max_align, eff_align);
            }

            def.field_index[fname] = def.fields.size();
            def.fields.push_back(std::move(field));
        }

        def.alignment = def.is_packed ? 1 : max_align;
        if (def.explicit_align > 0) {
            def.alignment = std::max(def.alignment, def.explicit_align);
        }
        def.size = align_up(cur_offset, def.alignment);
        hardware_layouts_[layout_name] = std::move(def);
        return true;
    }

std::optional<int64_t> EshkolLLVMCodeGen::evaluateConstLayoutExpr(
        const eshkol_ast_t* expr, const char* who) const {
        if (!expr) return std::nullopt;
        if (expr->type == ESHKOL_INT64) return expr->int64_val;
        if (expr->type == ESHKOL_BOOL) return expr->int64_val ? 1 : 0;

        if (expr->type != ESHKOL_OP) {
            eshkol_error("%s: non-constant expression in compile-time layout evaluation", who);
            return std::nullopt;
        }
        const eshkol_operations_t& op = expr->operation;

        if (op.op == ESHKOL_ADD_OP || op.op == ESHKOL_SUB_OP ||
            op.op == ESHKOL_MUL_OP || op.op == ESHKOL_DIV_OP) {
            // Legacy binary AST nodes if emitted
            return std::nullopt;
        }
        if (op.op == ESHKOL_AND_OP) {
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i) {
                auto v = evaluateConstLayoutExpr(&op.sequence_op.expressions[i], who);
                if (!v) return std::nullopt;
                if (*v == 0) return 0;
            }
            return 1;
        }
        if (op.op == ESHKOL_OR_OP) {
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i) {
                auto v = evaluateConstLayoutExpr(&op.sequence_op.expressions[i], who);
                if (!v) return std::nullopt;
                if (*v != 0) return 1;
            }
            return 0;
        }

        if (op.op != ESHKOL_CALL_OP || !op.call_op.func ||
            op.call_op.func->type != ESHKOL_VAR || !op.call_op.func->variable.id) {
            eshkol_error("%s: unsupported expression in compile-time layout evaluation", who);
            return std::nullopt;
        }

        const std::string fn = op.call_op.func->variable.id;
        if (fn == "sizeof" || fn == "alignof") {
            if (op.call_op.num_vars != 1) {
                eshkol_error("%s: %s requires exactly 1 type/layout argument", who, fn.c_str());
                return std::nullopt;
            }
            uint64_t sz = 0, al = 1;
            if (!resolveLayoutTypeMetrics(&op.call_op.variables[0], sz, al, fn.c_str())) {
                return std::nullopt;
            }
            return static_cast<int64_t>(fn == "sizeof" ? sz : al);
        }
        if (fn == "offsetof" || fn == "bit-offset") {
            if (op.call_op.num_vars != 2 ||
                op.call_op.variables[0].type != ESHKOL_VAR || !op.call_op.variables[0].variable.id ||
                op.call_op.variables[1].type != ESHKOL_VAR || !op.call_op.variables[1].variable.id) {
                eshkol_error("%s: %s requires (<layout> <field>)", who, fn.c_str());
                return std::nullopt;
            }
            auto lit = hardware_layouts_.find(op.call_op.variables[0].variable.id);
            if (lit == hardware_layouts_.end()) {
                eshkol_error("%s: unknown layout '%s'", who, op.call_op.variables[0].variable.id);
                return std::nullopt;
            }
            auto fit = lit->second.field_index.find(op.call_op.variables[1].variable.id);
            if (fit == lit->second.field_index.end()) {
                eshkol_error("%s: layout '%s' has no field '%s'",
                             who, op.call_op.variables[0].variable.id,
                             op.call_op.variables[1].variable.id);
                return std::nullopt;
            }
            const HardwareLayoutField& f = lit->second.fields[fit->second];
            return static_cast<int64_t>(fn == "offsetof" ? f.byte_offset : f.bit_offset);
        }
        if (fn == "not" && op.call_op.num_vars == 1) {
            auto a = evaluateConstLayoutExpr(&op.call_op.variables[0], who);
            if (!a) return std::nullopt;
            return (*a == 0) ? 1 : 0;
        }
        if (op.call_op.num_vars == 2) {
            auto a = evaluateConstLayoutExpr(&op.call_op.variables[0], who);
            auto b = evaluateConstLayoutExpr(&op.call_op.variables[1], who);
            if (!a || !b) return std::nullopt;
            if (fn == "+") return *a + *b;
            if (fn == "-") return *a - *b;
            if (fn == "*") return *a * *b;
            if (fn == "quotient" && *b != 0) return *a / *b;
            if (fn == "remainder" && *b != 0) return *a % *b;
            if (fn == "=") return (*a == *b) ? 1 : 0;
            if (fn == "<") return (*a < *b) ? 1 : 0;
            if (fn == "<=") return (*a <= *b) ? 1 : 0;
            if (fn == ">") return (*a > *b) ? 1 : 0;
            if (fn == ">=") return (*a >= *b) ? 1 : 0;
        }

        eshkol_error("%s: unsupported compile-time operator '%s'", who, fn.c_str());
        return std::nullopt;
    }

bool EshkolLLVMCodeGen::evaluateStaticAssert(const eshkol_operations_t* op) {
        if (!op || op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
            eshkol_error("static-assert requires 1 boolean condition and optional message string");
            markFatalCodegenError();
            return false;
        }
        const char* msg = "assertion condition evaluated to false";
        if (op->call_op.num_vars == 2 &&
            op->call_op.variables[1].type == ESHKOL_STRING &&
            op->call_op.variables[1].str_val.ptr) {
            msg = op->call_op.variables[1].str_val.ptr;
        }
        auto val = evaluateConstLayoutExpr(&op->call_op.variables[0], "static-assert");
        if (!val) {
            markFatalCodegenError();
            return false;
        }
        if (*val == 0) {
            eshkol_error("static-assert failed: %s", msg);
            markFatalCodegenError();
            return false;
        }
        return true;
    }

const EshkolLLVMCodeGen::HardwareLayoutField* EshkolLLVMCodeGen::lookupLayoutField(
        const eshkol_ast_t* layout_ast,
        const eshkol_ast_t* field_ast,
        const HardwareLayoutDef** out_layout,
        const char* who) {
        if (!layout_ast || layout_ast->type != ESHKOL_VAR || !layout_ast->variable.id ||
            !field_ast || field_ast->type != ESHKOL_VAR || !field_ast->variable.id) {
            eshkol_error("%s requires symbol names for layout and field", who);
            markFatalCodegenError();
            return nullptr;
        }
        auto lit = hardware_layouts_.find(layout_ast->variable.id);
        if (lit == hardware_layouts_.end()) {
            eshkol_error("%s: unknown layout '%s'", who, layout_ast->variable.id);
            markFatalCodegenError();
            return nullptr;
        }
        auto fit = lit->second.field_index.find(field_ast->variable.id);
        if (fit == lit->second.field_index.end()) {
            eshkol_error("%s: layout '%s' has no field '%s'",
                         who, layout_ast->variable.id, field_ast->variable.id);
            markFatalCodegenError();
            return nullptr;
        }
        if (out_layout) *out_layout = &lit->second;
        return &lit->second.fields[fit->second];
    }

Value* EshkolLLVMCodeGen::emitLayoutFieldAccess(
        const eshkol_operations_t* op,
        bool is_set,
        bool is_volatile,
        bool is_addr,
        const char* who) {
        if (!op || op->call_op.num_vars < 3) {
            eshkol_error("%s requires (<layout> <ptr> <field> ...)", who);
            markFatalCodegenError();
            return is_set ? packNullToTaggedValue() : nullptr;
        }
        const HardwareLayoutDef* layout = nullptr;
        const HardwareLayoutField* field = lookupLayoutField(
            &op->call_op.variables[0], &op->call_op.variables[2], &layout, who);
        if (!layout || !field) {
            return is_set ? packNullToTaggedValue() : nullptr;
        }

        // Validate arity for array vs non-array
        const uint64_t expected_vars = is_set
            ? (field->is_array ? 5 : 4)
            : (field->is_array ? (is_addr ? 4 : 4) : 3);
        const bool allow_array_base_addr = is_addr && field->is_array && op->call_op.num_vars == 3;
        if (op->call_op.num_vars != expected_vars && !allow_array_base_addr) {
            eshkol_error("%s: wrong argument count for field '%s.%s'",
                         who, layout->name.c_str(), field->name.c_str());
            markFatalCodegenError();
            return is_set ? packNullToTaggedValue() : nullptr;
        }

        if (!is_addr && field->is_nested_layout) {
            eshkol_error("%s: nested layout field '%s.%s' must be addressed with field-addr",
                         who, layout->name.c_str(), field->name.c_str());
            markFatalCodegenError();
            return is_set ? packNullToTaggedValue() : nullptr;
        }

        // Tsotchke-chan Invariant #2: volatile RMW on bitfield requires :side-effect-free-read
        if (is_set && is_volatile && field->is_bitfield && !layout->side_effect_free_read) {
            eshkol_error("%s on bitfield '%s.%s' requires :side-effect-free-read on layout '%s' "
                         "(read-modify-write on volatile bitfield may clear read-sensitive hardware flags)",
                         who, layout->name.c_str(), field->name.c_str(), layout->name.c_str());
            markFatalCodegenError();
            return packNullToTaggedValue();
        }

        // Evaluate base pointer
        TypedValue ptr_tv = codegenTypedAST(&op->call_op.variables[1]);
        if (!ptr_tv.llvm_value) {
            return is_set ? packNullToTaggedValue() : nullptr;
        }
        Value* base_ptr = ptr_tv.llvm_value;
        if (base_ptr->getType() == tagged_value_type) {
            Value* raw_i64 = unpackInt64FromTaggedValue(base_ptr);
            base_ptr = builder->CreateIntToPtr(toIntPtr(raw_i64), ptr_type);
        } else if (base_ptr->getType()->isIntegerTy()) {
            base_ptr = builder->CreateIntToPtr(toIntPtr(base_ptr), ptr_type);
        }

        // Compute exact byte offset (plus index * elem_size for array fields)
        Type* idx_ty = module->getDataLayout().getIntPtrType(*context);
        Value* byte_off = ConstantInt::get(idx_ty, field->byte_offset);
        if (field->is_array && !allow_array_base_addr) {
            TypedValue idx_tv = codegenTypedAST(&op->call_op.variables[3]);
            if (!idx_tv.llvm_value) return is_set ? packNullToTaggedValue() : nullptr;
            Value* raw_idx = idx_tv.llvm_value;
            if (raw_idx->getType() == tagged_value_type) {
                raw_idx = unpackInt64FromTaggedValue(raw_idx);
            }
            if (raw_idx->getType() != idx_ty) {
                raw_idx = builder->CreateIntCast(raw_idx, idx_ty, false);
            }
            Value* stride = ConstantInt::get(idx_ty, field->elem_size);
            byte_off = builder->CreateAdd(byte_off, builder->CreateMul(raw_idx, stride));
        }

        Value* field_ptr = builder->CreateGEP(int8_type, base_ptr, byte_off,
                                              layout->name + "_" + field->name + "_ptr");
        if (is_addr) {
            return field_ptr;
        }

        Type* scalar_ty = field->scalar_info.llvm_type;
        const uint64_t access_align_val = layout->is_packed
            ? 1
            : std::min<uint64_t>(layout->alignment, std::max<uint64_t>(1, field->alignment));
        const Align access_align(access_align_val);

        if (!is_set) {
            LoadInst* loaded = builder->CreateAlignedLoad(
                scalar_ty, field_ptr, access_align, is_volatile,
                field->name + "_load");
            Value* result = loaded;
            if (field->is_bitfield) {
                const uint32_t unit_bits = static_cast<uint32_t>(field->elem_size * 8);
                if (field->bit_offset > 0) {
                    result = builder->CreateLShr(
                        result, ConstantInt::get(scalar_ty, field->bit_offset),
                        field->name + "_shr");
                }
                if (field->bit_width < unit_bits) {
                    const uint64_t mask = (uint64_t{1} << field->bit_width) - 1;
                    result = builder->CreateAnd(
                        result, ConstantInt::get(scalar_ty, mask),
                        field->name + "_mask");
                }
            }
            if (field->scalar_info.is_pointer) {
                return result;
            }
            if (!result->getType()->isIntegerTy(64)) {
                return builder->CreateIntCast(
                    result, int64_type, field->scalar_info.is_signed_integer,
                    field->name + "_ext");
            }
            return result;
        }

        // Field write
        const size_t val_idx = field->is_array ? 4 : 3;
        TypedValue val_tv = codegenTypedAST(&op->call_op.variables[val_idx]);
        if (!val_tv.llvm_value) return packNullToTaggedValue();
        Value* raw_val = coerceValueToLowLevelScalar(val_tv, field->scalar_info, who);
        if (!raw_val) return packNullToTaggedValue();

        if (!field->is_bitfield) {
            builder->CreateAlignedStore(raw_val, field_ptr, access_align, is_volatile);
            return packNullToTaggedValue();
        }

        // Bitfield read-modify-write over enclosing unsigned storage unit
        const uint32_t unit_bits = static_cast<uint32_t>(field->elem_size * 8);
        const uint64_t mask = (field->bit_width >= 64)
            ? ~uint64_t{0}
            : ((uint64_t{1} << field->bit_width) - 1);
        const uint64_t clear_mask = ~(mask << field->bit_offset);
        LoadInst* cur_word = builder->CreateAlignedLoad(
            scalar_ty, field_ptr, access_align, is_volatile,
            field->name + "_rmw_load");
        Value* cleared = builder->CreateAnd(
            cur_word, ConstantInt::get(scalar_ty, clear_mask),
            field->name + "_rmw_clear");
        Value* masked_new = (field->bit_width < unit_bits)
            ? builder->CreateAnd(raw_val, ConstantInt::get(scalar_ty, mask))
            : raw_val;
        Value* shifted_new = (field->bit_offset > 0)
            ? builder->CreateShl(masked_new, ConstantInt::get(scalar_ty, field->bit_offset))
            : masked_new;
        Value* updated = builder->CreateOr(cleared, shifted_new, field->name + "_rmw_or");
        builder->CreateAlignedStore(updated, field_ptr, access_align, is_volatile);
        return packNullToTaggedValue();
    }

std::optional<AtomicOrdering> EshkolLLVMCodeGen::resolveFenceOrdering(const eshkol_ast_t* ordering_ast,
                                                       const char* builtin_name) const {
        if (!ordering_ast || ordering_ast->type != ESHKOL_VAR || !ordering_ast->variable.id) {
            eshkol_error("%s expects a fence ordering as its first argument", builtin_name);
            return std::nullopt;
        }

        const std::string ordering_name = ordering_ast->variable.id;
        if (ordering_name == "acquire") {
            return AtomicOrdering::Acquire;
        }
        if (ordering_name == "release") {
            return AtomicOrdering::Release;
        }
        if (ordering_name == "acq-rel") {
            return AtomicOrdering::AcquireRelease;
        }
        if (ordering_name == "seq-cst") {
            return AtomicOrdering::SequentiallyConsistent;
        }

        eshkol_error("%s does not support fence ordering '%s'",
                     builtin_name, ordering_ast->variable.id);
        return std::nullopt;
    }

std::optional<AtomicOrdering> EshkolLLVMCodeGen::resolveAtomicOrdering(const eshkol_ast_t* ordering_ast,
                                                        const char* builtin_name,
                                                        bool for_store) const {
        if (!ordering_ast || ordering_ast->type != ESHKOL_VAR || !ordering_ast->variable.id) {
            eshkol_error("%s expects a memory ordering designator", builtin_name);
            return std::nullopt;
        }

        const std::string ordering_name = ordering_ast->variable.id;
        if (ordering_name == "relaxed") {
            return AtomicOrdering::Monotonic;
        }
        if (ordering_name == "seq-cst") {
            return AtomicOrdering::SequentiallyConsistent;
        }
        if (!for_store && ordering_name == "acquire") {
            return AtomicOrdering::Acquire;
        }
        if (for_store && ordering_name == "release") {
            return AtomicOrdering::Release;
        }

        eshkol_error("%s does not support memory ordering '%s' for %s",
                     builtin_name, ordering_ast->variable.id,
                     for_store ? "atomic stores" : "atomic loads");
        return std::nullopt;
    }

std::optional<AtomicOrdering> EshkolLLVMCodeGen::resolveAtomicRMWOrdering(const eshkol_ast_t* ordering_ast,
                                                           const char* builtin_name) const {
        if (!ordering_ast || ordering_ast->type != ESHKOL_VAR || !ordering_ast->variable.id) {
            eshkol_error("%s expects a memory ordering designator", builtin_name);
            return std::nullopt;
        }

        const std::string ordering_name = ordering_ast->variable.id;
        if (ordering_name == "relaxed") {
            return AtomicOrdering::Monotonic;
        }
        if (ordering_name == "acquire") {
            return AtomicOrdering::Acquire;
        }
        if (ordering_name == "release") {
            return AtomicOrdering::Release;
        }
        if (ordering_name == "acq-rel") {
            return AtomicOrdering::AcquireRelease;
        }
        if (ordering_name == "seq-cst") {
            return AtomicOrdering::SequentiallyConsistent;
        }

        eshkol_error("%s does not support memory ordering '%s' for atomic read-modify-write operations",
                     builtin_name, ordering_ast->variable.id);
        return std::nullopt;
    }

std::optional<AtomicOrdering> EshkolLLVMCodeGen::resolveAtomicCmpXchgFailureOrdering(
        const eshkol_ast_t* ordering_ast,
        const char* builtin_name) const {
        if (!ordering_ast || ordering_ast->type != ESHKOL_VAR || !ordering_ast->variable.id) {
            eshkol_error("%s expects a failure memory ordering designator", builtin_name);
            return std::nullopt;
        }

        const std::string ordering_name = ordering_ast->variable.id;
        if (ordering_name == "relaxed") {
            return AtomicOrdering::Monotonic;
        }
        if (ordering_name == "acquire") {
            return AtomicOrdering::Acquire;
        }
        if (ordering_name == "seq-cst") {
            return AtomicOrdering::SequentiallyConsistent;
        }

        eshkol_error("%s failure ordering must be relaxed, acquire, or seq-cst",
                     builtin_name);
        return std::nullopt;
    }

bool EshkolLLVMCodeGen::isAtomicCmpXchgFailureOrderingAllowed(AtomicOrdering success_ordering,
                                               AtomicOrdering failure_ordering) const {
        switch (success_ordering) {
            case AtomicOrdering::Monotonic:
                return failure_ordering == AtomicOrdering::Monotonic;
            case AtomicOrdering::Acquire:
                return failure_ordering == AtomicOrdering::Monotonic ||
                       failure_ordering == AtomicOrdering::Acquire;
            case AtomicOrdering::Release:
                return failure_ordering == AtomicOrdering::Monotonic;
            case AtomicOrdering::AcquireRelease:
                return failure_ordering == AtomicOrdering::Monotonic ||
                       failure_ordering == AtomicOrdering::Acquire;
            case AtomicOrdering::SequentiallyConsistent:
                return failure_ordering == AtomicOrdering::Monotonic ||
                       failure_ordering == AtomicOrdering::Acquire ||
                       failure_ordering == AtomicOrdering::SequentiallyConsistent;
            default:
                return false;
        }
    }

Align EshkolLLVMCodeGen::lowLevelABIAlignment(Type* type) const {
        return module->getDataLayout().getABITypeAlign(type);
    }

    static EshkolTagSet ascriptionTags(const hott_type_expr_t* type) {
        if (!type) return 0;
        switch (type->kind) {
            case HOTT_TYPE_SUM:
                return ascriptionTags(type->sum.left) | ascriptionTags(type->sum.right);
            case HOTT_TYPE_NUMBER: return eshkol_ground_type_tags("number");
            case HOTT_TYPE_ARROW:
            case HOTT_TYPE_DEPENDENT: return eshkol_ground_type_tags("procedure");
            case HOTT_TYPE_PRODUCT:
            case HOTT_TYPE_SIGMA:
            case HOTT_TYPE_PAIR: return eshkol_ground_type_tags("pair");
            case HOTT_TYPE_LIST: return eshkol_ground_type_tags("list");
            case HOTT_TYPE_VECTOR: return eshkol_ground_type_tags("vector");
            case HOTT_TYPE_TENSOR: return eshkol_ground_type_tags("tensor");
            case HOTT_TYPE_FORALL: return ascriptionTags(type->forall.body);
            case HOTT_TYPE_REFINE: return ascriptionTags(type->refine.base);
            case HOTT_TYPE_APP: return eshkol_ground_type_tags(type->app.head);
            default: return eshkol_ground_type_tags(hott_type_to_string(type));
        }
    }

eshkol::hott::TypeId EshkolLLVMCodeGen::resolveDeclaredHottTypeId(const hott_type_expr_t* type_expr) const {
        using namespace eshkol::hott;

        if (!type_expr) {
            return BuiltinTypes::Value;
        }

        switch (type_expr->kind) {
            case HOTT_TYPE_INTEGER:
                return BuiltinTypes::Int64;
            case HOTT_TYPE_REAL:
                return BuiltinTypes::Float64;
            case HOTT_TYPE_NUMBER:
                return BuiltinTypes::Number;
            case HOTT_TYPE_BOOLEAN:
                return BuiltinTypes::Boolean;
            case HOTT_TYPE_STRING:
                return BuiltinTypes::String;
            case HOTT_TYPE_CHAR:
                return BuiltinTypes::Char;
            case HOTT_TYPE_SYMBOL:
                return BuiltinTypes::Symbol;
            case HOTT_TYPE_NULL:
                return BuiltinTypes::Null;
            case HOTT_TYPE_ANY:
                return BuiltinTypes::Value;
            case HOTT_TYPE_NOTHING:
                return BuiltinTypes::Invalid;
            case HOTT_TYPE_LIST:
                return BuiltinTypes::List;
            case HOTT_TYPE_VECTOR:
                return BuiltinTypes::Vector;
            case HOTT_TYPE_TENSOR:
                return BuiltinTypes::Tensor;
            case HOTT_TYPE_POINTER:
                return BuiltinTypes::Pointer;
            case HOTT_TYPE_PAIR:
            case HOTT_TYPE_PRODUCT:
            case HOTT_TYPE_SUM:
                return BuiltinTypes::Pair;
            case HOTT_TYPE_ARROW:
                return BuiltinTypes::Function;
            case HOTT_TYPE_FORALL:
                return type_expr->forall.body ? resolveDeclaredHottTypeId(type_expr->forall.body)
                                              : BuiltinTypes::Value;
            case HOTT_TYPE_REFINE:  // erased to its base (ADR-0044)
                return type_expr->refine.base ? resolveDeclaredHottTypeId(type_expr->refine.base)
                                              : BuiltinTypes::Value;
            // The dependent type language erases to the runtime types its
            // values have (ADR-0042): a Pi is a procedure, a Sigma a pair, a
            // length-indexed vector a vector.
            case HOTT_TYPE_DEPENDENT:
                return BuiltinTypes::Function;
            case HOTT_TYPE_SIGMA:
                return BuiltinTypes::Pair;
            case HOTT_TYPE_APP:
                if (type_expr->app.head && std::string(type_expr->app.head) == "vector") {
                    return BuiltinTypes::Vector;
                }
                return BuiltinTypes::Value;
            case HOTT_TYPE_VAR:
                if (type_expr->var_name) {
                    auto builtin = ctx_->hottTypes().lookupType(type_expr->var_name);
                    if (builtin) {
                        return *builtin;
                    }
                }
                return BuiltinTypes::Value;
            default:
                return BuiltinTypes::Value;
        }
    }

uint8_t EshkolLLVMCodeGen::closureReturnCategoryForHottType(eshkol::hott::TypeId hott_type) const {
        using namespace eshkol::hott;

        if (hott_type == BuiltinTypes::Boolean) {
            return CLOSURE_RETURN_BOOL;
        }
        if (hott_type == BuiltinTypes::String) {
            return CLOSURE_RETURN_STRING;
        }
        if (hott_type == BuiltinTypes::Null || hott_type == BuiltinTypes::Invalid) {
            return CLOSURE_RETURN_VOID;
        }
        if (ctx_->hottTypes().isFunctionType(hott_type) || hott_type == BuiltinTypes::Function) {
            return CLOSURE_RETURN_FUNCTION;
        }
        if (hott_type == BuiltinTypes::Vector || hott_type == BuiltinTypes::Tensor) {
            return CLOSURE_RETURN_VECTOR;
        }
        if (hott_type == BuiltinTypes::List || hott_type == BuiltinTypes::Pair) {
            return CLOSURE_RETURN_LIST;
        }
        if (hott_type == BuiltinTypes::Value || hott_type == BuiltinTypes::Symbol) {
            return CLOSURE_RETURN_UNKNOWN;
        }
        if (ctx_->hottTypes().isSubtype(hott_type, BuiltinTypes::Integer) ||
            ctx_->hottTypes().isSubtype(hott_type, BuiltinTypes::Real) ||
            hott_type == BuiltinTypes::Number ||
            hott_type == BuiltinTypes::Char) {
            return CLOSURE_RETURN_SCALAR;
        }
        return CLOSURE_RETURN_UNKNOWN;
    }

TypedValue EshkolLLVMCodeGen::detectValueType(Value* llvm_val) {
        if (!llvm_val) return TypedValue();
        
        if (llvm_val->getType() == tagged_value_type) {
            // Extract type tag from tagged_value
            Value* type_tag = getTaggedValueType(llvm_val);
            Value* base_type = getBaseType(type_tag);

            // Check if it's a double
            Value* is_double = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            
            // Branch to unpack the correct type
            Function* current_func = builder->GetInsertBlock()->getParent();
            BasicBlock* double_block = BasicBlock::Create(*context, "detect_double", current_func);
            BasicBlock* int_block = BasicBlock::Create(*context, "detect_int", current_func);
            BasicBlock* merge_block = BasicBlock::Create(*context, "detect_merge", current_func);
            
            builder->CreateCondBr(is_double, double_block, int_block);
            
            // Unpack as double and create TypedValue
            builder->SetInsertPoint(double_block);
            Value* double_val = unpackDoubleFromTaggedValue(llvm_val);
            // Bitcast to int64 for storage BEFORE branching (must be in same block)
            Value* double_as_int = builder->CreateBitCast(double_val, int64_type);
            builder->CreateBr(merge_block);
            BasicBlock* double_exit = builder->GetInsertBlock();

            // Unpack as int64 and create TypedValue
            builder->SetInsertPoint(int_block);
            Value* int_val = unpackInt64FromTaggedValue(llvm_val);
            builder->CreateBr(merge_block);
            BasicBlock* int_exit = builder->GetInsertBlock();

            // Return TypedValue with int64 value
            // The type will be determined by the cons cell storage
            builder->SetInsertPoint(merge_block);
            // PHI nodes must be at the top of the basic block
            PHINode* value_phi = builder->CreatePHI(int64_type, 2);
            value_phi->addIncoming(double_as_int, double_exit);
            value_phi->addIncoming(int_val, int_exit);

            // Create type PHI to track whether it's int or double
            PHINode* type_phi = builder->CreatePHI(int8_type, 2);
            type_phi->addIncoming(ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE), double_exit);
            type_phi->addIncoming(ConstantInt::get(int8_type, ESHKOL_VALUE_INT64), int_exit);
            
            // Return TypedValue with runtime type - but we can't do this statically
            // For now, assume int64 and let the caller handle conversion
            return TypedValue(value_phi, ESHKOL_VALUE_INT64, true);
        }
        
        Type* val_type = llvm_val->getType();
        if (val_type->isIntegerTy(64)) {
            // CRITICAL FIX: Check if i64 came from PtrToInt (tensor/cons pointers)
            // Distinguish tensor pointers from cons cell pointers using name heuristics
            if (isa<PtrToIntInst>(llvm_val)) {
                PtrToIntInst* ptoi = dyn_cast<PtrToIntInst>(llvm_val);
                if (ptoi) {
                    // Heuristic: tensor operations have specific naming patterns
                    std::string name = ptoi->getName().str();
                    if (name.find("ptr_to_usize") != std::string::npos ||
                        name.find("ptr_bits") != std::string::npos) {
                        eshkol_debug("detectValueType: pointer conversion bits (%s), treating as INT64", name.c_str());
                        return TypedValue(llvm_val, ESHKOL_VALUE_INT64,
                                          eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (name.find("tensor") != std::string::npos ||
                        name.find("vector") != std::string::npos ||
                        name.find("gradient") != std::string::npos ||
                        name.find("jacobian") != std::string::npos ||
                        name.find("hessian") != std::string::npos) {
                        eshkol_debug("detectValueType: i64 from tensor PtrToInt (%s)", name.c_str());
                        return TypedValue(llvm_val, ESHKOL_VALUE_HEAP_PTR, true);
                    }
                }
                eshkol_debug("detectValueType: i64 from PtrToInt, treating as CONS_PTR");
                return TypedValue(llvm_val, ESHKOL_VALUE_HEAP_PTR, true);
            }
            return TypedValue(llvm_val, ESHKOL_VALUE_INT64, true);
        } else if (val_type->isIntegerTy(1)) {
            // LLVM i1 is Eshkol boolean — must tag explicitly, otherwise
            // the default-case NULL below would discard the value.
            return TypedValue(llvm_val, ESHKOL_VALUE_BOOL, true);
        } else if (val_type->isDoubleTy()) {
            return TypedValue(llvm_val, ESHKOL_VALUE_DOUBLE, false);
        } else if (val_type->isPointerTy()) {
            Value* as_int = builder->CreatePtrToInt(llvm_val, int64_type);
            // HOMOICONIC FIX: Check if this is a Function* (lambda)
            if (isa<Function>(llvm_val)) {
                // Return FUNCTION POINTER (for execution) with LAMBDA_SEXPR type (for display lookup)
                // Display code will use var_sexpr alias to find the S-expression
                eshkol_debug("detectValueType: Function* detected, tagging as LAMBDA_SEXPR");
                return TypedValue(as_int, ESHKOL_VALUE_CALLABLE, true);
            }
            return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, true);
        }
        
        return TypedValue(
            ConstantInt::get(int64_type, 0),
            ESHKOL_VALUE_NULL,
            true
        );
    }

Value* EshkolLLVMCodeGen::typedValueToTaggedValue(const TypedValue& tv) {
        // HoTT PROOF ERASURE: If this is a proof type, return null (proofs have no runtime representation)
        if (tv.shouldErase()) {
            eshkol_debug("typedValueToTaggedValue: erasing proof type (HoTT TypeId %u)", tv.hott_type.id);
            return packNullToTaggedValue();
        }

        if (!tv.llvm_value) {
            return packNullToTaggedValue();
        }

        Type* llvm_type = tv.llvm_value->getType();

        // CRITICAL: If already a tagged_value, return as-is (don't double-pack!)
        if (llvm_type == tagged_value_type) {
            return tv.llvm_value;
        }

        // CRITICAL FIX: Check LLVM type for doubles FIRST
        // This handles cases where TypedValue type is mismatched (e.g., loaded from variable)
        if (llvm_type->isDoubleTy()) {
            return packDoubleToTaggedValue(tv.llvm_value);
        }

        if (tv.hott_type == eshkol::hott::BuiltinTypes::Pointer) {
            Value* ptr_bits = tv.llvm_value;
            if (llvm_type->isPointerTy()) {
                ptr_bits = builder->CreatePtrToInt(tv.llvm_value, int64_type, "ptr_bits");
            } else if (llvm_type->isIntegerTy() && llvm_type != int64_type) {
                ptr_bits = builder->CreateIntCast(tv.llvm_value, int64_type, false, "ptr_bits");
            }
            return packInt64ToTaggedValue(ptr_bits, true);
        }

        // For other types, use TypedValue semantic type
        if (tv.isInt64()) {
            return packInt64ToTaggedValue(tv.llvm_value, tv.is_exact);
        } else if (tv.isDouble()) {
            // Shouldn't reach here (caught above), but handle anyway
            return packDoubleToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_CHAR) {
            return packCharToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            // Legacy CONS_PTR - pack as HEAP_PTR (consolidated format)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            // Consolidated heap pointer (cons, string, vector, etc. with header)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            // Consolidated callable (closure, lambda, etc. with header)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE);
        // MIGRATION: Legacy types now output as consolidated HEAP_PTR (subtype in header)
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        // MIGRATION: Legacy callable types now output as consolidated CALLABLE (subtype in header)
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE, tv.flags);
        } else if (tv.type == ESHKOL_VALUE_BOOL) {
            // BOOL FIX: Handle boolean values for list storage
            return packBoolToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE);
        } else if (tv.isNull()) {
            return packNullToTaggedValue();
        }

        // Fallback: null tagged value
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::polymorphicAdd(Value* left_tagged, Value* right_tagged) {
        return arith_->add(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicSub(Value* left_tagged, Value* right_tagged) {
        return arith_->sub(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicUnaryNeg(Value* operand) {
        // IEEE-754 signed-zero preservation: (- 0.0) must emit fneg (-0.0),
        // not 0.0 - 0.0 (+0.0). Non-double operands delegate to
        // polymorphicSub(0, operand) so exact integers (including INT64_MIN
        // bignum promotion), i128, bignums, rationals, complex, dual, AD nodes,
        // Taylor towers, vectors, and tensors keep full numeric-tower dispatch.
        Value* type_tag = tagged_->getType(operand);
        Value* base_type = tagged_->getBaseType(type_tag);
        Value* is_double = builder->CreateICmpEQ(
            base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* dbl_bb = BasicBlock::Create(*context, "unary_neg_double", func);
        BasicBlock* other_bb = BasicBlock::Create(*context, "unary_neg_other", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "unary_neg_merge", func);

        builder->CreateCondBr(is_double, dbl_bb, other_bb);

        builder->SetInsertPoint(dbl_bb);
        Value* dbl_val = tagged_->unpackDouble(operand);
        Value* neg_dbl = builder->CreateFNeg(dbl_val, "fneg");
        Value* dbl_res = tagged_->packDouble(neg_dbl);
        BasicBlock* dbl_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(other_bb);
        Value* zero = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        Value* other_res = polymorphicSub(zero, operand);
        BasicBlock* other_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "unary_neg_res");
        phi->addIncoming(dbl_res, dbl_exit);
        phi->addIncoming(other_res, other_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::polymorphicMul(Value* left_tagged, Value* right_tagged) {
        return arith_->mul(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicDiv(Value* left_tagged, Value* right_tagged) {
        return arith_->div(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicCompare(Value* left_tagged, Value* right_tagged,
                             const std::string& operation) {
        return arith_->compare(left_tagged, right_tagged, operation);
    }

Function* EshkolLLVMCodeGen::polymorphicAdd() {
        std::string func_name = "polymorphic_add_2arg";
        
        // Check if already created
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        // Create function type: (tagged_value, tagged_value) -> tagged_value
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        // Save current insertion point
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        // Call polymorphic add helper
        Value* result = polymorphicAdd(left, right);
        builder->CreateRet(result);
        
        // Restore insertion point
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicSub() {
        std::string func_name = "polymorphic_sub_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicSub(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicMul() {
        std::string func_name = "polymorphic_mul_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicMul(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicDiv() {
        std::string func_name = "polymorphic_div_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicDiv(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Value* EshkolLLVMCodeGen::languageCoverageString(const std::string& value) {
        auto it = coverage_string_cache_.find(value);
        if (it != coverage_string_cache_.end()) {
            return it->second;
        }
        Value* ptr = eshkol::llvm_compat::createGlobalString(*builder,
            value, "eshkol_language_coverage_string");
        coverage_string_cache_.emplace(value, ptr);
        return ptr;
    }

bool EshkolLLVMCodeGen::canEmitCoverageHooks(Function* function) const {
        return language_coverage_enabled_ && !freestanding_codegen_ &&
               !freestanding_kernel_codegen_ && function &&
               !no_alloc_functions_.count(function) &&
               !interrupt_functions_.count(function);
    }

void EshkolLLVMCodeGen::emitLanguageCoverage(const eshkol_ast_t* ast) {
        if (!language_coverage_enabled_ || !ast || ast->type != ESHKOL_OP) {
            return;
        }

        const char* source_path =
            g_source_filepath.empty() ? "<unknown>" : g_source_filepath.c_str();
        eshkol_language_coverage_codegen(
            source_path,
            ast->line,
            ast->column,
            static_cast<uint32_t>(ast->operation.op));

        BasicBlock* site_block = builder->GetInsertBlock();
        if (!site_block || !site_block->getParent() ||
            eshkol::llvm_compat::terminatorOrNull(site_block)) {
            return;
        }
        Function* site_function = site_block->getParent();
        if (!canEmitCoverageHooks(site_function)) return;
        Module& site_module = *site_function->getParent();

        Type* void_type = Type::getVoidTy(*context);
        Type* ptr_type = PointerType::getUnqual(*context);
        Type* i8_type = Type::getInt8Ty(*context);
        Type* i32_type = Type::getInt32Ty(*context);
        Value* source = languageCoverageString(source_path);
        Value* line = ConstantInt::get(i32_type, ast->line);
        Value* column = ConstantInt::get(i32_type, ast->column);
        Value* operation = ConstantInt::get(
            i32_type, static_cast<uint32_t>(ast->operation.op));

        // First-execution guard (the SanitizerCoverage guard pattern).
        //
        // The runtime writes a record only the first time a site executes,
        // so every later call into it is pure overhead; in a hot loop that
        // was one call per iteration. Each emitted site therefore owns a
        // private i8 guard in the module that holds the site. Private
        // linkage keeps guards from ever colliding across AOT objects, JIT
        // and REPL modules, or --shared-lib builds. After the first
        // execution a site costs one load and one predicted branch.
        //
        // The load/store pair is deliberately unsynchronised: two threads
        // can both observe 0 and both enter the hooks. That race is benign,
        // because the runtime still deduplicates every record, so it can
        // only cost a redundant hook call, never a lost or duplicated record.
        //
        // The builder ends in a fresh, unterminated continuation block, so
        // the node's own codegen proceeds as it did when the hooks were
        // emitted inline. Callers read GetInsertBlock() after codegen for
        // PHI incoming edges, and allocas go through entry-block builders.
        auto* guard = new GlobalVariable(
            site_module, i8_type, /*isConstant=*/false,
            GlobalValue::PrivateLinkage, ConstantInt::get(i8_type, 0),
            "eshkol_language_coverage_guard");
        Value* seen = builder->CreateLoad(i8_type, guard, "coverage_seen");
        Value* first_execution = builder->CreateICmpEQ(
            seen, ConstantInt::get(i8_type, 0), "coverage_first");
        BasicBlock* record_block =
            BasicBlock::Create(*context, "coverage_record", site_function);
        BasicBlock* resume_block =
            BasicBlock::Create(*context, "coverage_resume", site_function);
        builder->CreateCondBr(
            first_execution, record_block, resume_block,
            MDBuilder(*context).createBranchWeights(1, (1U << 20) - 1));

        builder->SetInsertPoint(record_block);
        builder->CreateStore(ConstantInt::get(i8_type, 1), guard);

        FunctionCallee op_hook = site_module.getOrInsertFunction(
            "eshkol_language_coverage_exec_op",
            FunctionType::get(void_type,
                              {ptr_type, i32_type, i32_type, i32_type},
                              false));
        builder->CreateCall(op_hook, {source, line, column, operation});

        if (ast->operation.op == ESHKOL_CALL_OP &&
            ast->operation.call_op.func &&
            ast->operation.call_op.func->type == ESHKOL_VAR &&
            ast->operation.call_op.func->variable.id &&
            *ast->operation.call_op.func->variable.id) {
            Value* name = languageCoverageString(
                ast->operation.call_op.func->variable.id);
            FunctionCallee call_hook = site_module.getOrInsertFunction(
                "eshkol_language_coverage_exec_call",
                FunctionType::get(void_type,
                                  {ptr_type, i32_type, i32_type, ptr_type},
                                  false));
            builder->CreateCall(call_hook, {source, line, column, name});
        }

        builder->CreateBr(resume_block);
        builder->SetInsertPoint(resume_block);
    }

Value* EshkolLLVMCodeGen::codegenAST(const eshkol_ast_t* ast) {
        // Code generation rides on heap continuation frames, so nesting costs
        // no native stack — except where a caller re-enters it synchronously,
        // as the call-result and quoted-data paths do. A CODE form nests as
        // deeply as the reader could read it, and reading has no depth limit,
        // so this driver asks for stack headroom and refuses in words rather
        // than descending past its bound. Quoted DATA does not reach here
        // deeply: its spine is flattened before anything is emitted.
        if (!eshkol_stack_headroom_ok()) {
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        eshkol_reader_max_pass_depth(),
                                        message, sizeof(message));
            codegen_error_at(ast, "expression nesting too deep: %s", message);
            return nullptr;
        }
        return codegenASTTask(ast).run();
    }

// Resolve a held reference at use time. The runtime only consults maps for
// pointer-bearing tags while a region is active. Keep scalar payloads and
// the remaining tag fields intact, including exactness and AD metadata.
static Value* resolveRegionAlias(IRBuilder<>& b, Module& module, Type* tagged, Value* value) {
    if (!value || value->getType() != tagged || isa<Constant>(value) ||
        eshkol::llvm_compat::terminatorOrNull(b.GetInsertBlock())) return value;
    auto resolve = module.getOrInsertFunction("eshkol_region_resolve_payload",
        FunctionType::get(b.getInt64Ty(), {b.getInt64Ty(), b.getInt32Ty()}, false));
    Value* tag = b.CreateZExt(b.CreateExtractValue(value, {0}), b.getInt32Ty());
    Value* data = b.CreateExtractValue(value, {4});
    Value* current = b.CreateCall(resolve, {data, tag}, "region_alias");
    return b.CreateInsertValue(value, current, {4});
}

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenASTTask(const eshkol_ast_t* ast) {
        if (!ast || codegen_depth_exceeded_) co_return nullptr;

        const bool new_depth_level = (ast != codegen_depth_ast_);
        const size_t pass_depth_budget = eshkol_reader_max_pass_depth();
        if (new_depth_level && pass_depth_budget != 0 &&
            codegen_ast_depth_ >= pass_depth_budget) {
            codegen_depth_exceeded_ = true;
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        pass_depth_budget, message, sizeof(message));
            eshkol_error("expression nesting too deep: %s", message);
            markFatalCodegenError();
            co_return nullptr;
        }
        struct ScopedAstDepth {
            size_t& depth;
            const eshkol_ast_t*& current;
            const eshkol_ast_t* prev;
            bool counted;
            ScopedAstDepth(size_t& d, const eshkol_ast_t*& c, const eshkol_ast_t* n, bool b)
                : depth(d), current(c), prev(c), counted(b) {
                if (counted) ++depth;
                current = n;
            }
            ~ScopedAstDepth() {
                current = prev;
                if (counted) --depth;
            }
        } ast_depth_guard(codegen_ast_depth_, codegen_depth_ast_, ast, new_depth_level);

        // ADR-0000 Stage 1: resolve this node's location through the
        // NodeId -> SourceSpan substrate rather than by reading location
        // fields off the node.
        //
        // This is the first consumer moved onto the substrate, and it is the
        // diagnostics path on purpose: it is where a location is either right
        // or actively misleading, and it is the path ESH-0364 and ESH-0365
        // both landed on. What changes is WHERE the answer comes from. What
        // does not change is the answer: the span was recorded by the parser
        // from the same token that set `line`/`column`, so every location this
        // emits is identical to the one it emitted before — the substrate is
        // additive, and this consumer proves it is real by depending on it.
        //
        // The difference the substrate makes is structural. Today a node's
        // FILE is knowable only for top-level forms (`source_file_id` is
        // stamped there and nowhere else) and every inner node borrows the
        // ambient context of whatever traversal reached it. In the span table
        // every node the parser stamped carries its own file, so the answer
        // stops depending on the traversal. The fallback below keeps the
        // ambient-inheritance behaviour exactly for nodes the substrate does
        // not know — a node synthesized after parsing, or one carrying a
        // garbage id the tag check rejected.
        eshkol_source_span_t span;
        const bool span_ok = eshkol_node_span_lookup(ast->node_id, &span);
        if (eshkol_node_identity_stats_enabled()) {
            eshkol_node_identity_record_lookup(
                span_ok,
                span_ok && span.start_line > 0,
                span_ok && span.has_extent);
        }

        // ESH-0364: adopt this form's originating file as the source context, so
        // `line`/`column` are reported against the file they were measured in.
        // Placed here rather than in the callers because generateLLVMIR walks the
        // top-level array from several loops (externs, function defines, global
        // defines) and createMainWrapper/createLibraryInitFunction walk it again
        // — one scope at the single entry point covers every one of them, and
        // any future walk, for free.
        ScopedAstProvenance provenance(
            (span_ok && span.file_id != 0) ? span.file_id : ast->source_file_id);

        // Update source location for error context
        const uint32_t src_line =
            (span_ok && span.start_line > 0) ? span.start_line : ast->line;
        const uint32_t src_column =
            (span_ok && span.start_line > 0) ? span.start_column : ast->column;
        if (src_line > 0) {
            current_source_line = src_line;
            current_source_column = src_column;
            // Mirror into CodegenContext so sub-codegens (e.g. ArithmeticCodegen)
            // can emit a "file:line:col:" prefix on runtime type errors.
            if (ctx_) {
                ctx_->setCurrentSourceLocation(g_source_filepath,
                                               src_line, src_column);
            }
        }

        // AST nodes built by hand while generating this node (desugarings
        // performed during codegen) are born with this node's location, or
        // with the nearest enclosing located node's when it has none.
        EshkolAstBirthLocationScope birth_location(src_line, src_column);

        // DWARF DEBUG INFO: Set source location on builder for subsequent
        // instructions. Always re-anchored to the function being emitted into --
        // a node with no line of its own must still not leave a location scoped
        // to a previously emitted function in place. See anchorDebugLocation.
        anchorDebugLocation(ast->line > 0 ? ast->line : 0,
                            ast->line > 0 ? ast->column : 0);

        emitLanguageCoverage(ast);

        switch (ast->type) {
            case ESHKOL_INVALID:
                // Invalid AST node - treat as null (empty list, etc.)
                eshkol_debug("codegenAST: ESHKOL_INVALID node, treating as null");
                co_return packNullToTaggedValue();

            case ESHKOL_UINT8:
            case ESHKOL_UINT16:
            case ESHKOL_UINT32:
            case ESHKOL_UINT64:
                // Handle unsigned integers - type 0 (UINT8) with value 0 often represents null
                if (ast->type == ESHKOL_UINT8 && ast->int64_val == 0) {
                    co_return packNullToTaggedValue();
                }
                co_return ConstantInt::get(int64_type, ast->int64_val);

            case ESHKOL_INT8:
            case ESHKOL_INT16:
            case ESHKOL_INT32:
            case ESHKOL_INT64:
                co_return ConstantInt::get(int64_type, ast->int64_val);
                
            case ESHKOL_DOUBLE:
                co_return ConstantFP::get(double_type, ast->double_val);
                
            case ESHKOL_STRING: {
                // String literals use internStringWithHeader to create globals with headers.
                // This allows consistent use of HEAP_PTR for all heap/string types.
                //
                // NUL PRESERVATION (#247): construct std::string with explicit
                // (ptr, len) so embedded NULs from `\0` / `\x00;` escapes
                // survive. Passing the raw `char*` would implicitly call
                // std::string(const char*) which uses strlen and truncates at
                // the first NUL — `(string-length "\0")` then returned 0
                // even though make-string preserved NULs correctly. The AST's
                // str_val.size includes a trailing NUL byte (parser.cpp:759),
                // so the actual payload length is size - 1.
                size_t payload_len = ast->str_val.size > 0 ? ast->str_val.size - 1 : 0;
                std::string str_data(ast->str_val.ptr, payload_len);
                Value* str_ptr = ctx_->internStringWithHeader(str_data, HEAP_SUBTYPE_STRING);
                co_return packPtrToTaggedValue(str_ptr, ESHKOL_VALUE_HEAP_PTR);
            }
                
            case ESHKOL_VAR: {
                Value* value = codegenVariable(ast);
                if (!freestanding_codegen_ && !wasm_codegen_)
                    value = resolveRegionAlias(*builder, *module, tagged_value_type, value);
                co_return value;
            }
                
            case ESHKOL_OP: {
                if (ast->operation.op == ESHKOL_DEFINE_OP) {
                    co_return codegenDefine(ast);
                }
                Value* result = co_await codegenOperationTask(&ast->operation);
                // A value loaded from a pair, vector or another procedure
                // may be an alias that predates a cross-region store.
                if (!freestanding_codegen_ && !wasm_codegen_ && ast->operation.op == ESHKOL_CALL_OP)
                    result = resolveRegionAlias(*builder, *module, tagged_value_type, result);
                co_return result;
            }
                
            case ESHKOL_CONS:
                co_return codegenConsCell(ast);
                
            case ESHKOL_TENSOR:
                co_return codegenTensor(ast);

            case ESHKOL_CHAR:
                co_return packCharToTaggedValue(
                    ConstantInt::get(int64_type, ast->int64_val));

            case ESHKOL_BOOL:
                // Boolean literals #t and #f - pack as ESHKOL_VALUE_BOOL
                co_return packBoolToTaggedValue(
                    ast->int64_val ? ConstantInt::getTrue(*context) : ConstantInt::getFalse(*context));

            case ESHKOL_NULL:
                co_return packNullToTaggedValue(); // null as properly tagged value

            case ESHKOL_SYMBOL:
                co_return packPtrToTaggedValue(
                    ctx_->internStringWithHeader(ast->str_val.ptr, HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

            case ESHKOL_BIGNUM_LITERAL: {
                // Integer literal too large for int64 — construct bignum at runtime
                Value* arena_ptr = getArenaPtr();
                Value* str_ptr = builder->CreateGlobalString(ast->str_val.ptr, "bignum_lit_str");
                Value* str_len = ConstantInt::get(int64_type, strlen(ast->str_val.ptr));

                // Declare eshkol_bignum_from_string if needed
                auto* fn_type = FunctionType::get(
                    PointerType::getUnqual(*context),       // returns eshkol_bignum_t*
                    {PointerType::getUnqual(*context),      // arena_t*
                     PointerType::getUnqual(*context),      // const char*
                     int64_type},                            // size_t len
                    false);
                auto* fn = module->getOrInsertFunction("eshkol_bignum_from_string", fn_type).getCallee();

                Value* bignum_ptr = builder->CreateCall(
                    fn_type, fn,
                    {arena_ptr, str_ptr, str_len},
                    "bignum_from_lit");
                co_return packPtrToTaggedValue(bignum_ptr, ESHKOL_VALUE_HEAP_PTR);
            }

            default:
                eshkol_warn("Unhandled AST node type: %d", ast->type);
                co_return nullptr;
        }
    }

Value* EshkolLLVMCodeGen::codegenString(const char* str) {
        return strio_->createString(str);
    }

Value* EshkolLLVMCodeGen::emitUseAfterMoveCheck(Value* loaded_val, const std::string& var_name) {
        (void)var_name;
        return loaded_val;
    }

Value* EshkolLLVMCodeGen::emitBorrowMutationCheck(Value* var_val, const std::string& var_name) {
        if (!var_val || var_val->getType() != tagged_value_type) return nullptr; // null = no error

        Function* func = builder->GetInsertBlock()->getParent();
        if (!func) return nullptr;

        Value* type_tag = getTaggedValueType(var_val);
        Value* base_type = getBaseType(type_tag);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        BasicBlock* check_bb = BasicBlock::Create(*context, "check_borrow", func);
        BasicBlock* continue_bb = BasicBlock::Create(*context, "set_ok", func);
        builder->CreateCondBr(has_header, check_bb, continue_bb);

        builder->SetInsertPoint(check_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(var_val);
        // Guard: if pointer is null, skip the header check
        Value* borrow_ptr_null = builder->CreateICmpEQ(ptr_int, ConstantInt::get(int64_type, 0));
        BasicBlock* borrow_nonnull_bb = BasicBlock::Create(*context, "borrow_nonnull", func);
        builder->CreateCondBr(borrow_ptr_null, continue_bb, borrow_nonnull_bb);

        builder->SetInsertPoint(borrow_nonnull_bb);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* flags = builder->CreateLoad(int8_type, flags_ptr, "borrow_flags");
        Value* borrowed = builder->CreateAnd(flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_BORROWED));
        Value* is_borrowed = builder->CreateICmpNE(borrowed, ConstantInt::get(int8_type, 0));

        BasicBlock* error_bb = BasicBlock::Create(*context, "borrow_violation", func);
        builder->CreateCondBr(is_borrowed, error_bb, continue_bb);

        builder->SetInsertPoint(error_bb);
        {
            Function* raise_func = module->getFunction("eshkol_raise");
            if (!raise_func) {
                FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
                raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
                raise_func->setDoesNotReturn();
            }
            Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
            if (!make_exc_func) {
                FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false);
                make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
            }
            std::string msg = "mutation of borrowed value: variable '" + var_name + "' is currently borrowed";
            Value* error_msg = codegenString(msg.c_str());
            Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
            Value* exception = builder->CreateCall(make_exc_func, {exc_type, error_msg});
            builder->CreateCall(raise_func, {exception});
        }
        builder->CreateUnreachable();

        builder->SetInsertPoint(continue_bb);
        return nullptr; // success
    }

Value* EshkolLLVMCodeGen::codegenVariable(const eshkol_ast_t* ast) {
        if (!ast->variable.id) return nullptr;

        std::string var_name = ast->variable.id;
        auto lookupTrackedHottType = [&](const std::string& name) -> eshkol::hott::TypeId {
            auto local_it = symbol_hott_types.find(name);
            if (local_it != symbol_hott_types.end()) {
                return local_it->second;
            }
            auto global_it = global_symbol_hott_types.find(name);
            if (global_it != global_symbol_hott_types.end()) {
                return global_it->second;
            }
            return eshkol::hott::BuiltinTypes::Value;
        };
        const eshkol::hott::TypeId tracked_hott_type = lookupTrackedHottType(var_name);

        auto loadTrackedValue = [&](Value* storage) -> Value* {
            Type* storage_type = nullptr;
            if (AllocaInst* alloca = dyn_cast<AllocaInst>(storage)) {
                storage_type = alloca->getAllocatedType();
            } else if (GlobalVariable* global = dyn_cast<GlobalVariable>(storage)) {
                storage_type = global->getValueType();
            }

            if (!storage_type) {
                return nullptr;
            }
            if (tracked_hott_type == eshkol::hott::BuiltinTypes::Pointer &&
                storage_type->isPointerTy() &&
                storage_type != tagged_value_type) {
                return builder->CreateLoad(storage_type, storage, var_name + ".ptr");
            }

            Value* loaded = builder->CreateLoad(storage_type, storage, var_name + ".load");
            if (storage_type == tagged_value_type) {
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            return loaded;
        };

        auto loadFromCurrentFunctionCapture = [&](bool capture_is_storage_ptr) -> Value* {
            Function* active_function = builder->GetInsertBlock()
                ? builder->GetInsertBlock()->getParent()
                : current_function;
            if (!active_function) {
                return nullptr;
            }

            const std::string named_let_capture_name = var_name + "_cap";
            for (auto& arg : active_function->args()) {
                if (arg.getName() == named_let_capture_name && arg.getType()->isPointerTy()) {
                    Value* loaded = builder->CreateLoad(tagged_value_type, &arg, var_name + ".named_let_cap");
                    return emitUseAfterMoveCheck(loaded, var_name);
                }
            }

            const std::string closure_capture_name = "captured_" + var_name;
            for (auto& arg : active_function->args()) {
                if (arg.getName() != closure_capture_name) {
                    continue;
                }
                if (!arg.getType()->isPointerTy()) {
                    return &arg;
                }

                Value* slot_value = builder->CreateLoad(tagged_value_type, &arg, var_name + ".captured_slot");
                if (!capture_is_storage_ptr) {
                    return emitUseAfterMoveCheck(slot_value, var_name);
                }

                Value* storage_int = unpackInt64FromTaggedValue(slot_value);
                Value* storage = builder->CreateIntToPtr(
                    storage_int, PointerType::getUnqual(*context), var_name + ".captured_storage");
                Value* loaded = builder->CreateLoad(tagged_value_type, storage, var_name + ".captured_load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }

            return nullptr;
        };

        // TCO FIX: Check symbol_table FIRST for parameters that might be overridden with allocas
        // This is essential for TCO where we need to load from allocas, not use the original arguments
        auto sym_it = symbol_table.find(var_name);
        if (sym_it != symbol_table.end() && sym_it->second) {
            Value* sym_val = sym_it->second;
            bool sym_val_is_stale_instruction = false;
            if (Instruction* inst = dyn_cast<Instruction>(sym_val)) {
                Function* owner = inst->getFunction();
                Function* active_function = builder->GetInsertBlock()
                    ? builder->GetInsertBlock()->getParent()
                    : current_function;
                if (active_function && owner && owner != active_function) {
                    sym_val_is_stale_instruction = true;
                    if (Value* captured = loadFromCurrentFunctionCapture(true)) {
                        eshkol_debug("codegenVariable: resolved stale instruction for %s through current captures",
                                     var_name.c_str());
                        return captured;
                    }
                    eshkol_debug("codegenVariable: skipping stale instruction for %s from function %s (current: %s)",
                                 var_name.c_str(),
                                 owner->getName().str().c_str(),
                                 active_function->getName().str().c_str());
                    // Fall through to current function args and global lookups.
                } else {
                    // If it's an alloca (TCO parameter), load from it
                    if (isa<AllocaInst>(sym_val)) {
                        return loadTrackedValue(sym_val);
                    }
                    // MUTABLE CAPTURE FIX: If it's any other pointer (e.g., IntToPtr
                    // result from unpacking an alloca pointer stored in closure env),
                    // load from it.
                    if (sym_val->getType()->isPointerTy()) {
                        Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                        return emitUseAfterMoveCheck(loaded, var_name);
                    }
                }
            } else {
            // If it's an alloca (TCO parameter), load from it
            if (isa<AllocaInst>(sym_val)) {
                return loadTrackedValue(sym_val);
            }
            // If it's a GlobalVariable, load from it
            if (isa<GlobalVariable>(sym_val)) {
                return loadTrackedValue(sym_val);
            }
            // MUTABLE CAPTURE FIX: If it's an Argument with pointer type (closure capture storage),
            // load the value from the pointed-to storage
            if (isa<Argument>(sym_val) && sym_val->getType()->isPointerTy()) {
                Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            // MUTABLE CAPTURE FIX: If it's any other pointer (e.g., IntToPtr result from
            // unpacking an alloca pointer stored in closure env), load from it
            if (sym_val->getType()->isPointerTy()) {
                Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            }
            // CROSS-FUNCTION ARGUMENT FIX: If sym_val is an Argument, verify it belongs to the current function
            // Stale symbol_table entries from previous function compilations could reference Arguments
            // from other functions, which causes LLVM verification errors
            if (isa<Argument>(sym_val)) {
                Argument* arg = cast<Argument>(sym_val);
                Function* arg_parent = arg->getParent();
                Function* active_function = builder->GetInsertBlock()
                    ? builder->GetInsertBlock()->getParent()
                    : current_function;
                if (active_function && arg_parent != active_function) {
                    // Stale Argument from another function - skip it and fall through to other lookups
                    eshkol_debug("codegenVariable: skipping stale Argument %s from function %s (current: %s)",
                               var_name.c_str(), arg_parent->getName().str().c_str(), active_function->getName().str().c_str());
                    // Fall through to check current_function->args() instead
                } else {
                    // Argument belongs to current function - safe to return
                    return sym_val;
                }
            } else {
                // Otherwise return the value directly
                if (!sym_val_is_stale_instruction) {
                    return sym_val;
                }
            }
        }

        Function* active_function = builder->GetInsertBlock()
            ? builder->GetInsertBlock()->getParent()
            : current_function;
        if (active_function) {
            for (auto& arg : active_function->args()) {
                if (arg.getName() == var_name) {
                    return &arg;
                }
            }
            // CLOSURE CAPTURE FIX: Check for captured arguments (prefixed with "captured_")
            // Nested lambdas receive captured variables as arguments with this naming convention
            std::string captured_name = "captured_" + var_name;
            for (auto& arg : active_function->args()) {
                if (arg.getName() == captured_name) {
                    // If it's a pointer type, load the value from the capture storage
                    if (arg.getType()->isPointerTy()) {
                        return builder->CreateLoad(tagged_value_type, &arg, var_name + ".captured");
                    }
                    return &arg;
                }
            }
        }

        // REPL HOT RELOAD: user variables live in a separate namespace from
        // functions and builtins. Check that namespace before wrapping bare
        // builtin names as first-class procedures so `(define log2 "...")`
        // shadows the host math function when read as a value.
        if (g_repl_mode_enabled) {
            bool is_repl_user_var = false;
            bool is_private = false;
            {
                std::lock_guard<std::mutex> lock(g_repl_mutex);
                is_repl_user_var =
                    g_repl_user_variable_names.count(var_name) > 0;
                is_private = g_repl_private_symbols.count(var_name) > 0;
            }
            if (is_private) {
                eshkol_error("Variable '%s' is private (not exported from its module)", var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            }
            if (is_repl_user_var) {
                std::string storage_name = replVarStorageSymbolName(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        storage_name
                    );
                }
                Value* loaded = builder->CreateLoad(global_var->getValueType(), global_var);
                return emitUseAfterMoveCheck(loaded, var_name);
            }
        }

        // SW-230: every math builtin is first-class through ONE route. The
        // names are the math dispatch's own (the Taylor recurrence table,
        // whose route guard already requires every lowered math builtin to
        // have a row), and each is materialised from its first-class table
        // row by the generic wrapper that re-enters the call-position
        // lowering -- so value and call position cannot disagree. This runs
        // before the function_table lookup below, which holds the raw libm
        // declarations: handing one of those back as a closure called it
        // through the tagged ABI (`(define f atan2) (f 1.0 2.0)` crashed).
        // Two hand-kept name sets used to stand here; `atan2` was in neither,
        // and `atan`'s value dropped a second argument. `round` and `atan`
        // accept 1 or 2 arguments, and their rows say so (VariadicRest::ByCount).
        if (isFirstClassMathBuiltin(var_name)) {
            const InlineBuiltinSpec* math_spec = lookupInlineBuiltin(var_name);
            if (Value* variadic_value = makeVariadicBuiltinClosureValue(var_name, *math_spec)) {
                return variadic_value;
            }
            if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
                return first_class;
            }
        }

        // I/O BUILTIN FIRST-CLASS (Quirk 11). `display`, `write`, `newline`
        // as bare values: `(for-each display xs)`, `(define printer display)`.
        // Each is wrapped as a closure over the runtime eshkol_display_value /
        // eshkol_write_value / eshkol_newline helper. Unary (or nullary for
        // newline) with tagged_value → tagged_value ABI.
        if (var_name == "display" || var_name == "write" || var_name == "newline") {
            // The value is the builtin as the table describes it: an
            // optional trailing port, each count lowered by codegenCall
            // (VariadicRest::ByCount). A hand-built wrapper here carried
            // arity 0 and ignored a port argument.
            if (const InlineBuiltinSpec* io_spec = lookupInlineBuiltin(var_name)) {
                if (Value* io_value = makeVariadicBuiltinClosureValue(var_name, *io_spec))
                    return io_value;
            }
        }

        // ESCAPED NAMED-LET LOOP PROCEDURE used as a VALUE.  This must precede
        // the generic function_table path below: a loop function's signature
        // carries one capture POINTER per captured free variable, so handing
        // back the bare Function* (or wrapping it in a capture-less closure)
        // leaves those parameters to be filled with whatever the closure
        // dispatcher happens to pass — dereferenced as a capture cell on the
        // first read of a captured variable, which is a wild-pointer SIGSEGV
        // rather than a wrong answer.  Build a genuine closure over the shared
        // capture cells instead, so a leaked loop procedure keeps seeing the
        // same storage the loop itself wrote through (the cells are arena-moved
        // by codegenNamedLet when the body set!s them, so they outlive the
        // enclosing frame).
        {
            auto escape_it = named_let_escapes.find(var_name);
            if (escape_it != named_let_escapes.end() && escape_it->second.loop_func) {
                // Either a real closure over the loop's capture cells, or a
                // compile error already reported: never the bare loop
                // function, whose capture parameters nothing would fill.
                Value* escaped = codegenNamedLetEscapeClosure(var_name, escape_it->second);
                return escaped ? escaped : packNullToTaggedValue();
            }
        }

        // Check function_table for function names being used as values (first-class functions)
        // NOTE: Math builtins are handled above to avoid returning raw C functions
        auto func_it = function_table.find(var_name);
        if (func_it != function_table.end() && func_it->second) {
            Function* func = func_it->second;

            // FUNCTION-AS-VALUE FIX: Wrap user-defined functions in closures when referenced as values
            // This ensures they can be stored in variables (via set!) and called later
            auto arity_it = function_arity_table.find(var_name);
            if (arity_it != function_arity_table.end()) {
                // User-defined function with known arity - wrap in closure
                // SW-27: resolve the REST-ARG shape here rather than packing a
                // plain arity. `(define (append . lists) …)` referenced as a
                // value used to be handed to the dispatcher as fixed-arity,
                // so its rest parameter received a bare argument instead of a
                // list — `(h append '(1) '(2))` answered `1`, silently.
                uint64_t num_params = arity_it->second;
                eshkol_debug("Wrapped user function '%s' (arity=%llu) in closure for first-class use",
                            var_name.c_str(), (unsigned long long)num_params);
                return emitNamedFunctionAsCallableValue(func, var_name, num_params);
            }

            // LE-01: a bare Function* is NOT an Eshkol value. Handing one back
            // makes the closure dispatcher call a foreign-ABI symbol with the
            // closure calling convention — `(h remainder 7 3)` SIGSEGV'd. If
            // the name is a builtin we
            // can wrap with the closure ABI, do that instead; the raw pointer
            // stays only as the last resort for symbols we have no spec for.
            if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
                return first_class;
            }

            // Fallback: return raw function pointer (for C functions, builtins, etc.)
            return func;
        }

        // Handle builtin operators as first-class functions
        // Comparison operators - wrap in closure for proper first-class function use
        if (var_name == "<" || var_name == ">" || var_name == "<=" ||
            var_name == ">=" || var_name == "=" ||
            var_name == "+" || var_name == "-" || var_name == "*" || var_name == "/") {
            if (Value* v = makeVariadicOperatorClosureValue(var_name)) return v;
        }

        // Faculty-level builtins (AD tape ops, hash tables, etc.) — wrap any
        // entry in the sret-builtin registry in a closure so it becomes a
        // first-class value. See createBuiltinSretWrapper + lookupSretBuiltin
        // for the registry. This unblocks (apply-op ad-mul …),
        // (map + (list …)) for faculty-level combinators, etc.
        if (const auto* sret_info = lookupSretBuiltin(var_name)) {
            Function* builtin_func = createBuiltinSretWrapper(
                sret_info->first, sret_info->second);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t arity = sret_info->second;
                uint64_t packed_info = (arity & 0xFFFF) << 32;
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, arity, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name =
                    ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(
                    getArenaAllocateClosureWithHeaderFunc(),
                    {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
                     return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Predicates as first-class functions - wrap in closure
        if (var_name == "even?" || var_name == "odd?" || var_name == "zero?" ||
            var_name == "positive?" || var_name == "negative?" || var_name == "null?" ||
            var_name == "pair?" || var_name == "nan?" || var_name == "infinite?" ||
            var_name == "finite?") {
            Function* builtin_func = createBuiltinPredicateFunction(var_name);
            if (builtin_func) {
                // Create closure for the predicate function
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                // Pack info: no captures, arity=1 (predicates are unary)
                uint64_t packed_info = 0 | (1ULL << 32);  // arity in bits 32-47
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                // Predicates return booleans
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 1, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Identity/equality predicates as first-class functions - wrap in closure.
        // eq? / eqv? / equal? are normally codegen-inline (codegenEq/Eqv/Equal),
        // so the bare symbol had no callable closure: `(car (list eq?))` and
        // `(apply eq? …)` failed. Wrap each as an arity-2 boolean-returning closure.
        if (var_name == "eq?" || var_name == "eqv?" || var_name == "equal?") {
            Function* builtin_func = createBuiltinEqualityFunction(var_name);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t packed_info = 0 | (2ULL << 32);  // no captures, arity=2
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 2, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // NOTE: abs and other unary math functions are now handled at the top of this function
        // with proper closure wrapping (before function_table check)

        // Character case-conversion builtins as first-class functions.
        // char-upcase / char-downcase / char-foldcase are normally inlined at
        // the call site (codegenAST dispatch), so the bare symbol failed to
        // resolve with "Undefined variable: char-upcase" when passed as a
        // value — e.g. (string-map char-upcase "abc") or (map char-downcase …).
        // Wrap each in a tagged_value -> tagged_value closure (arity 1).
        if (var_name == "char-upcase" || var_name == "char-downcase" ||
            var_name == "char-foldcase") {
            Function* builtin_func = createBuiltinCharFunction(var_name);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t packed_info = 0 | (1ULL << 32);  // no captures, arity=1
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 1, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // eval as a first-class function (for (map eval sexps), etc.)
        // Generates a thunk that forwards to eshkol_eval_sret and wraps it in a closure.
        if (var_name == "eval") {
            std::string thunk_name = "builtin_eval_1arg";
            Function* eval_thunk = module->getFunction(thunk_name);
            if (!eval_thunk) {
                FunctionType* thunk_ft = FunctionType::get(
                    tagged_value_type, {tagged_value_type}, false);
                eval_thunk = Function::Create(thunk_ft,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    thunk_name, module.get());

                IRBuilderBase::InsertPoint saved = builder->saveIP();
                BasicBlock* entry = BasicBlock::Create(*context, "entry", eval_thunk);
                builder->SetInsertPoint(entry);

                Function* sret_func = module->getFunction("eshkol_eval_sret");
                if (!sret_func) {
                    FunctionType* sret_ft = FunctionType::get(builder->getVoidTy(),
                        {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()},
                        false);
                    sret_func = Function::Create(sret_ft, Function::ExternalLinkage,
                        "eshkol_eval_sret", module.get());
                }

                Value* sexp_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "thunk_sexp");
                builder->CreateStore(&*eval_thunk->arg_begin(), sexp_alloca);
                Value* result_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "thunk_result");
                Value* arena_ptr = getArenaPtr();
                builder->CreateCall(sret_func, {result_alloca, sexp_alloca, arena_ptr});
                Value* result = builder->CreateLoad(tagged_value_type, result_alloca);
                builder->CreateRet(result);

                if (saved.isSet()) builder->restoreIP(saved);
            }

            Value* func_ptr_int = builder->CreatePtrToInt(eval_thunk, intptr_type);
            Value* arena_ptr = builder->CreateLoad(
                PointerType::getUnqual(*context), global_arena);
            uint64_t packed_info = 0 | (1ULL << 32); // no captures, arity=1
            Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
            Value* sexpr_ptr = intPtrConst(0);
            uint64_t return_type_info_val =
                ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, 1, 0);
            Value* return_type_info = intPtrConst(return_type_info_val);
            Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
            Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
                 return_type_info, closure_name});
            ctx_->emitConstructorAllocationCheck(closure_ptr);
            return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
        }

        // List operations as first-class functions (for fold-right, map, etc.)
        // Note: cadr is handled by stdlib (lib/core/list/compound.esk), not as a builtin
        if (var_name == "cons" || var_name == "car" || var_name == "cdr") {
            // Use resolveLambdaFunction with appropriate arity
            eshkol_ast_t var_ast;
            var_ast.type = ESHKOL_VAR;
            var_ast.variable.id = eshkol_ast_string_copy(var_name);
            size_t arity = (var_name == "cons") ? 2 : 1;
            Value* builtin_func = resolveLambdaFunction(&var_ast, arity);
            if (builtin_func && isa<Function>(builtin_func)) {
                // Wrap in closure for proper first-class function use
                Function* func = cast<Function>(builtin_func);
                Value* func_ptr_int = builder->CreatePtrToInt(func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                // Pack info: no captures, arity
                uint64_t packed_info = 0 | (arity << 32);  // arity in bits 32-47
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                // cons returns a list (pair), car/cdr return unknown
                uint64_t return_type = (var_name == "cons") ? CLOSURE_RETURN_LIST : CLOSURE_RETURN_UNKNOWN;
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(return_type, arity, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Check symbol table
        auto it = symbol_table.find(var_name);
        if (it != symbol_table.end()) {
            Value* var_ptr = it->second;

            // If it's an AllocaInst (local variable), load its value
            if (isa<AllocaInst>(var_ptr)) {
                AllocaInst* alloca = dyn_cast<AllocaInst>(var_ptr);
                return builder->CreateLoad(alloca->getAllocatedType(), var_ptr);
            }
            // If it's a GlobalVariable, load its value
            else if (isa<GlobalVariable>(var_ptr)) {
                GlobalVariable* global = dyn_cast<GlobalVariable>(var_ptr);
                return builder->CreateLoad(global->getValueType(), var_ptr);
            }
            // MUTABLE CAPTURE FIX: If it's an Argument with pointer type (closure capture storage),
            // load the value from the pointed-to storage
            else if (isa<Argument>(var_ptr) && var_ptr->getType()->isPointerTy()) {
                // CROSS-FUNCTION ARGUMENT FIX: Validate Argument belongs to current function
                Argument* arg = cast<Argument>(var_ptr);
                Function* arg_parent = arg->getParent();
                if (current_function && arg_parent != current_function) {
                    // Stale entry from another function - don't use it
                    // Fall through to error handling below
                } else {
                    // This is a closure capture pointer - load the tagged_value from it
                    return builder->CreateLoad(tagged_value_type, var_ptr);
                }
            }
            // Otherwise return as-is (for function arguments with value type, etc.)
            else if (isa<Argument>(var_ptr)) {
                // CROSS-FUNCTION ARGUMENT FIX: Validate Argument belongs to current function
                Argument* arg = cast<Argument>(var_ptr);
                Function* arg_parent = arg->getParent();
                if (current_function && arg_parent != current_function) {
                    // Stale entry from another function - don't use it
                    // Fall through to error handling below
                } else {
                    return var_ptr;
                }
            }
            // IntToPtrInst: pointer unpacked from closure capture (GlobalVariable or arena storage)
            else if (isa<IntToPtrInst>(var_ptr)) {
                return builder->CreateLoad(tagged_value_type, var_ptr);
            }
            // CallInst pointer: arena-allocated storage
            else if (isa<CallInst>(var_ptr) && var_ptr->getType()->isPointerTy()) {
                return builder->CreateLoad(tagged_value_type, var_ptr);
            }
            else {
                return var_ptr;
            }
        }

        // A module-private variable is still present in global_symbol_table so
        // its defining module can read it. Apply the visibility check before
        // consulting that table for an importing compilation unit.
        if (g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            if (g_repl_private_symbols.count(var_name) > 0) {
                eshkol_error("Variable '%s' is private (not exported from its module)",
                             var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            }
        }

        // GLOBAL SYMBOL TABLE FIX: Check global_symbol_table for top-level defines
        // Top-level defines (constants, functions) are stored in global_symbol_table
        // but may not be in local symbol_table inside nested lambdas
        auto global_it = global_symbol_table.find(var_name);
        if (global_it != global_symbol_table.end()) {
            Value* var_ptr = global_it->second;

            // If it's a GlobalVariable, load its value
            if (isa<GlobalVariable>(var_ptr)) {
                return loadTrackedValue(var_ptr);
            }
            // If it's a Function, return it directly (for first-class functions)
            else if (isa<Function>(var_ptr)) {
                return var_ptr;
            }
            // Otherwise return as-is
            else {
                return var_ptr;
            }
        }

        // REPL MODE: Check if variable exists in REPL registries
        // Variables from previous REPL evaluations are stored here
        if (g_repl_mode_enabled) {
            // REPL HOT RELOAD: if `var_name` was last bound as a user variable
            // (via (define x ...) or (define f (lambda ...))) — even if there
            // was an earlier function binding by the same name — prefer the
            // variable storage. The function namespace is mutually exclusive
            // with the variable namespace; the latest definition wins.
            bool prefer_variable;
            {
                std::lock_guard<std::mutex> lock(g_repl_mutex);
                prefer_variable = g_repl_user_variable_names.count(var_name) > 0;
            }

            // First check if it's a lambda function (stored in g_repl_function_addresses)
            // Don't hold lock while calling tryResolveReplFunction (it acquires its own lock)
            Function* repl_func = prefer_variable ? nullptr : tryResolveReplFunction(var_name);
            if (repl_func) {
                // FIRST-CLASS FUNCTION FIX: Wrap REPL functions in closures like other user functions
                // This ensures they work correctly when passed as arguments to other functions
                // Get the arity from the REPL registry
                size_t num_params = 0;
                bool is_repl_user_func;
                {
                    std::lock_guard<std::mutex> lock(g_repl_mutex);
                    auto arity_it = g_repl_function_arities.find(var_name);
                    if (arity_it != g_repl_function_arities.end()) {
                        num_params = arity_it->second;
                    } else {
                        // Try with _func suffix
                        arity_it = g_repl_function_arities.find(var_name + "_func");
                        if (arity_it != g_repl_function_arities.end()) {
                            num_params = arity_it->second;
                        }
                    }
                    is_repl_user_func = g_repl_user_function_names.count(var_name) > 0;
                }

                // REPL HOT RELOAD: For top-level user functions, load the
                // function pointer DYNAMICALLY from the __repl_fwd_<name> slot
                // every time we wrap a closure value. This is what makes
                //   (define (sq x) (* x x))
                //   (define old-map (lambda (lst) (map sq lst)))
                //   (define (sq x) (+ x 100))
                //   (old-map ...)         ; sees the new sq — R7RS-correct
                // work: every invocation of old-map allocates a fresh closure
                // whose function pointer reflects the current sq binding,
                // because the IR loads from the slot rather than baking in a
                // particular `sq__rv<N>`. For non-REPL-user functions (e.g.
                // stdlib) we keep the baked-in pointer for efficiency.
                Value* func_ptr_int;
                if (is_repl_user_func) {
                    std::string slot_name = "__repl_fwd_" + var_name;
                    GlobalVariable* slot = module->getNamedGlobal(slot_name);
                    if (!slot) {
                        slot = new GlobalVariable(
                            *module,
                            ptr_type,
                            false,                              // not constant
                            GlobalValue::ExternalLinkage,
                            nullptr,                            // external — slot owned by host
                            slot_name
                        );
                    }
                    Value* loaded_fp = builder->CreateLoad(ptr_type, slot, var_name + "_dyn_fp");
                    func_ptr_int = builder->CreatePtrToInt(loaded_fp, intptr_type);
                } else {
                    func_ptr_int = builder->CreatePtrToInt(repl_func, intptr_type);
                }
                Value* arena_ptr = getArenaPtr();

                // SW-27: the REPL/`-e` lane needs the rest-arg shape too. It
                // cannot share emitFunctionAsCallableValue because the hot-
                // reload path substitutes a dynamically LOADED function
                // pointer for the baked-in one, so the packing is repeated
                // here — but it must agree with that helper exactly, including
                // the rule that a variadic closure's arity field carries the
                // FIXED parameter count rather than the total.
                uint64_t repl_fixed_params = 0;
                bool repl_is_variadic =
                    lookupVariadicProcedure(var_name, &repl_fixed_params) ||
                    lookupVariadicProcedure(repl_func->getName().str(),
                                            &repl_fixed_params);
                uint64_t arity_field =
                    repl_is_variadic ? repl_fixed_params : (uint64_t)num_params;

                // Pack closure info: no captures, arity in bits 32-47,
                // variadic in bit 63
                uint64_t packed_info = 0;
                packed_info |= (arity_field & 0xFFFF) << 32;
                if (repl_is_variadic) packed_info |= (uint64_t)1 << 63;
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);

                // No S-expression for now
                Value* sexpr_ptr = intPtrConst(0);

                // Return type unknown
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, arity_field, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));

                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                eshkol_debug("Wrapped REPL function '%s' (arity=%zu) in closure for first-class use",
                            var_name.c_str(), num_params);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }

            // Then check if it's a regular variable (stored in g_repl_symbol_addresses)
            std::lock_guard<std::mutex> lock(g_repl_mutex);

            // MODULE VISIBILITY: Check if symbol is private (not exported from its module)
            if (g_repl_private_symbols.find(var_name) != g_repl_private_symbols.end()) {
                eshkol_error("Variable '%s' is private (not exported from its module)", var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            } else {

            auto repl_it = g_repl_symbol_addresses.find(var_name);
            if (repl_it != g_repl_symbol_addresses.end() ||
                g_repl_user_variable_names.count(var_name) > 0) {
                // Variable exists in REPL context - create external global declaration
                std::string storage_name = replGlobalStorageSymbolNameLocked(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    // Create external declaration for this global variable
                    // Use tagged_value type to preserve type information across modules
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer for external declaration
                        storage_name
                    );
                }

                // Load and return the value
                return builder->CreateLoad(global_var->getValueType(), global_var);
            }
            } // end else (not private symbol)
        }

        // NOTE: math_builtins are now handled at the top of this function
        // (before function_table check) with proper closure wrapping

        // FIRST-CLASS VARIADIC BUILTINS. `list`, `vector`, `string`,
        // `string-append`, `max`, … are lowered inline at the call site, and
        // that lowering covers the call position only. When a user writes
        // `(map list lst)`, `(call-with-values thunk list)` or
        // `(define f string-append)` the bare symbol has to resolve to an
        // honest value — without this, the call-with-values consumer codegen
        // died with "Undefined variable: list" (Noesis residual audit
        // 2026-04-18 v2 BUG 1).
        //
        // The ABI a variadic reference must satisfy is fixed: the closure
        // dispatcher conses the call's arguments into a REST LIST and passes
        // that one list, so the closure has to be a genuine variadic closure
        // whose body computes the builtin's answer from a list. Which pair of
        // names got that treatment used to be hard-coded here (`list` and
        // `values`); every other variadic builtin silently materialised at a
        // FIXED arity and dropped the surplus arguments —
        // `(apply vector (list 1 2 3))` answered `#(1)` and
        // `(define f string-append) (f "a" "b" "c")` answered `"ab"`. The
        // table now carries the rest form for each variadic row and this
        // site just asks it (SW-173).
        if (const InlineBuiltinSpec* var_spec = lookupInlineBuiltin(var_name)) {
            if (Value* variadic_value =
                    makeVariadicBuiltinClosureValue(var_name, *var_spec)) {
                return variadic_value;
            }
        }

        // LE-01: the general case. Every builtin that codegenCall lowers
        // inline reaches this point as a bare name with nothing behind it —
        // that is what produced "Undefined variable: string<?" for
        // `(sort xs string<?)`, a program with no undefined variable in it.
        // Synthesize the closure-ABI wrapper from the call-site lowering.
        // Reached only after every binding lookup above has declined, so a
        // user definition of the same name still wins.
        if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
            return first_class;
        }

        codegen_error_at(ast, "Undefined variable: %s", var_name.c_str());
        return nullptr;
    }

Function* EshkolLLVMCodeGen::getOrCreateVariadicIdentityWrapper(const std::string& wrapper_name) {
        Function* wrapper = module->getFunction(wrapper_name);
        if (wrapper) return wrapper;

        FunctionType* wrapper_type = FunctionType::get(
            tagged_value_type, {tagged_value_type}, false);
        wrapper = Function::Create(
            wrapper_type,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());

        IRBuilderBase::InsertPoint saved = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper);
        builder->SetInsertPoint(entry);
        builder->CreateRet(&*wrapper->arg_begin());
        builder->restoreIP(saved);
        return wrapper;
    }

Value* EshkolLLVMCodeGen::makeVariadicIdentityClosureValue(const std::string& wrapper_name) {
        return makeVariadicClosureValueFor(
            getOrCreateVariadicIdentityWrapper(wrapper_name));
    }

Value* EshkolLLVMCodeGen::makeVariadicClosureValueFor(Function* wrapper) {
        if (!wrapper) return nullptr;
        Value* func_ptr_int = builder->CreatePtrToInt(wrapper, intptr_type);
        Value* arena_ptr = getArenaPtr();

        // Packed info: 0 captures, 0 fixed params, variadic bit set (bit 63).
        // The allocator also reads this and writes the CLOSURE_FLAG_VARIADIC
        // byte at offset 34; both representations are consistent because the
        // closure dispatcher can choose either source. Keeping the high bit
        // set here is the belt-and-suspenders path used by existing user
        // variadics.
        uint64_t packed_info = (uint64_t)1 << 63;
        Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
        Value* sexpr_ptr = intPtrConst(0);
        // input_arity=0 (variadic accepts any), return=HEAP_PTR list.
        uint64_t return_type_info_val = CLOSURE_RETURN_UNKNOWN;
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
        Value* closure_ptr = builder->CreateCall(
            getArenaAllocateClosureWithHeaderFunc(),
            {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
             return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);
        return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

Function* EshkolLLVMCodeGen::getOrCreateBytevectorRestWrapper() {
        static const char* const name = "builtin_bytevector_rest_v1";
        FunctionType* ty = FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* fn = nullptr;
        if (llvm::NamedMDNode* ids = module->getNamedMetadata("eshkol.generated.functions")) {
            for (unsigned i = 0; i < ids->getNumOperands(); ++i) {
                llvm::MDNode* record = ids->getOperand(i);
                if (record->getNumOperands() != 2) continue;
                auto* function_id = llvm::dyn_cast<llvm::ValueAsMetadata>(record->getOperand(0));
                auto* kind_id = llvm::dyn_cast<llvm::MDString>(record->getOperand(1));
                auto* identified_fn = function_id
                    ? llvm::dyn_cast<Function>(function_id->getValue()) : nullptr;
                if (identified_fn && kind_id &&
                    kind_id->getString() == "bytevector-rest-v1") {
                    fn = identified_fn;
                    break;
                }
            }
        }
        if (fn) {
            if (fn->getFunctionType() != ty ||
                !fn->hasFnAttribute("eshkol.generated.bytevector-rest.v1")) {
                eshkol_error("bytevector generated wrapper identity collision");
                return nullptr;
            }
            return fn;
        }

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_function = current_function;
        DebugLoc old_debug_location = builder->getCurrentDebugLocation();
        fn = Function::Create(ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            name, module.get());
        fn->addFnAttr("eshkol.generated.bytevector-rest.v1");
        llvm::Metadata* id_fields[] = {llvm::ValueAsMetadata::get(fn),
            llvm::MDString::get(*context, "bytevector-rest-v1")};
        llvm::NamedMDNode* ids = module->getOrInsertNamedMetadata("eshkol.generated.functions");
        ids->addOperand(llvm::MDNode::get(*context, id_fields));

        current_function = fn;
        builder->SetCurrentDebugLocation(DebugLoc());
        BasicBlock* entry = BasicBlock::Create(*context, "entry", fn);
        BasicBlock* count_head = BasicBlock::Create(*context, "count_head", fn);
        BasicBlock* count_check = BasicBlock::Create(*context, "count_check", fn);
        BasicBlock* count_body = BasicBlock::Create(*context, "count_body", fn);
        BasicBlock* counted = BasicBlock::Create(*context, "counted", fn);
        BasicBlock* size_ok = BasicBlock::Create(*context, "size_ok", fn);
        BasicBlock* size_bad = BasicBlock::Create(*context, "size_bad", fn);
        BasicBlock* fill_head = BasicBlock::Create(*context, "fill_head", fn);
        BasicBlock* fill_body = BasicBlock::Create(*context, "fill_body", fn);
        BasicBlock* done = BasicBlock::Create(*context, "done", fn);
        Value* rest = &*fn->arg_begin();
        builder->SetInsertPoint(entry);
        builder->CreateBr(count_head);
        builder->SetInsertPoint(count_head);
        PHINode* node = builder->CreatePHI(tagged_value_type, 2, "rest_node");
        PHINode* length = builder->CreatePHI(int64_type, 2, "rest_length");
        node->addIncoming(rest, entry);
        length->addIncoming(ConstantInt::get(int64_type, 0), entry);
        Value* base = getBaseType(getTaggedValueType(node));
        Value* is_null = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
        builder->CreateCondBr(is_null, counted, count_check);
        builder->SetInsertPoint(count_check);
        Value* is_heap = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        BasicBlock* cons_check = BasicBlock::Create(*context, "cons_check", fn);
        BasicBlock* improper = BasicBlock::Create(*context, "improper", fn);
        builder->CreateCondBr(is_heap, cons_check, improper);
        builder->SetInsertPoint(improper);
        arith_->emitTypeError("bytevector: expected a proper rest list");
        builder->SetInsertPoint(cons_check);
        Value* is_cons = isHeapSubtype(node, HEAP_SUBTYPE_CONS);
        builder->CreateCondBr(is_cons, count_body, improper);
        builder->SetInsertPoint(count_body);
        Value* cons_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(node), builder->getPtrTy());
        Value* car_ptr = builder->CreatePointerCast(cons_ptr, PointerType::getUnqual(tagged_value_type));
        Value* car = builder->CreateLoad(tagged_value_type, car_ptr);
        (void)emitCheckedByte(car, "bytevector");
        Value* cdr_ptr = builder->CreateGEP(tagged_value_type, car_ptr, ConstantInt::get(int64_type, 1));
        Value* cdr = builder->CreateLoad(tagged_value_type, cdr_ptr);
        BasicBlock* count_latch = builder->GetInsertBlock();
        Value* next_len = builder->CreateAdd(length, ConstantInt::get(int64_type, 1));
        node->addIncoming(cdr, count_latch);
        length->addIncoming(next_len, count_latch);
        builder->CreateBr(count_head);

        builder->SetInsertPoint(counted);
        builder->CreateCondBr(
            builder->CreateICmpULE(length,
                ConstantInt::get(int64_type, UINT64_MAX - 8)), size_ok, size_bad);
        builder->SetInsertPoint(size_bad);
        arith_->emitTypeError("bytevector: argument list is too large");
        builder->SetInsertPoint(size_ok);
        Value* alloc_size = builder->CreateAdd(length, ConstantInt::get(int64_type, 8));
        Value* arena = getArenaPtr();
        Value* bv = builder->CreateCall(mem->getArenaAllocateWithHeader(),
            {arena, alloc_size, ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
             ConstantInt::get(int8_type, 0)});
        ctx_->emitConstructorAllocationCheck(bv);
        builder->CreateStore(length, bv);
        Value* data = builder->CreateGEP(int8_type, bv, ConstantInt::get(int64_type, 8));
        BasicBlock* fill_entry = builder->GetInsertBlock();
        builder->CreateBr(fill_head);
        builder->SetInsertPoint(fill_head);
        PHINode* fill_node = builder->CreatePHI(tagged_value_type, 2, "fill_node");
        PHINode* index = builder->CreatePHI(int64_type, 2, "fill_index");
        fill_node->addIncoming(rest, fill_entry);
        index->addIncoming(ConstantInt::get(int64_type, 0), fill_entry);
        builder->CreateCondBr(builder->CreateICmpUGE(index, length), done, fill_body);
        builder->SetInsertPoint(fill_body);
        Value* fill_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(fill_node), builder->getPtrTy());
        Value* fill_car = builder->CreateLoad(tagged_value_type,
            builder->CreatePointerCast(fill_ptr, PointerType::getUnqual(tagged_value_type)));
        Value* byte = emitCheckedByte(fill_car, "bytevector");
        Value* dest = builder->CreateGEP(int8_type, data, index);
        builder->CreateStore(byte, dest);
        Value* fill_cdr = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type,
                builder->CreatePointerCast(fill_ptr, PointerType::getUnqual(tagged_value_type)),
                ConstantInt::get(int64_type, 1)));
        BasicBlock* fill_latch = builder->GetInsertBlock();
        fill_node->addIncoming(fill_cdr, fill_latch);
        index->addIncoming(builder->CreateAdd(index, ConstantInt::get(int64_type, 1)), fill_latch);
        builder->CreateBr(fill_head);
        builder->SetInsertPoint(done);
        builder->CreateRet(packPtrToTaggedValue(bv, ESHKOL_VALUE_HEAP_PTR));
        current_function = old_function;
        builder->SetCurrentDebugLocation(old_debug_location);
        if (old_point.isSet()) builder->restoreIP(old_point);
        return fn;
    }

Value* EshkolLLVMCodeGen::makeByCountBuiltinClosureValue(const std::string& name,
                                          const InlineBuiltinSpec& spec) {
        const std::string wrapper_name =
            "builtin_" + inlineBuiltinSymbolSuffix(name) + "_bycount";
        if (Function* existing = module->getFunction(wrapper_name)) {
            return makeVariadicClosureValueFor(existing);
        }
        std::vector<Function*> by_arity(spec.max_arity + 1, nullptr);
        for (size_t k = spec.arity; k <= spec.max_arity; ++k) {
            by_arity[k] = createInlineBuiltinWrapper(name, k);
            if (!by_arity[k]) return nullptr;
        }
        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", wrap_fn));
        Value* cur = &*wrap_fn->arg_begin();
        cur->setName("rest");
        std::vector<Value*> args;
        auto is_null = [&](Value* v) {
            return builder->CreateICmpEQ(getBaseType(getTaggedValueType(v)),
                                         ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
        };
        BasicBlock* arity_error = BasicBlock::Create(*context, "bycount_arity_error", wrap_fn);
        for (size_t i = 0; i <= spec.max_arity; ++i) {
            BasicBlock* ends_here = BasicBlock::Create(*context, "bycount_ends", wrap_fn);
            BasicBlock* more = BasicBlock::Create(*context, "bycount_more", wrap_fn);
            builder->CreateCondBr(is_null(cur), ends_here, more);
            builder->SetInsertPoint(ends_here);
            if (i >= spec.arity && by_arity[i]) {
                builder->CreateRet(builder->CreateCall(by_arity[i], args));
            } else {
                builder->CreateBr(arity_error);
            }
            builder->SetInsertPoint(more);
            if (i == spec.max_arity) {
                builder->CreateBr(arity_error);
                break;
            }
            Value* cell = unpackInt64FromTaggedValue(cur);
            args.push_back(extractCarAsTaggedValue(cell));
            cur = extractCdrAsTaggedValue(cell);
        }
        builder->SetInsertPoint(arity_error);
        ctx_->emitRaise((name + ": wrong number of arguments (expected " +
                         std::to_string(spec.arity) + " to " +
                         std::to_string(spec.max_arity) + ")").c_str());
        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

Value* EshkolLLVMCodeGen::makeVariadicBuiltinClosureValue(const std::string& name,
                                           const InlineBuiltinSpec& spec) {
        // `error` is variadic in R7RS, but unlike the ordinary rest-list
        // builtins it raises rather than returning a value.  Its wrapper must
        // preserve every irritant; a fixed-arity first-class wrapper silently
        // discarded them.  Build the closure directly over the tagged rest
        // list and use the canonical exception runtime entry points.
        if (name == "error") {
            const std::string wrapper_name = "builtin_error_varargs";
            if (Function* existing = module->getFunction(wrapper_name))
                return makeVariadicClosureValueFor(existing);
            FunctionType* wrap_ty = FunctionType::get(tagged_value_type, {tagged_value_type}, false);
            Function* wrap_fn = Function::Create(wrap_ty,
#ifdef _WIN32
                                                  Function::InternalLinkage,
#else
                                                  Function::LinkOnceODRLinkage,
#endif
                                                  wrapper_name, module.get());
            IRBuilderBase::InsertPoint old_point = builder->saveIP();
            Function* old_current_function = current_function;
            current_function = wrap_fn;
            BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
            BasicBlock* first = BasicBlock::Create(*context, "error_first", wrap_fn);
            BasicBlock* empty = BasicBlock::Create(*context, "error_empty", wrap_fn);
            BasicBlock* loop = BasicBlock::Create(*context, "error_irritants", wrap_fn);
            BasicBlock* done = BasicBlock::Create(*context, "error_done", wrap_fn);
            builder->SetInsertPoint(entry);
            AllocaInst* irr_slot = builder->CreateAlloca(tagged_value_type, nullptr, "error_irritant");
            Value* rest = &*wrap_fn->arg_begin();
            Value* rest_tag = getBaseType(getTaggedValueType(rest));
            Value* has_first = builder->CreateICmpEQ(rest_tag, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            builder->CreateCondBr(has_first, first, empty);

            auto declare_make = [&]() {
                Function* f = module->getFunction("eshkol_make_exception_with_header");
                if (!f) f = Function::Create(FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false), Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
                return f;
            };
            auto declare_raise = [&]() {
                Function* f = module->getFunction("eshkol_raise");
                if (!f) f = Function::Create(FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                    Function::ExternalLinkage, "eshkol_raise", module.get());
                f->setDoesNotReturn();
                return f;
            };
            Function* make_exc = declare_make();
            Function* raise_exc = declare_raise();
            Function* add_irr = module->getFunction("eshkol_exception_add_irritant_ptr");
            if (!add_irr) add_irr = Function::Create(FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()}, false), Function::ExternalLinkage,
                "eshkol_exception_add_irritant_ptr", module.get());

            builder->SetInsertPoint(empty);
            Value* empty_exc = builder->CreateCall(make_exc, {ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR),
                codegenString("error")});
            builder->CreateCall(raise_exc, {empty_exc});
            builder->CreateUnreachable();

            builder->SetInsertPoint(first);
            Value* rest_int = unpackInt64FromTaggedValue(rest);
            Value* car = extractCarAsTaggedValue(rest_int);
            Value* car_tag = getBaseType(getTaggedValueType(car));
            Value* is_string = builder->CreateICmpEQ(car_tag, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* car_data = builder->CreateExtractValue(car, {4});
            Value* car_str = builder->CreateIntToPtr(car_data, builder->getPtrTy());
            Value* msg_default = codegenString("error");
            BasicBlock* msg_yes = BasicBlock::Create(*context, "error_message", wrap_fn);
            BasicBlock* msg_no = BasicBlock::Create(*context, "error_default", wrap_fn);
            BasicBlock* msg_merge = BasicBlock::Create(*context, "error_message_merge", wrap_fn);
            builder->CreateCondBr(is_string, msg_yes, msg_no);
            builder->SetInsertPoint(msg_yes); builder->CreateBr(msg_merge);
            builder->SetInsertPoint(msg_no); builder->CreateBr(msg_merge);
            builder->SetInsertPoint(msg_merge);
            PHINode* msg = builder->CreatePHI(builder->getPtrTy(), 2);
            msg->addIncoming(car_str, msg_yes); msg->addIncoming(msg_default, msg_no);
            Value* exc = builder->CreateCall(make_exc, {ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR), msg});
            Value* cdr = extractCdrAsTaggedValue(rest_int);
            BasicBlock* first_end = builder->GetInsertBlock();
            builder->CreateBr(loop);

            builder->SetInsertPoint(loop);
            PHINode* current = builder->CreatePHI(tagged_value_type, 2);
            current->addIncoming(cdr, first_end);
            Value* cur_base = getBaseType(getTaggedValueType(current));
            Value* cur_done = builder->CreateICmpEQ(cur_base, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
            BasicBlock* add = BasicBlock::Create(*context, "error_add_irritant", wrap_fn);
            builder->CreateCondBr(cur_done, done, add);
            builder->SetInsertPoint(add);
            Value* cur_int = unpackInt64FromTaggedValue(current);
            Value* irr = extractCarAsTaggedValue(cur_int);
            builder->CreateStore(irr, irr_slot);
            builder->CreateCall(add_irr, {exc, irr_slot});
            Value* next = extractCdrAsTaggedValue(cur_int);
            current->addIncoming(next, builder->GetInsertBlock());
            builder->CreateBr(loop);
            builder->SetInsertPoint(done);
            builder->CreateCall(raise_exc, {exc});
            builder->CreateUnreachable();
            current_function = old_current_function;
            if (old_point.isSet()) builder->restoreIP(old_point);
            return makeVariadicClosureValueFor(wrap_fn);
        }

        if (spec.variadic && spec.rest == VariadicRest::Bytevector) {
            return makeVariadicClosureValueFor(getOrCreateBytevectorRestWrapper());
        }
        if (spec.variadic && spec.rest == VariadicRest::ByCount) {
            return makeByCountBuiltinClosureValue(name, spec);
        }
        if (!spec.variadic || spec.rest == VariadicRest::None) return nullptr;

        const std::string wrapper_name =
            "builtin_" + inlineBuiltinSymbolSuffix(name) + "_varargs";
        if (spec.rest == VariadicRest::Identity) {
            return makeVariadicIdentityClosureValue(wrapper_name);
        }
        if (Function* existing = module->getFunction(wrapper_name)) {
            return makeVariadicClosureValueFor(existing);
        }

        // Build what the body delegates to BEFORE opening our own body:
        // createInlineBuiltinWrapper re-enters codegenCall, which moves the
        // insertion point and can emit whole functions of its own.
        Function* rest_fn = nullptr;
        Function* binary_fn = nullptr;
        if (spec.rest == VariadicRest::RestUnary) {
            if (!spec.rest_unary) return nullptr;
            rest_fn = createInlineBuiltinWrapper(spec.rest_unary, 1);
            if (!rest_fn) return nullptr;
        } else {
            binary_fn = createInlineBuiltinWrapper(name, 2);
            if (!binary_fn) return nullptr;
        }

        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
        builder->SetInsertPoint(entry);
        Value* rest = &*wrap_fn->arg_begin();
        rest->setName("rest");

        if (rest_fn) {
            // `(name a b …)` IS `(rest_unary (list a b …))` by definition:
            // `vector` is `list->vector`, `string` is `list->string`. One
            // call, no arity ceiling, and the callee is itself generated
            // from the call-position lowering.
            builder->CreateRet(builder->CreateCall(rest_fn, {rest}));
        } else if (spec.rest == VariadicRest::Chain) {
            // R7RS comparison chains: (string<? a b c) is (and (string<? a b) (string<? b c)).
            emitVariadicBuiltinChain(wrap_fn, name, rest, binary_fn);
        } else {
            emitVariadicBuiltinLeftFold(wrap_fn, name, rest, binary_fn);
        }

        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

void EshkolLLVMCodeGen::emitVariadicBuiltinLeftFold(Function* wrap_fn, const std::string& name,
                                     Value* rest, Function* binary_fn,
                                     const std::function<Value*(Value*)>& unary,
                                     const std::function<Value*()>& nullary) {
        BasicBlock* first_bb = BasicBlock::Create(*context, "fold_first", wrap_fn);
        BasicBlock* empty_bb = BasicBlock::Create(*context, "fold_empty", wrap_fn);
        BasicBlock* loop_bb  = BasicBlock::Create(*context, "fold_loop", wrap_fn);
        BasicBlock* body_bb  = BasicBlock::Create(*context, "fold_body", wrap_fn);
        BasicBlock* done_bb  = BasicBlock::Create(*context, "fold_done", wrap_fn);

        Value* rest_base = getBaseType(getTaggedValueType(rest));
        builder->CreateCondBr(
            builder->CreateICmpEQ(rest_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
            first_bb, empty_bb);

        builder->SetInsertPoint(first_bb);
        Value* rest_i = unpackInt64FromTaggedValue(rest);
        Value* head = extractCarAsTaggedValue(rest_i);
        Value* tail = extractCdrAsTaggedValue(rest_i);
        if (unary) {
            // One argument has its own meaning for some builtins: (- x) is
            // negation, (/ x) the reciprocal -- not the argument itself.
            BasicBlock* one_bb = BasicBlock::Create(*context, "fold_one", wrap_fn);
            BasicBlock* many_bb = BasicBlock::Create(*context, "fold_many", wrap_fn);
            builder->CreateCondBr(
                builder->CreateICmpEQ(getBaseType(getTaggedValueType(tail)),
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
                many_bb, one_bb);
            builder->SetInsertPoint(one_bb);
            builder->CreateRet(unary(head));
            builder->SetInsertPoint(many_bb);
        }
        BasicBlock* first_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);

        builder->SetInsertPoint(loop_bb);
        PHINode* acc_phi = builder->CreatePHI(tagged_value_type, 2, "fold_acc");
        PHINode* cur_phi = builder->CreatePHI(tagged_value_type, 2, "fold_cur");
        acc_phi->addIncoming(head, first_end);
        cur_phi->addIncoming(tail, first_end);
        Value* cur_base = getBaseType(getTaggedValueType(cur_phi));
        builder->CreateCondBr(
            builder->CreateICmpEQ(cur_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
            body_bb, done_bb);

        builder->SetInsertPoint(body_bb);
        Value* cur_i = unpackInt64FromTaggedValue(cur_phi);
        Value* elem = extractCarAsTaggedValue(cur_i);
        Value* next = extractCdrAsTaggedValue(cur_i);
        Value* acc_next = builder->CreateCall(binary_fn, {acc_phi, elem});
        BasicBlock* body_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);
        acc_phi->addIncoming(acc_next, body_end);
        cur_phi->addIncoming(next, body_end);

        builder->SetInsertPoint(done_bb);
        builder->CreateRet(acc_phi);

        // Zero arguments. R7RS gives some of these an identity element
        // (`(string-append)` is "", `(gcd)` is 0) and some none (`(max)` is
        // an error), and the identity is NOT derivable from the binary
        // lowering. Rather than invent one, raise: an explicit arity error,
        // never a silently wrong value.
        builder->SetInsertPoint(empty_bb);
        if (nullary) {
            builder->CreateRet(nullary());
            return;
        }
        raiseVariadicBuiltinZeroArgError(name);
        builder->CreateRet(packNullToTaggedValue());
    }

void EshkolLLVMCodeGen::emitVariadicBuiltinChain(Function* wrap_fn, const std::string& name,
                                  Value* rest, Function* binary_fn) {
        BasicBlock* first_bb = BasicBlock::Create(*context, "chain_first", wrap_fn);
        BasicBlock* empty_bb = BasicBlock::Create(*context, "chain_empty", wrap_fn);
        BasicBlock* loop_bb  = BasicBlock::Create(*context, "chain_loop", wrap_fn);
        BasicBlock* body_bb  = BasicBlock::Create(*context, "chain_body", wrap_fn);
        BasicBlock* next_bb  = BasicBlock::Create(*context, "chain_next", wrap_fn);
        BasicBlock* false_bb = BasicBlock::Create(*context, "chain_false", wrap_fn);
        BasicBlock* true_bb  = BasicBlock::Create(*context, "chain_true", wrap_fn);
        auto is_pair = [&](Value* v) {
            return builder->CreateICmpEQ(getBaseType(getTaggedValueType(v)),
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        };
        builder->CreateCondBr(is_pair(rest), first_bb, empty_bb);
        builder->SetInsertPoint(first_bb);
        Value* rest_i = unpackInt64FromTaggedValue(rest);
        Value* head = extractCarAsTaggedValue(rest_i);
        Value* tail = extractCdrAsTaggedValue(rest_i);
        // R7RS: a comparison chain takes two or more arguments.
        BasicBlock* two_bb = BasicBlock::Create(*context, "chain_two", wrap_fn);
        builder->CreateCondBr(is_pair(tail), two_bb, empty_bb);
        builder->SetInsertPoint(two_bb);
        BasicBlock* first_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);
        builder->SetInsertPoint(loop_bb);
        PHINode* prev = builder->CreatePHI(tagged_value_type, 2, "chain_prev");
        PHINode* cur = builder->CreatePHI(tagged_value_type, 2, "chain_cur");
        prev->addIncoming(head, first_end);
        cur->addIncoming(tail, first_end);
        builder->CreateCondBr(is_pair(cur), body_bb, true_bb);
        builder->SetInsertPoint(body_bb);
        Value* cur_i = unpackInt64FromTaggedValue(cur);
        Value* elem = extractCarAsTaggedValue(cur_i);
        Value* next = extractCdrAsTaggedValue(cur_i);
        Value* r = builder->CreateCall(binary_fn, {prev, elem});
        Value* r_false = builder->CreateAnd(
            builder->CreateICmpEQ(getBaseType(getTaggedValueType(r)),
                                  ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL)),
            builder->CreateICmpEQ(unpackInt64FromTaggedValue(r),
                                  ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(r_false, false_bb, next_bb);
        builder->SetInsertPoint(next_bb);
        prev->addIncoming(elem, next_bb);
        cur->addIncoming(next, next_bb);
        builder->CreateBr(loop_bb);
        builder->SetInsertPoint(false_bb);
        builder->CreateRet(packBoolToTaggedValue(ConstantInt::getFalse(*context)));
        builder->SetInsertPoint(true_bb);
        builder->CreateRet(packBoolToTaggedValue(ConstantInt::getTrue(*context)));
        builder->SetInsertPoint(empty_bb);
        raiseVariadicBuiltinZeroArgError(name);
        builder->CreateRet(packNullToTaggedValue());
    }

Value* EshkolLLVMCodeGen::makeVariadicOperatorClosureValue(const std::string& op) {
        const bool arithmetic = op == "+" || op == "-" || op == "*" || op == "/";
        const std::string wrapper_name = "builtin_op_" + inlineBuiltinSymbolSuffix(op) + "_varargs";
        if (Function* existing = module->getFunction(wrapper_name))
            return makeVariadicClosureValueFor(existing);
        Function* binary_fn = arithmetic ? createBuiltinArithmeticFunction(op, 2)
                                         : createBuiltinComparisonFunction(op);
        if (!binary_fn) return nullptr;
        Function* wrap_fn = Function::Create(
            FunctionType::get(tagged_value_type, {tagged_value_type}, false),
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", wrap_fn));
        Value* rest = &*wrap_fn->arg_begin();
        rest->setName("rest");
        if (!arithmetic) {
            emitVariadicBuiltinChain(wrap_fn, op, rest, binary_fn);
        } else {
            auto exact = [&](int64_t n) {
                return packInt64ToTaggedValue(ConstantInt::get(int64_type, n), true);
            };
            std::function<Value*(Value*)> unary;
            if (op == "-") unary = [&](Value* x) { return polymorphicUnaryNeg(x); };
            if (op == "/") unary = [&](Value* x) { return polymorphicDiv(exact(1), x); };
            std::function<Value*()> nullary;
            if (op == "+") nullary = [&]() { return exact(0); };
            if (op == "*") nullary = [&]() { return exact(1); };
            emitVariadicBuiltinLeftFold(wrap_fn, op, rest, binary_fn, unary, nullary);
        }
        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

void EshkolLLVMCodeGen::raiseVariadicBuiltinZeroArgError(const std::string& name) {
        raiseBuiltinArityError(
            name + ": variadic builtin applied to zero arguments through a "
                   "first-class reference");
    }

void EshkolLLVMCodeGen::raiseBuiltinArityError(const std::string& message) {
        Function* make_exc = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc) {
            FunctionType* mt = FunctionType::get(
                PointerType::getUnqual(*context),
                {int32_type, PointerType::getUnqual(*context)}, false);
            make_exc = Function::Create(mt, Function::ExternalLinkage,
                "eshkol_make_exception_with_header", module.get());
        }
        Function* raise_fn = module->getFunction("eshkol_raise");
        if (!raise_fn) {
            FunctionType* rt = FunctionType::get(
                Type::getVoidTy(*context),
                {PointerType::getUnqual(*context)}, false);
            raise_fn = Function::Create(rt, Function::ExternalLinkage,
                "eshkol_raise", module.get());
            raise_fn->setDoesNotReturn();
        }
        Value* msg = builder->CreateGlobalString(message);
        Value* exc = builder->CreateCall(make_exc, {
            ConstantInt::get(int32_type, ESHKOL_EXCEPTION_ARITY_ERROR), msg});
        builder->CreateCall(raise_fn, {exc});
    }

const std::unordered_map<eshkol_op_t, const char*>& EshkolLLVMCodeGen::userShadowableOps() {
        // One table, shared with the macro expander, which resolves the
        // LEXICAL shadows before codegen runs (shadowable_ops.h). What
        // reaches this redirect is a top-level or REPL-batch definition.
        return eshkol::userShadowableBuiltinOps();
    }

bool EshkolLLVMCodeGen::hasUserShadow(const std::string& name) {
        /* Top-level user (define (f ...) ...) registers via
         * function_table[f] = Function*. For the shadowable-OP names
         * this is unambiguously a user shadow (never a C stub). */
        if (function_table.find(name) != function_table.end()) return true;

        /* Inner define of a function currently being codegen'd —
         * look it up with the scoped key. */
        if (current_function) {
            std::string scoped_key = current_function->getName().str() +
                                     "." + name + "_func";
            if (symbol_table.find(scoped_key) != symbol_table.end()) return true;
        }

        /* Letrec / letrec* / let bindings register the binding under
         * its bare name in symbol_table (no _func suffix). If a
         * shadowable-OP name like `walk` is bound by an enclosing
         * letrec (Noesis Bug M), the scoped-key check above misses it
         * — we have to accept the bare symbol_table entry too. Limit
         * the check to values that are plausibly callable storage. Closure
         * capture promotion can rewrite a local letrec cell from an AllocaInst
         * to arena storage (a pointer-producing instruction), and that storage
         * must still shadow the builtin. */
        {
            auto it = symbol_table.find(name);
            if (it != symbol_table.end() && it->second) {
                llvm::Value* v = it->second;
                if (llvm::isa<llvm::Function>(v) ||
                    llvm::isa<llvm::AllocaInst>(v) ||
                    llvm::isa<llvm::Argument>(v) ||
                    llvm::isa<llvm::GlobalVariable>(v) ||
                    v->getType()->isPointerTy()) {
                    return true;
                }
            }
        }

        /* REPL cross-batch: the REPL tracks its user-defined function
         * names in a process-wide registry so previously-defined
         * functions still shadow builtins in later batches. */
        if (g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            if (g_repl_user_function_names.count(name) > 0) return true;
        }
        return false;
    }

Value* EshkolLLVMCodeGen::codegenOperation(const eshkol_operations_t* op) {
        return codegenOperationTask(op).run();
    }

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenOperationTask(const eshkol_operations_t* op) {
        /* Bug G (v2, 2026-04-20): dispatch user-shadowable builtins
         * to the user's define when one is in scope. R7RS §5.3.1
         * requires top-level bindings be overridable.
         *
         * The parser maps a fixed set of consciousness-engine /
         * workspace names (see userShadowableOps) to dedicated OP
         * tags. When the user defines a function with the same
         * name, we must route calls to the user's version instead.
         *
         * Two-path decision:
         *   1. Top-level user define → function_table[name] —
         *      we emit a direct CreateCall to that Function. Can't
         *      re-route through codegenCall because its shadow
         *      cascade deliberately skips function_table (to
         *      preserve polymorphic dispatch for math stubs like
         *      sin/cos). That skip is correct for generic calls
         *      but wrong for this shadowable-OP subset, which
         *      never collides with the math stubs.
         *   2. Inner define visible from here → route through
         *      codegenCall via a synthesised CALL_OP/VAR so its
         *      scoped-key cascade does the resolution. */
        {
            auto& shadowable = userShadowableOps();
            auto shadow_it = shadowable.find(op->op);
            if (shadow_it != shadowable.end() && hasUserShadow(shadow_it->second)) {
                const char* user_name = shadow_it->second;

                /* Bridge into codegenCall's cascade.  codegenCall's
                 * user-shadow detection deliberately skips
                 * function_table (to preserve polymorphic dispatch
                 * for sin/cos/…), so a top-level `(define (make-kb)
                 * …)` — which only populates function_table — would
                 * be missed. Temporarily publish the Function into
                 * symbol_table's _func key so the cascade finds it,
                 * then restore. For inner defines (case where
                 * hasUserShadow returns true via the scoped key),
                 * the existing cascade already works without any
                 * bridging. */
                std::string func_key = std::string(user_name) + "_func";
                bool installed_bridge = false;
                llvm::Value* prev_value = nullptr;
                bool had_prev = false;
                auto ft_it = function_table.find(user_name);
                if (ft_it != function_table.end() && ft_it->second) {
                    auto existing = symbol_table.find(func_key);
                    if (existing != symbol_table.end()) {
                        had_prev = true;
                        prev_value = existing->second;
                    }
                    symbol_table[func_key] = ft_it->second;
                    installed_bridge = true;
                }

                eshkol_ast_t func_ast{};
                func_ast.type = ESHKOL_VAR;
                func_ast.variable.id = (char*)user_name;

                eshkol_operations_t call_op;
                memset(&call_op, 0, sizeof(call_op));
                call_op.op = ESHKOL_CALL_OP;
                call_op.call_op.func = &func_ast;
                call_op.call_op.variables = op->call_op.variables;
                call_op.call_op.num_vars = op->call_op.num_vars;

                Value* result = (co_await codegenCallTask(&call_op));

                /* Restore symbol_table to avoid the bridge leaking
                 * into unrelated subsequent codegen. */
                if (installed_bridge) {
                    if (had_prev) symbol_table[func_key] = prev_value;
                    else          symbol_table.erase(func_key);
                }
                co_return result;
            }
        }

        {
            enum class AstRoute {
                Invalid, Define, Call, Sequence, Extern, ExternVar,
                Lambda, Let, LetStar, Letrec, LetrecStar, If,
                And, Or, Cond, Case, Do, When,
                Unless, Guard, Raise, CallCc, DynamicWind, CaseLambda,
                Parameterize, MakeParameter, Quote, Quasiquote, Unquote, UnquoteSplicing,
                Set, DefineType, Hott, Tensor, Diff, Derivative, Taylor,
                DerivativeN, Gradient, Jacobian, Hessian, Divergence, Curl,
                Laplacian, DirectionalDeriv, WithRegion, Owned, Move, Borrow,
                Shared, WeakRef, Import, TypeAnnotation, The, Values,
                CallWithValues, LetValues, Match, LogicVar, Unify, MakeSubst,
                Walk, MakeFact, MakeKb, KbAssert, KbQuery, KbQueryPrefix,
                LogicVarPred, SubstitutionPred, KbPred, MakeFactorGraph, FgAddFactor, FgInfer,
                FreeEnergy, ExpectedFreeEnergy, FgUpdateCpt, FgObserve, MakeWorkspace, WsRegister,
                WsStep, DncMake, DncContentAddr, DncLocAddr, DncRead, DncWrite,
                DncAllocWeights, DncReadGrad, DncPred, SdncProgram, SdncRun, SdncWeightGrad,
                SdncParams, SdncSetParams, SdncImprove, SdncPred, FactPred, FactorGraphPred,
                WorkspacePred, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Invalid, ESHKOL_INVALID_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Extern, ESHKOL_EXTERN_OP>{},
                eshkol::AstRouteGroup<AstRoute::ExternVar, ESHKOL_EXTERN_VAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let, ESHKOL_LET_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetStar, ESHKOL_LET_STAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Letrec, ESHKOL_LETREC_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetrecStar, ESHKOL_LETREC_STAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::And, ESHKOL_AND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Or, ESHKOL_OR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
                eshkol::AstRouteGroup<AstRoute::When, ESHKOL_WHEN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unless, ESHKOL_UNLESS_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeParameter, ESHKOL_MAKE_PARAMETER_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quote, ESHKOL_QUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quasiquote, ESHKOL_QUASIQUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unquote, ESHKOL_UNQUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::UnquoteSplicing, ESHKOL_UNQUOTE_SPLICING_OP>{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::DefineType, ESHKOL_DEFINE_TYPE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hott, ESHKOL_HOTT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Taylor, ESHKOL_TAYLOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DerivativeN, ESHKOL_DERIVATIVE_N_OP>{},
                eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Curl, ESHKOL_CURL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Import,
                    ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::TypeAnnotation,
                    ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::LogicVar, ESHKOL_LOGIC_VAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unify, ESHKOL_UNIFY_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeSubst, ESHKOL_MAKE_SUBST_OP>{},
                eshkol::AstRouteGroup<AstRoute::Walk, ESHKOL_WALK_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeFact, ESHKOL_MAKE_FACT_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeKb, ESHKOL_MAKE_KB_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbAssert, ESHKOL_KB_ASSERT_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbQuery, ESHKOL_KB_QUERY_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbQueryPrefix, ESHKOL_KB_QUERY_PREFIX_OP>{},
                eshkol::AstRouteGroup<AstRoute::LogicVarPred, ESHKOL_LOGIC_VAR_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::SubstitutionPred, ESHKOL_SUBSTITUTION_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbPred, ESHKOL_KB_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeFactorGraph, ESHKOL_MAKE_FACTOR_GRAPH_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgAddFactor, ESHKOL_FG_ADD_FACTOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgInfer, ESHKOL_FG_INFER_OP>{},
                eshkol::AstRouteGroup<AstRoute::FreeEnergy, ESHKOL_FREE_ENERGY_OP>{},
                eshkol::AstRouteGroup<AstRoute::ExpectedFreeEnergy, ESHKOL_EXPECTED_FREE_ENERGY_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgUpdateCpt, ESHKOL_FG_UPDATE_CPT_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgObserve, ESHKOL_FG_OBSERVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeWorkspace, ESHKOL_MAKE_WORKSPACE_OP>{},
                eshkol::AstRouteGroup<AstRoute::WsRegister, ESHKOL_WS_REGISTER_OP>{},
                eshkol::AstRouteGroup<AstRoute::WsStep, ESHKOL_WS_STEP_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncMake, ESHKOL_DNC_MAKE_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncContentAddr, ESHKOL_DNC_CONTENT_ADDR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncLocAddr, ESHKOL_DNC_LOC_ADDR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncRead, ESHKOL_DNC_READ_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncWrite, ESHKOL_DNC_WRITE_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncAllocWeights, ESHKOL_DNC_ALLOC_WEIGHTS_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncReadGrad, ESHKOL_DNC_READ_GRAD_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncPred, ESHKOL_DNC_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncProgram, ESHKOL_SDNC_PROGRAM_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncRun, ESHKOL_SDNC_RUN_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncWeightGrad, ESHKOL_SDNC_WEIGHT_GRAD_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncParams, ESHKOL_SDNC_PARAMS_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncSetParams, ESHKOL_SDNC_SET_PARAMS_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncImprove, ESHKOL_SDNC_IMPROVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncPred, ESHKOL_SDNC_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::FactPred, ESHKOL_FACT_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::FactorGraphPred, ESHKOL_FACTOR_GRAPH_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WorkspacePred, ESHKOL_WORKSPACE_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP,
                    ESHKOL_DIV_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                    ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP
                >{}
            )) {
            case AstRoute::Invalid:
                // Invalid/empty operation - return null
                co_return packNullToTaggedValue();

            case AstRoute::Define:
                co_return codegenDefine(op);
                
            case AstRoute::Call:
                co_return (co_await codegenCallTask(op));
                
            case AstRoute::Sequence:
                co_return codegenSequence(op);
                
            case AstRoute::Extern:
                co_return codegenExtern(op);

            case AstRoute::ExternVar:
                co_return codegenExternVar(op);

            case AstRoute::Lambda:
                co_return codegenLambda(op);
                
            case AstRoute::Let:
                // Handle named let: (let loop ((var init) ...) body)
                // Named let needs special handling that codegenNamedLet provides
                if (op->let_op.name != nullptr) {
                    co_return codegenNamedLet(op);
                }
                // REFACTOR: Delegate regular let to BindingCodegen
                co_return binding_->let(op);

            case AstRoute::LetStar:
                // REFACTOR: Delegate to BindingCodegen (let* has sequential semantics)
                co_return binding_->letStar(op);

            case AstRoute::Letrec:
                // REFACTOR: Delegate to BindingCodegen (letrec has recursive semantics)
                co_return binding_->letrec(op);

            case AstRoute::LetrecStar:
                // REFACTOR: Delegate to BindingCodegen (letrec* has sequential recursive semantics)
                co_return binding_->letrecStar(op);

            case AstRoute::If:
                co_return flow_->codegenIf(op);

            case AstRoute::And:
                co_return codegenAnd(op);

            case AstRoute::Or:
                co_return codegenOr(op);

            case AstRoute::Cond:
                co_return codegenCond(op);

            case AstRoute::Case:
                co_return codegenCase(op);

            case AstRoute::Do:
                co_return codegenDo(op);

            case AstRoute::When:
                co_return codegenWhen(op);

            case AstRoute::Unless:
                co_return codegenUnless(op);

            case AstRoute::Guard:
                co_return codegenGuard(op);

            case AstRoute::Raise:
                co_return codegenRaise(op);

            case AstRoute::CallCc:
                co_return codegenCallCC(op);

            case AstRoute::DynamicWind:
                co_return codegenDynamicWind(op);

            case AstRoute::CaseLambda:
                // Transformed at parse time into variadic lambda — should never reach codegen
                eshkol_error("case-lambda should have been transformed at parse time");
                co_return nullptr;

            case AstRoute::Parameterize:
                // Transformed at parse time into let/call — should never reach codegen
                eshkol_error("parameterize should have been transformed at parse time");
                co_return nullptr;

            case AstRoute::MakeParameter:
                co_return codegenMakeParameter(op);

            case AstRoute::Quote:
                // Quote returns the AST as literal data
                if (op->call_op.num_vars > 0) {
                    co_return codegenQuotedAST(&op->call_op.variables[0]);
                }
                co_return packNullToTaggedValue();

            case AstRoute::Quasiquote:
                // Quasiquote is like quote but processes unquotes inside
                // For now, delegate to a helper that handles unquote processing
                if (op->call_op.num_vars > 0) {
                    co_return codegenQuasiquote(&op->call_op.variables[0]);
                }
                co_return packNullToTaggedValue();

            case AstRoute::Unquote:
                // Unquote at top level is an error - should only appear inside quasiquote
                // But if we encounter it during quasiquote processing, evaluate it
                if (op->call_op.num_vars > 0) {
                    co_return (co_await codegenASTTask(&op->call_op.variables[0]));
                }
                co_return packNullToTaggedValue();

            case AstRoute::UnquoteSplicing:
                // Unquote-splicing at top level is an error
                // For now, treat like unquote - proper splicing needs list context
                if (op->call_op.num_vars > 0) {
                    co_return (co_await codegenASTTask(&op->call_op.variables[0]));
                }
                co_return packNullToTaggedValue();

            case AstRoute::Set:
                co_return codegenSet(op);

            case AstRoute::DefineType:
                // Type alias definition - compile-time only, no runtime code
                // The type alias is stored in the AST for use by the type checker
                co_return packNullToTaggedValue();

            case AstRoute::Hott:
                // (hott decl...) is compile-time only. (hott-eval term) was
                // replaced by its normal form when the type checker ran; one
                // still here means it was never elaborated.
                if (op->hott_op.is_eval) {
                    eshkol_error("a hott-eval form was not elaborated by the HoTT kernel");
                    fatal_codegen_error_ = true;
                }
                co_return packNullToTaggedValue();

            case AstRoute::Tensor:
                co_return tensor_->tensorOperation(op);
                
            case AstRoute::Diff:
                co_return codegenDiff(op);
                
            case AstRoute::Derivative:
                co_return autodiff_->derivative(op);
            case AstRoute::Taylor:
                co_return autodiff_->taylorSeries(op);
            case AstRoute::DerivativeN:
                co_return autodiff_->derivativeN(op);
            case AstRoute::Gradient:
                co_return autodiff_->gradient(op);
            case AstRoute::Jacobian:
                co_return autodiff_->jacobian(op);
            case AstRoute::Hessian:
                co_return autodiff_->hessian(op);
            case AstRoute::Divergence:
                co_return autodiff_->divergence(op);
            case AstRoute::Curl:
                co_return autodiff_->curl(op);
            case AstRoute::Laplacian:
                co_return autodiff_->laplacian(op);
            case AstRoute::DirectionalDeriv:
                co_return autodiff_->directionalDerivative(op);

            // Memory management operations (OALR)
            case AstRoute::WithRegion:
                co_return codegenWithRegion(op);

            case AstRoute::Owned:
                co_return codegenOwned(op);

            case AstRoute::Move:
                co_return codegenMove(op);

            case AstRoute::Borrow:
                co_return codegenBorrow(op);

            case AstRoute::Shared:
                co_return codegenShared(op);

            case AstRoute::WeakRef:
                co_return codegenWeakRef(op);

            // Module system operations (compile-time only, no runtime code)
            case AstRoute::Import:
                // These are handled at parse/load time, return nil at runtime
                co_return packNullToTaggedValue();

            // HoTT Type System operations (compile-time only, no runtime code)
            case AstRoute::TypeAnnotation:
                // Type annotations are compile-time only - they affect type checking
                // but generate no runtime code (proof erasure)
                co_return packNullToTaggedValue();

            case AstRoute::The: {
                auto inner = co_await codegenTypedASTTask(op->the_op.expr);
                if (!inner.llvm_value) co_return nullptr;
                Value* value = typedValueToTaggedValue(inner);
                auto check = module->getOrInsertFunction("eshkol_value_has_type_tag",
                    FunctionType::get(int32_type, {builder->getPtrTy(), int64_type}, false));
                Function* current = builder->GetInsertBlock()->getParent();
                IRBuilder<> entry(&current->getEntryBlock(), current->getEntryBlock().begin());
                auto* slot = entry.CreateAlloca(tagged_value_type, nullptr, "ascription");
                builder->CreateStore(value, slot);
                auto* matches = builder->CreateCall(check, {slot,
                    ConstantInt::get(int64_type, ascriptionTags(op->the_op.type_expr))});
                BasicBlock* pass = BasicBlock::Create(*context, "ascription.pass", current);
                BasicBlock* fail = BasicBlock::Create(*context, "ascription.raise", current);
                builder->CreateCondBr(builder->CreateIsNotNull(matches), pass, fail);
                builder->SetInsertPoint(fail);
                arith_->emitTypeError("the: value does not satisfy the ascribed type");
                builder->SetInsertPoint(pass);
                co_return value;
            }

            // Multiple Return Values operations
            case AstRoute::Values:
                co_return codegenValues(op);

            case AstRoute::CallWithValues:
                co_return codegenCallWithValues(op);

            case AstRoute::LetValues:
                co_return codegenLetValues(op);

            // Pattern matching operation
            case AstRoute::Match:
                co_return codegenMatch(op);

            // ===== NEURO-SYMBOLIC CONSCIOUSNESS ENGINE =====
            // Type predicates (codegenLogicVarPred / codegenSubstPred / codegenKBPred /
            // codegenFactPred / codegenFactorGraphPred / codegenWorkspacePred) stay in
            // this file — they belong to the predicate cluster (cluster #6 in the v1.2
            // audit). All other consciousness-engine handlers extracted into
            // LogicWorkspaceCodegen.
            case AstRoute::LogicVar:
                co_return logic_workspace_->codegenLogicVar(op);
            case AstRoute::Unify:
                co_return logic_workspace_->codegenUnify(op);
            case AstRoute::MakeSubst:
                co_return logic_workspace_->codegenMakeSubst(op);
            case AstRoute::Walk:
                co_return logic_workspace_->codegenWalk(op);
            case AstRoute::MakeFact:
                co_return logic_workspace_->codegenMakeFact(op);
            case AstRoute::MakeKb:
                co_return logic_workspace_->codegenMakeKB(op);
            case AstRoute::KbAssert:
                co_return logic_workspace_->codegenKBAssert(op);
            case AstRoute::KbQuery:
                co_return logic_workspace_->codegenKBQuery(op);
            case AstRoute::KbQueryPrefix:
                co_return logic_workspace_->codegenKBQueryPrefix(op);
            case AstRoute::LogicVarPred:
                co_return codegenLogicVarPred(op);
            case AstRoute::SubstitutionPred:
                co_return codegenSubstPred(op);
            case AstRoute::KbPred:
                co_return codegenKBPred(op);
            case AstRoute::MakeFactorGraph:
                co_return logic_workspace_->codegenMakeFactorGraph(op);
            case AstRoute::FgAddFactor:
                co_return logic_workspace_->codegenFGAddFactor(op);
            case AstRoute::FgInfer:
                co_return logic_workspace_->codegenFGInfer(op);
            case AstRoute::FreeEnergy:
                co_return logic_workspace_->codegenFreeEnergy(op);
            case AstRoute::ExpectedFreeEnergy:
                co_return logic_workspace_->codegenEFE(op);
            case AstRoute::FgUpdateCpt:
                co_return logic_workspace_->codegenFGUpdateCPT(op);
            case AstRoute::FgObserve:
                co_return logic_workspace_->codegenFGObserve(op);
            case AstRoute::MakeWorkspace:
                co_return logic_workspace_->codegenMakeWorkspace(op);
            case AstRoute::WsRegister:
                co_return logic_workspace_->codegenWSRegister(op);
            case AstRoute::WsStep:
                co_return logic_workspace_->codegenWSStep(op);
            case AstRoute::DncMake:
                co_return system_->dncMakeBuiltin(op);
            case AstRoute::DncContentAddr:
                co_return system_->dncContentAddressBuiltin(op);
            case AstRoute::DncLocAddr:
                co_return system_->dncLocAddressBuiltin(op);
            case AstRoute::DncRead:
                co_return system_->dncReadBuiltin(op);
            case AstRoute::DncWrite:
                co_return system_->dncWriteBuiltin(op);
            case AstRoute::DncAllocWeights:
                co_return system_->dncAllocWeightsBuiltin(op);
            case AstRoute::DncReadGrad:
                co_return system_->dncReadGradBuiltin(op);
            case AstRoute::DncPred:
                co_return system_->dncPredBuiltin(op);
            case AstRoute::SdncProgram:
                co_return system_->sdncProgramBuiltin(op);
            case AstRoute::SdncRun:
                co_return system_->sdncRunBuiltin(op);
            case AstRoute::SdncWeightGrad:
                co_return system_->sdncWeightGradBuiltin(op);
            case AstRoute::SdncParams:
                co_return system_->sdncParamsBuiltin(op);
            case AstRoute::SdncSetParams:
                co_return system_->sdncSetParamsBuiltin(op);
            case AstRoute::SdncImprove:
                co_return system_->sdncImproveBuiltin(op);
            case AstRoute::SdncPred:
                co_return system_->sdncPredBuiltin(op);
            case AstRoute::FactPred:
                co_return codegenFactPred(op);
            case AstRoute::FactorGraphPred:
                co_return codegenFactorGraphPred(op);
            case AstRoute::WorkspacePred:
                co_return codegenWorkspacePred(op);

            case AstRoute::OtherOperations:
                eshkol_warn("Unhandled operation type: %d", op->op);
                co_return nullptr;
        }
        }
    }

Value* EshkolLLVMCodeGen::codegenDefine(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP) {
            return nullptr;
        }

        const eshkol_operations_t* op = &ast->operation;
        const char* name = op->define_op.name;
        if (!name) return nullptr;

        if (op->define_op.is_function) {
            return codegenFunctionDefinition(ast);
        } else {
            // EXTERNAL VARIABLE FIX: For external variables from pre-compiled modules,
            // just create an external GlobalVariable declaration - don't evaluate/store
            if (op->define_op.is_external) {
                // Create external GlobalVariable declaration if it doesn't exist
                GlobalVariable* gv = module->getNamedGlobal(name);
                if (!gv) {
                    gv = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        name
                    );
                    gv->setAlignment(Align(16));
                    eshkol_debug("External variable declaration: %s", name);
                }
                // Register in symbol tables so lookups find it
                symbol_table[name] = gv;
                global_symbol_table[name] = gv;
                applyDefineObjectAttributes(op->define_op, gv);
                return packNullToTaggedValue();
            }
            // REFACTOR: Use new BindingCodegen for variable definitions
            // This fixes the issue with ports and other tagged values
            Value* result = binding_->define(op);
            applyDefineVariableAttributes(op->define_op);
            return result;
        }
    }

Value* EshkolLLVMCodeGen::codegenDefine(const eshkol_operations_t* op) {
        if (!op) {
            return nullptr;
        }

        const char* name = op->define_op.name;
        if (!name) return nullptr;

        if (op->define_op.is_function) {
            eshkol_error("Function definition '%s' requires AST-context codegen", name);
            return nullptr;
        }

        if (op->define_op.is_external) {
            GlobalVariable* gv = module->getNamedGlobal(name);
            if (!gv) {
                gv = new GlobalVariable(
                    *module,
                    tagged_value_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    name
                );
                gv->setAlignment(Align(16));
                eshkol_debug("External variable declaration: %s", name);
            }
            symbol_table[name] = gv;
            global_symbol_table[name] = gv;
            applyDefineObjectAttributes(op->define_op, gv);
            return packNullToTaggedValue();
        }

        Value* result = binding_->define(op);
        applyDefineVariableAttributes(op->define_op);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenFunctionDefinition(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP) {
            return nullptr;
        }

        const eshkol_operations_t* op = &ast->operation;
        const char* func_name = op->define_op.name;
        // The same ceiling a lambda expression gets, by the same check.
        if (!checkProcedureParameterCount(op->define_op.num_params, func_name)) {
            return nullptr;
        }
        Function* function = nullptr;
        auto declared_it = declared_functions_by_ast.find(ast);
        if (declared_it != declared_functions_by_ast.end()) {
            function = declared_it->second;
        } else {
            function = function_table[func_name];
        }

        if (!function) {
            // This is a nested function definition - generate it like a lambda with closure support
            eshkol_debug("Generating nested function %s as closure", func_name);
            return codegenNestedFunctionDefinition(op);
        }

        // Check if this is an external function (body comes from linked .o file)
        if (op->define_op.is_external) {
            eshkol_debug("External function %s - body from linked library, skipping codegen", func_name);
            // The function declaration already exists from createFunctionDeclaration
            // The actual code will be provided by the linked .o file
            return nullptr;
        }

        // Create basic block for function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", function);
        builder->SetInsertPoint(entry);

        // ESH-0101: a top-level `(define (f ...) ...)` is the ordinary shape of
        // user recursion and was the one function shape with no stack guard at
        // all. This is the entry the ESH-0101 repro recurses through.
        emitStackGuardCheck();

        // DWARF DEBUG INFO: this function is now a definition, so upgrade the
        // declaration subprogram createFunctionDeclaration attached into a real
        // definition subprogram. Must happen before any body instruction is
        // emitted, because codegenAST reads current_function->getSubprogram() to
        // build each instruction's DILocation scope, and a DILocation scope has
        // to be the definition node.
        if (emit_debug_info_ && di_builder_ && di_file_) {
            DISubprogram* existing = function->getSubprogram();
            if (!existing || !existing->isDefinition()) {
                bool is_variadic = op->define_op.is_variadic && op->define_op.rest_param;
                unsigned line_no = ast->line > 0 ? ast->line
                                                 : (existing ? existing->getLine() : 1);
                DISubprogram* def_sp = createDefineSubprogram(
                    function, func_name, line_no,
                    op->define_op.num_params, is_variadic,
                    /*is_definition=*/true);
                if (def_sp) {
                    function->setSubprogram(def_sp);
                    eshkol_debug("Upgraded %s to definition DISubprogram at line %u",
                                 func_name, line_no);
                }
            }
            // The entry scaffolding below (recursion-depth check, parameter
            // allocas, TCO setup) is emitted before the first codegenAST call,
            // so it needs a location of its own rather than whichever function
            // was emitted previously.
            anchorDebugLocationToCurrentFunction();
        }

        // Set current function
        Function* prev_function = current_function;
        bool prev_arch_hal = current_function_is_arch_hal_;
        bool prev_naked = current_function_is_naked_;
        current_function = function;
        current_function_is_arch_hal_ = (op->define_op.is_arch_hal != 0);
        current_function_is_naked_ = (op->define_op.is_naked != 0);
        
        // GLOBAL ARENA FIX: No per-function arena initialization needed
        // All functions share the global arena initialized in main
        
        // Add parameters to symbol table
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;
        auto arg_it = function->arg_begin();
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    symbol_table[op->define_op.parameters[i].variable.id] = &(*arg_it);
                }
            }
        }

        // VARIADIC FIX: Add rest parameter to symbol table
        bool is_variadic = op->define_op.is_variadic && op->define_op.rest_param;
        if (is_variadic && arg_it != function->arg_end()) {
            symbol_table[op->define_op.rest_param] = &(*arg_it);
            eshkol_debug("Function %s uses rest parameter: %s", func_name, op->define_op.rest_param);
        }

        // FREESTANDING MACHINE SCALARS: a parameter annotated with a machine
        // integer or pointer type is read as that type inside the body, so
        // the machine-integer operators see its declared width/signedness
        // (see emitMachineIntegerOp).  Hosted code keeps gradual typing.
        std::unordered_map<std::string, eshkol::hott::TypeId> prev_symbol_hott_types =
            symbol_hott_types;
        if (freestanding_codegen_ && op->define_op.parameters && op->define_op.param_types) {
            for (uint64_t i = 0; i < op->define_op.num_params; ++i) {
                const eshkol_ast_t& param = op->define_op.parameters[i];
                if (param.type != ESHKOL_VAR || !param.variable.id ||
                    !op->define_op.param_types[i]) {
                    continue;
                }
                eshkol::hott::TypeId declared =
                    resolveDeclaredHottTypeId(op->define_op.param_types[i]);
                if (machineIntegerShape(declared) ||
                    declared == eshkol::hott::BuiltinTypes::Pointer) {
                    symbol_hott_types[param.variable.id] = declared;
                }
            }
        }

        // TCO SETUP: Check if this function is self-tail-recursive
        bool use_tco = false;
        BasicBlock* tco_loop_bb = nullptr;

        bool is_tail_rec = op->define_op.value && isSelfTailRecursive(op, func_name);
        // ESH-0214b (Bug 1): enable automatic per-iteration arena reclamation
        // for a self-tail-recursive define exactly as codegenNamedLet does for
        // named lets. Requires the branch-based TCO transform (is_tail_rec ==
        // all recursive calls in tail position) AND that the escape analysis
        // proves the body cannot leak an iteration-allocated value except
        // through the loop-carried args / return value. The define's own name
        // is the loop name, so its self-tail-calls are recognized as back
        // edges by the analysis (local_fns) and by codegenTailCallFromContext.
        bool define_iter_needs_nursery = false;  // ESH-0214e
        bool define_param_shadows_exit =
            op->define_op.is_variadic && op->define_op.rest_param &&
            std::strcmp(op->define_op.rest_param, "exit") == 0;
        bool define_param_shadows_tensor_dot =
            op->define_op.is_variadic && op->define_op.rest_param &&
            std::strcmp(op->define_op.rest_param, "tensor-dot") == 0;
        for (uint64_t i = 0; i < op->define_op.num_params && op->define_op.parameters; i++) {
            const eshkol_ast_t* param = &op->define_op.parameters[i];
            if (param->type == ESHKOL_VAR && param->variable.id &&
                std::strcmp(param->variable.id, "exit") == 0) {
                define_param_shadows_exit = true;
            }
            if (param->type == ESHKOL_VAR && param->variable.id &&
                std::strcmp(param->variable.id, "tensor-dot") == 0) {
                define_param_shadows_tensor_dot = true;
            }
        }
        bool define_iter_scope_safe = is_tail_rec &&
            loopBodyIterScopeSafe(op->define_op.value, func_name,
                                  &define_iter_needs_nursery, define_param_shadows_exit,
                                  define_param_shadows_tensor_dot);
        // ESH-0214e: mutating-but-safe define loops use the nursery-region path;
        // non-mutating ones keep the arena-scope path. Mutually exclusive.
        bool define_iter_nursery = define_iter_scope_safe && define_iter_needs_nursery;
        bool define_iter_arena_scope = define_iter_scope_safe && !define_iter_needs_nursery;
        // Held in locals (not just tco_ctx) because the base-case return paths
        // below run AFTER the "Clear TCO context" block zeroes the nursery fields.
        Value* define_nursery_region = nullptr;       // ESH-0214e
        Value* define_nursery_saved_arena = nullptr;  // ESH-0214e
        Value* define_guard_replay_mark = nullptr;    // SW-58 (same reason)
        if (is_tail_rec) {
            use_tco = true;
            eshkol_debug("TCO: Enabling tail call optimization for define %s", func_name);

            // Set up TCO context in binding module
            auto& tco_ctx = binding_->getTCOContext();
            tco_ctx.func_name = func_name;
            tco_ctx.enabled = true;
            // LE-23: a top-level/self-tail-recursive define knows its own LLVM
            // function up front, so claim ownership directly. Any nested lambda
            // created inside this body will see owner_function != itself and
            // resolve `func_name` through the normal call path instead of
            // calling itself.
            tco_ctx.owner_function = function;
            // ESH-0214b (Bug 1): per-iteration arena scoping now applies to the
            // define TCO path too, gated on the escape analysis above. When
            // unsafe this is false, so a define's back edges never inherit a
            // stale iter_scope from an enclosing context.
            tco_ctx.iter_scope = define_iter_arena_scope;
            tco_ctx.iter_nursery = define_iter_nursery;     // ESH-0214e
            tco_ctx.nursery_region = nullptr;               // ESH-0214e (set at open)
            tco_ctx.nursery_saved_arena = nullptr;          // ESH-0214e
            tco_ctx.param_allocas.clear();
            tco_ctx.param_names.clear();

            // Convert parameters to mutable cells. A cell is arena-backed when
            // an escaping continuation can re-enter this function after the
            // native frame has changed; otherwise the entry alloca is reused
            // by every TCO iteration (no per-iteration allocation).
            const bool params_need_durable_cells = astHasEscapingCallCC(op->define_op.value);
            arg_it = function->arg_begin();
            if (op->define_op.parameters) {
                for (uint64_t i = 0; i < op->define_op.num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                    if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                        op->define_op.parameters[i].variable.id) {
                        std::string param_name = op->define_op.parameters[i].variable.id;

                        Value* param_alloca = nullptr;
                        if (params_need_durable_cells) {
                            param_alloca = builder->CreateCall(
                                getArenaAllocateFunc(), {getArenaPtr(), sizeConst(16)},
                                param_name + "_tco_cell");
                        } else {
                            param_alloca = builder->CreateAlloca(
                                tagged_value_type, nullptr, param_name + "_tco");
                        }

                        // Store initial argument value
                        builder->CreateStore(&(*arg_it), param_alloca);

                        tco_ctx.param_allocas.push_back(param_alloca);
                        tco_ctx.param_names.push_back(param_name);
                        symbol_table[param_name] = param_alloca;  // Override with alloca
                    }
                }
            }

            // ESH-0214e: open the loop's nursery region ONCE in the setup block
            // (before branching into the header) for a mutating-but-safe define
            // loop — same as codegenNamedLet. Records region + saved-arena into
            // tco_ctx (SSA values dominating the loop).
            if (define_iter_nursery) {
                emitIterNurseryOpen(tco_ctx);
                define_nursery_region = tco_ctx.nursery_region;
                define_nursery_saved_arena = tco_ctx.nursery_saved_arena;
            }

            // SW-58: decide the guard lowering for this loop and, when it is
            // the replay lowering, take the handler-chain mark ONCE here in the
            // setup block — before the header, so it records the depth the loop
            // started at rather than the depth some iteration reached.
            setupGuardReplayForLoop(tco_ctx, op->define_op.value, func_name);
            define_guard_replay_mark = tco_ctx.guard_replay_mark;
            // SW-164: open the LOOP scope for an arena-scope loop, in the same
            // setup block and for the same reason — once per loop activation,
            // dominating the header and every exit.
            if (define_iter_arena_scope) {
                emitLoopScopeBegin();
            }

            // Create loop header block
            tco_loop_bb = BasicBlock::Create(*context, "tco_loop", function);
            tco_ctx.loop_header = tco_loop_bb;

            // Branch to loop header
            builder->CreateBr(tco_loop_bb);
            builder->SetInsertPoint(tco_loop_bb);

            // ESH-0214b (Bug 1): open the per-iteration arena scope at the top
            // of the loop header, exactly like codegenNamedLet. Every path out
            // of the iteration -- each TCO back edge (codegenTailCallFromContext,
            // which ends the scope when tco_ctx.iter_scope is set) and the
            // define's base-case return below -- ends it with
            // eshkol_arena_iter_scope_end, so pushes and releases stay strictly
            // balanced (LIFO). (Nursery loops use the region path opened above.)
            if (define_iter_arena_scope) {
                Value* iter_arena_ptr = getArenaPtr();
                if (iter_arena_ptr) {
                    builder->CreateCall(getArenaPushScopeFunc(), {iter_arena_ptr});
                }
            }

            // ESH-0222: see TailCallContext::loop_stack_save /
            // open_guard_handlers (binding_codegen.h) for the full
            // rationale — this reclaims per-iteration dynamic stack
            // allocations (e.g. guard's jmp_buf) and resets the
            // per-iteration handler-push counter for this fresh loop.
            {
                Function* stacksave_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::stacksave, {builder->getPtrTy()});
                tco_ctx.loop_stack_save = builder->CreateCall(stacksave_fn, {}, "tco_loop_sp");
            }
            tco_ctx.open_guard_handlers = 0;
        }

        // ASSIGNMENT CONVERSION (ESH-0074): box set!-mutated parameters.
        // Function parameters arrive as by-value Arguments. A parameter that is
        // set!-mutated needs a mutable cell (alloca) so that (a) set! has a
        // storage location to write to, and (b) any closures that capture it
        // share ONE cell — the existing let-bound-alloca capture machinery
        // (arena-move + multi-closure sharing) then applies automatically.
        // This generalizes PR #50 (named-let loopvar) to all captured,
        // set!-mutated bindings (make-counter, make-account sibling closures).
        // Skip when TCO already promoted parameters to *_tco allocas (the
        // self-recursive / named-let path keeps its own loopvar handling).
        if (!use_tco && op->define_op.value) {
            auto box_arg_it = function->arg_begin();
            if (op->define_op.parameters) {
                for (uint64_t i = 0; i < op->define_op.num_params && box_arg_it != function->arg_end(); ++i, ++box_arg_it) {
                    if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                        op->define_op.parameters[i].variable.id) {
                        std::string pname = op->define_op.parameters[i].variable.id;
                        if (astSetsVar(op->define_op.value, pname)) {
                            // A cell that a nested closure (including one made
                            // inside a named let or a loop) captures is shared
                            // with that closure, which can outlive this frame:
                            // it lives in the arena from entry, so every later
                            // read and set! on either side uses the one cell.
                            Value* box = (astHasEscapingCallCC(op->define_op.value) ||
                                           astVarCapturedByNestedClosure(op->define_op.value, pname))
                                ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                                    {getArenaPtr(), sizeConst(16)}, pname + "_cell"))
                                : static_cast<Value*>(builder->CreateAlloca(
                                    tagged_value_type, nullptr, pname));
                            builder->CreateStore(&(*box_arg_it), box);
                            symbol_table[pname] = box;
                            eshkol_debug("Assignment conversion: boxed set!-mutated param %s in %s",
                                         pname.c_str(), func_name);
                        }
                    }
                }
            }
            // ESH-0074b: the REST parameter is a binding exactly like a fixed one.
            // It arrives as the by-value Argument that follows the fixed params (the
            // symbol-table loop above walks the same order), so without a box a
            // nested closure capturing it copies the LIST VALUE into its environment
            // and the inner set! mutates a private copy that is discarded on return:
            //   (define (f . rest) ((lambda () (set! rest (cons 99 rest)))) (car rest))
            // answered 1 instead of 99, with exit 0 and no diagnostic. Boxing here
            // routes every later read/write through the same alloca, so the existing
            // capture machinery pointer-passes ONE cell.
            if (is_variadic && box_arg_it != function->arg_end() &&
                astSetsVar(op->define_op.value, op->define_op.rest_param)) {
                std::string pname = op->define_op.rest_param;
                Value* box = (astHasEscapingCallCC(op->define_op.value) ||
                                           astVarCapturedByNestedClosure(op->define_op.value, pname))
                    ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                        {getArenaPtr(), sizeConst(16)}, pname + "_rest_cell"))
                    : static_cast<Value*>(builder->CreateAlloca(
                        tagged_value_type, nullptr, pname));
                builder->CreateStore(&(*box_arg_it), box);
                symbol_table[pname] = box;
                eshkol_debug("Assignment conversion: boxed set!-mutated rest param %s in %s",
                             pname.c_str(), func_name);
            }
        }

        // RECURSIVE SHADOWING FIX: Register _func key BEFORE generating body
        // This allows recursive calls to shadow builtins (e.g., user's flatten vs tensor flatten)
        // The shadowing check at line 8120-8166 looks for func_name + "_func" in symbol tables
        symbol_table[std::string(func_name) + "_func"] = function;
        global_symbol_table[std::string(func_name) + "_func"] = function;

        // Mutual TCO: collect non-self tail call sites for musttail optimization
        mutual_tail_call_sites_.clear();
        // A freestanding image has no tail-transfer driver (a hosted runtime
        // record), so mutual tail calls there are ordinary calls.
        if (op->define_op.value && !use_tco && !freestanding_codegen_) {
            // Only do mutual TCO when self-TCO is NOT active (self-TCO uses loop transformation)
            collectMutualTailCallSites(op->define_op.value, op->define_op.value, func_name);
        }

        // TAIL TRANSFER: this body is allowed to lower a mutual tail call that
        // `musttail` cannot take into a transfer (ADR-0006 §3). Saved and
        // restored because a nested define is generated inside this one.
        Function* prev_tt_home = tail_transfer_home_;
        bool prev_tt_emitted = tail_transfer_emitted_;
        tail_transfer_home_ = mutual_tail_call_sites_.empty() ? nullptr : function;
        tail_transfer_emitted_ = false;

        // Generate function body
        Value* body_result = nullptr;
        if (op->define_op.value) {
            body_result = codegenAST(op->define_op.value);
        }

        // Clear mutual TCO sites after body generation
        mutual_tail_call_sites_.clear();
        const bool tail_transfer_needs_driver = tail_transfer_emitted_;
        tail_transfer_home_ = prev_tt_home;
        tail_transfer_emitted_ = prev_tt_emitted;

        // Clear TCO context after body generation
        if (use_tco) {
            binding_->getTCOContext().enabled = false;
            binding_->getTCOContext().func_name = "";
            binding_->getTCOContext().owner_function = nullptr;  // LE-23
            binding_->getTCOContext().loop_header = nullptr;
            // ESH-0214b (Bug 1): clear iter_scope too so a later, non-tail
            // define's back edges never inherit this loop's stale flag.
            binding_->getTCOContext().iter_scope = false;
            // ESH-0214e: likewise clear the nursery flag/handles. The base-case
            // return paths below use the LOCAL define_nursery_* captured above,
            // so zeroing tco_ctx here is safe and prevents a later non-tail
            // define from inheriting a stale nursery region.
            binding_->getTCOContext().iter_nursery = false;
            binding_->getTCOContext().nursery_region = nullptr;
            binding_->getTCOContext().nursery_saved_arena = nullptr;
        }
        eshkol_debug("Function %s body_result: %p", func_name, body_result);

        // TCO FIX: Check if block is already terminated (tail call path)
        BasicBlock* current_bb = builder->GetInsertBlock();
        if (!current_bb) {
            eshkol_error("No insertion block in function %s", func_name);
            return nullptr;
        }

        // A tail call may have emitted its own terminator.  It still needs the
        // common post-body bookkeeping below: library mode registers every
        // public function for S-expression lookup, which keeps an otherwise
        // unreferenced linkonce_odr definition in the precompiled stdlib.
        if (eshkol::llvm_compat::terminatorOrNull(current_bb)) {
            eshkol_debug("Function %s: block already terminated by tail call", func_name);
        } else if (body_result) {
            // Return the result - pack to tagged_value since functions now return tagged_value
            // If body_result is already a tagged_value, return it directly
            if (body_result->getType() == tagged_value_type) {
                // CLOSURE FIX: Check if this is a closure/lambda and register it
                // The most recently created lambda is the one being returned
                if (!last_generated_lambda_name.empty()) {
                    functions_returning_lambda[func_name] = last_generated_lambda_name;
                    eshkol_debug("Function %s returns closure/lambda %s (tagged value)",
                                func_name, last_generated_lambda_name.c_str());
                }
                // ESH-0214b (Bug 1): the self-tail define loop exits here on
                // its base case -- release the final iteration's arena scope.
                // The result is the only datum flowing out; the runtime helper
                // pops (reclaims) unless it points into the iteration span, in
                // which case it commits (keeps the memory, balanced stack).
                if (use_tco && define_iter_arena_scope) {
                    body_result = emitIterScopeFinish(body_result);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    body_result = emitIterNurseryClose(body_result, define_nursery_saved_arena);
                }
                // SW-58: retire any guard frames this loop's back edges left
                // standing. Reached on every exit, including the common one
                // that leaves the loop WITHOUT re-entering the guard.
                emitGuardReplayUnwindAt(define_guard_replay_mark);
                builder->CreateRet(body_result);
            }
            // If body_result is a function (lambda), pack as function pointer
            // CRITICAL FIX: Check for null before isa<Function>
            else if (body_result && isa<Function>(body_result)) {
                Function* lambda_func = dyn_cast<Function>(body_result);
                eshkol_debug("Function %s returns lambda %s", func_name, lambda_func->getName().str().c_str());

                // CLOSURE FIX: Register that this function returns a lambda
                functions_returning_lambda[func_name] = lambda_func->getName().str();
                eshkol_debug("Registered %s as returning lambda %s", func_name, lambda_func->getName().str().c_str());

                // Pack function pointer to tagged_value
                Value* func_addr = builder->CreatePtrToInt(lambda_func, int64_type);
                Value* func_tagged = packPtrToTaggedValue(
                    builder->CreateIntToPtr(func_addr, builder->getPtrTy()),
                    ESHKOL_VALUE_CALLABLE);  // CRITICAL: Mark as LAMBDA_SEXPR, not CONS_PTR
                // ESH-0214b (Bug 1): balance the per-iteration scope on this
                // exit path too (see the tagged-value case above).
                if (use_tco && define_iter_arena_scope) {
                    func_tagged = emitIterScopeFinish(func_tagged);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    func_tagged = emitIterNurseryClose(func_tagged, define_nursery_saved_arena);
                }
                emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
                builder->CreateRet(func_tagged);
            }
            // Otherwise, detect type and pack to tagged_value
            else {
                TypedValue typed = detectValueType(body_result);
                Value* tagged = typedValueToTaggedValue(typed);
                // ESH-0214b (Bug 1): balance the per-iteration scope on this
                // exit path too (see the tagged-value case above).
                if (use_tco && define_iter_arena_scope) {
                    tagged = emitIterScopeFinish(tagged);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    tagged = emitIterNurseryClose(tagged, define_nursery_saved_arena);
                }
                emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
                builder->CreateRet(tagged);
            }
        } else {
            // Return null tagged value as default
            eshkol_debug("Function %s has no body result, returning null tagged value", func_name);
            Value* null_tagged = packInt64ToTaggedValue(
                ConstantInt::get(int64_type, 0), true);
            // ESH-0214b (Bug 1): balance the per-iteration scope on this exit
            // path too (see the tagged-value case above).
            if (use_tco && define_iter_arena_scope) {
                null_tagged = emitIterScopeFinish(null_tagged);
            } else if (use_tco && define_iter_nursery && define_nursery_region) {
                null_tagged = emitIterNurseryClose(null_tagged, define_nursery_saved_arena);
            }
            emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
            builder->CreateRet(null_tagged);
        }

        // TAIL TRANSFER: the body just emitted queues at least one transfer, so
        // it needs a driver above it. Move the body into <name>__eshkol_tail_body
        // and rebuild `function` -- same symbol, same type, same Function* -- as
        // the loop that runs the queued transfers. Ordinary callers are
        // unaffected; only the shape of what they call changes.
        if (tail_transfer_needs_driver) {
            splitFunctionForTailDriver(function);
        }

        // CRITICAL FIX (Bug #2): Register function reference for autodiff resolution FIRST
        // Must happen BEFORE symbol_table restoration to ensure it persists
        global_symbol_table[std::string(func_name) + "_func"] = function;
        eshkol_debug("Registered function reference for autodiff in global_symbol_table: %s_func", func_name);

        // Restore previous state - but preserve TOP-LEVEL _func entries added during body execution
        // NESTED FUNCTION SCOPING FIX: Do NOT preserve nested function references (like "helper_func")
        // because they should be local to the outer function. Only preserve:
        // 1. Scoped keys (containing "." like "foo.helper_func") - these are properly scoped
        // 2. Top-level function keys (whose base name is in function_table)
        std::unordered_map<std::string, Value*> func_refs_to_preserve;
        for (auto& entry : symbol_table) {
            // Check if this is a _func entry
            if (entry.first.length() > 5 &&
                entry.first.substr(entry.first.length() - 5) == "_func") {

                // Check if this is a scoped key (contains ".")
                bool is_scoped = entry.first.find('.') != std::string::npos;

                // Check if this is a top-level function (base name in function_table)
                std::string base_name = entry.first.substr(0, entry.first.length() - 5);
                bool is_top_level = function_table.find(base_name) != function_table.end();

                // Only preserve scoped keys or top-level function keys
                if (is_scoped || is_top_level) {
                    func_refs_to_preserve[entry.first] = entry.second;
                    eshkol_debug("Preserving function reference across scope restore: %s (scoped=%d, top_level=%d)",
                                entry.first.c_str(), is_scoped, is_top_level);
                } else {
                    eshkol_debug("NOT preserving nested function reference: %s (would break scoping)",
                                entry.first.c_str());
                }
            }
        }

        symbol_table = prev_symbols;
        symbol_hott_types = prev_symbol_hott_types;

        // Re-add preserved function references
        for (auto& entry : func_refs_to_preserve) {
            symbol_table[entry.first] = entry.second;
            global_symbol_table[entry.first] = entry.second;  // Also ensure in global
        }
        
        // Add this function's reference as well
        symbol_table[std::string(func_name) + "_func"] = function;
        
        current_function = prev_function;
        current_function_is_arch_hal_ = prev_arch_hal;
        current_function_is_naked_ = prev_naked;

        // Record the AST->name memoization unconditionally: it pins nothing
        // (a plain std::map used for AD/gradient name resolution) and must be
        // available even for targets that skip the homoiconic display registry.
        lambda_ast_to_name[op] = std::string(func_name);  // MEMOIZATION FIX

        // Add named function to pending_lambda_sexprs for S-expression generation and registry.
        // Freestanding and standalone-wasm objects do not include the hosted
        // homoiconic display registry: eagerly registering every function here
        // would ptrtoint each one from main(), pinning the whole stdlib against
        // the wasm dead-strip (internalize + globalDCE).
        if (homoiconicRegistryEnabled()) {
            pending_lambda_sexprs.push_back({op, std::string(func_name)});
            eshkol_debug("Added named function %s to pending_lambda_sexprs for homoiconic display", func_name);
        }

        eshkol_debug("Generated function: %s", func_name);

        return function;
    }

bool EshkolLLVMCodeGen::isLocalCaptureStorage(Value* value) const {
        if (!value) return false;

        if (isa<Argument>(value) || isa<AllocaInst>(value) ||
            isa<IntToPtrInst>(value) || isa<CallInst>(value)) {
            return true;
        }

        return value->getType()->isPointerTy() && !isa<GlobalVariable>(value);
    }

bool EshkolLLVMCodeGen::shouldDropReplTopLevelCapture(const std::string& name) const {
        auto local_it = symbol_table.find(name);
        if (local_it != symbol_table.end() &&
            isLocalCaptureStorage(local_it->second)) {
            // Keep captures that have already been lowered to local storage in
            // an enclosing generated function. Named-let capture forwarding
            // uses pointer Arguments named like `x_cap`; dropping those just
            // because `x` is also a REPL top-level variable leaves nested
            // lambdas referring to an outer function's argument directly.
            return false;
        }

        return g_repl_user_function_names.count(name) > 0 ||
               g_repl_user_variable_names.count(name) > 0;
    }

void EshkolLLVMCodeGen::filterReplTopLevelCaptures(std::vector<std::string>& free_vars) {
        if (!g_repl_mode_enabled || free_vars.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(g_repl_mutex);
        free_vars.erase(
            std::remove_if(free_vars.begin(), free_vars.end(),
                [&](const std::string& v) {
                    return shouldDropReplTopLevelCapture(v);
                }),
            free_vars.end());
    }

Value* EshkolLLVMCodeGen::codegenNestedFunctionDefinition(const eshkol_operations_t* op) {
        // Generate unique name for this instance of the nested function
        static int nested_counter = 0;
        std::string orig_name = op->define_op.name;
        std::string func_name = orig_name + "_nested_" + std::to_string(nested_counter++);

        // Find free variables in the function body
        std::vector<std::string> free_vars;

        // NESTED CLOSURE FIX: Temporarily clear letrec exclusion set
        // The exclusion set prevents direct letrec-bound variable captures (they use GlobalVariables),
        // but nested functions INSIDE lambda bodies should still capture those variables.
        // Save and clear the set, then restore after finding free variables.
        std::set<std::string> saved_exclusions = letrec_excluded_capture_names;
        letrec_excluded_capture_names.clear();

        findFreeVariables(op->define_op.value, symbol_table,
                          op->define_op.parameters, op->define_op.num_params, free_vars);

        // Restore exclusion set
        letrec_excluded_capture_names = saved_exclusions;

        // RECURSIVE FUNCTION FIX: Remove the function's own name from free_vars
        // Recursive calls to the function should not be captured as free variables -
        // the function will be directly called, not passed as a closure capture.
        auto self_it = std::find(free_vars.begin(), free_vars.end(), orig_name);
        if (self_it != free_vars.end()) {
            free_vars.erase(self_it);
        }

        // REPL HOT RELOAD: top-level user bindings are looked up dynamically
        // through the host-owned slots, never captured. See codegenLambda for
        // the full rationale (R7RS section 4.1.4).
        filterReplTopLevelCaptures(free_vars);

        eshkol_debug("Nested function %s found %zu free variables", func_name.c_str(), free_vars.size());
        for (const std::string& var : free_vars) {
            eshkol_debug("  Free variable: %s", var.c_str());
        }

        // Store captured values in global variables (same as lambdas)
        for (const std::string& var_name : free_vars) {
            Value* var_value = nullptr;
            Value* captured_val = nullptr;

            // Try local symbol table first
            auto var_it = symbol_table.find(var_name);
            if (var_it != symbol_table.end() && var_it->second) {
                var_value = var_it->second;

                // Load actual value from storage location
                captured_val = var_value;
                if (isa<AllocaInst>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<AllocaInst>(var_value)->getAllocatedType(), var_value);
                } else if (isa<GlobalVariable>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<GlobalVariable>(var_value)->getValueType(), var_value);
                } else if (isa<Argument>(var_value)) {
                    // NESTED FUNCTION FIX: Check if the Argument belongs to the current function
                    Argument* arg = cast<Argument>(var_value);
                    Function* arg_parent = arg->getParent();
                    Function* current_func = builder->GetInsertBlock()->getParent();

                    if (arg_parent != current_func) {
                        // The Argument is from a different function (e.g., grandparent function)
                        // We need to find it in our function's capture parameters
                        bool found_in_captures = false;
                        for (auto& curr_arg : current_func->args()) {
                            std::string arg_name = curr_arg.getName().str();
                            if (arg_name == "captured_" + var_name) {
                                // Found the capture parameter in current function
                                if (curr_arg.getType()->isPointerTy()) {
                                    captured_val = builder->CreateLoad(tagged_value_type, &curr_arg);
                                } else {
                                    captured_val = &curr_arg;
                                }
                                found_in_captures = true;
                                eshkol_debug("Using current function's capture for %s (instead of outer arg)", var_name.c_str());
                                break;
                            }
                        }
                        if (!found_in_captures) {
                            // Check GlobalVariable captures
                            std::string capture_key = current_func->getName().str() + "_capture_" + var_name;
                            auto cap_it = global_symbol_table.find(capture_key);
                            if (cap_it != global_symbol_table.end() && isa<GlobalVariable>(cap_it->second)) {
                                captured_val = builder->CreateLoad(tagged_value_type, cap_it->second);
                                eshkol_debug("Using GlobalVariable capture for %s", var_name.c_str());
                            } else {
                                eshkol_warn("Cannot capture %s from outer function - not found in current function", var_name.c_str());
                                captured_val = nullptr;
                            }
                        }
                    } else if (var_value->getType()->isPointerTy()) {
                        // This is a pointer to a captured variable
                        captured_val = builder->CreateLoad(tagged_value_type, var_value);
                    } else {
                        // Function parameters are already loaded
                        captured_val = var_value;
                        eshkol_debug("Capturing function parameter: %s", var_name.c_str());
                    }
                }
            }

            if (!captured_val) {
                eshkol_warn("Could not capture variable %s for nested function %s", var_name.c_str(), func_name.c_str());
                continue;
            }

            // NESTED CAPTURE FIX: If the captured variable is already stored in a GlobalVariable
            // (from an outer function's capture), reuse that GlobalVariable instead of creating a new one.
            // This ensures that set! on the inner function modifies the same storage as the outer function.
            GlobalVariable* storage = nullptr;
            if (var_value && isa<GlobalVariable>(var_value)) {
                // The variable is already a GlobalVariable - reuse it directly
                storage = dyn_cast<GlobalVariable>(var_value);
                eshkol_debug("Reusing existing GlobalVariable for capture: %s -> %s",
                            var_name.c_str(), storage->getName().str().c_str());
                // Register in symbol tables under the capture key for lookup
                std::string capture_key = std::string(func_name) + "_capture_" + var_name;
                symbol_table[capture_key] = storage;
                global_symbol_table[capture_key] = storage;
            } else {
                // Ensure value is tagged_value
                if (captured_val->getType() != tagged_value_type) {
                    if (captured_val->getType()->isIntegerTy(64)) {
                        captured_val = packInt64ToTaggedValue(captured_val, true);
                    } else if (captured_val->getType()->isDoubleTy()) {
                        captured_val = packDoubleToTaggedValue(captured_val);
                    } else if (isa<Function>(captured_val)) {
                        Value* func_addr = builder->CreatePtrToInt(captured_val, int64_type);
                        captured_val = packInt64ToTaggedValue(func_addr, true);
                    } else {
                        TypedValue tv = detectValueType(captured_val);
                        captured_val = typedValueToTaggedValue(tv);
                    }
                }

                // Create GlobalVariable for persistent storage
                std::string capture_key = std::string(func_name) + "_capture_" + var_name;
                GlobalValue::LinkageTypes linkage = g_repl_mode_enabled ?
                    GlobalValue::LinkOnceODRLinkage : GlobalValue::InternalLinkage;
                storage = new GlobalVariable(
                    *module,
                    tagged_value_type,
                    false, // not constant
                    linkage,
                    UndefValue::get(tagged_value_type),
                    capture_key
                );

                // Store captured value in global variable
                builder->CreateStore(captured_val, storage);

                // Register in symbol tables
                symbol_table[capture_key] = storage;
                global_symbol_table[capture_key] = storage;

                // SIBLING CAPTURE FIX: Also update the original variable name to point to this GlobalVariable
                // This ensures that sibling nested functions (defined later) will see and share
                // the same capture storage, rather than creating their own separate storage.
                symbol_table[var_name] = storage;
                eshkol_debug("Stored capture: %s -> %s", var_name.c_str(), capture_key.c_str());
            }
        }

        // Store capture names for later use
        nested_function_captures[func_name] = free_vars;

        // Create polymorphic function type with extra params for captures
        // MUTABLE CAPTURE FIX: Use pointer type for captures (same as codegenLambda)
        std::vector<Type*> param_types;
        for (uint64_t i = 0; i < op->define_op.num_params; i++) {
            param_types.push_back(tagged_value_type);
        }
        for (size_t i = 0; i < free_vars.size(); i++) {
            param_types.push_back(PointerType::getUnqual(*context));  // Pointer to tagged_value
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type,
            param_types,
            false
        );

        Function* nested_func = Function::Create(
            func_type,
            Function::ExternalLinkage,
            func_name,
            module.get()
        );
        applyDefineFunctionAttributes(op->define_op, nested_func);

        // CRITICAL: Register the function BEFORE compiling body to support recursion
        function_table[func_name] = nested_func;
        nested_function_captures[func_name] = free_vars;

        // NESTED FUNCTION SCOPING FIX: Register under original name with proper scoping
        // to prevent name collisions between nested functions with the same name in
        // different outer functions (e.g., multiple functions with (define (helper ...)))
        std::string orig_func_key = std::string(orig_name) + "_func";

        // Add to local symbol_table for direct calls within this function
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_func_key] = nested_func;

        // Add scoped version to allow lookup from nested lambda bodies
        if (current_function) {
            std::string scoped_key = current_function->getName().str() + "." + orig_func_key;
            symbol_table[scoped_key] = nested_func;
            // Only add scoped key to global, not unscoped (prevents collision)
            global_symbol_table[scoped_key] = nested_func;
            eshkol_debug("Pre-registered nested function %s (scoped: %s) for recursion support",
                        func_name.c_str(), scoped_key.c_str());
        } else {
            // Top-level nested function (shouldn't happen normally, but handle it)
            global_symbol_table[orig_func_key] = nested_func;
            eshkol_debug("Pre-registered top-level nested function %s (original: %s) for recursion support",
                        func_name.c_str(), orig_name.c_str());
        }

        // Set parameter names
        auto arg_it = nested_func->arg_begin();

        // Set names for original parameters
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    arg_it->setName(op->define_op.parameters[i].variable.id);
                }
            }
        }

        // Set names for captured parameters
        for (size_t i = 0; i < free_vars.size() && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
            arg_it->setName("captured_" + free_vars[i]);
        }

        // Create basic block for function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", nested_func);
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        DebugLoc old_debug_loc = builder->getCurrentDebugLocation();

        builder->SetInsertPoint(entry);
        // nested_func carries no DISubprogram of its own, so the enclosing
        // function's location must not follow us in here.
        anchorDebugLocationToCurrentFunction();

        // ESH-0101: internal defines recurse exactly as top-level ones do.
        emitStackGuardCheck();

        // Save and set current function
        Function* prev_function = current_function;
        current_function = nested_func;
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;

        // CRITICAL: Clear symbol table to prevent referencing outer function's arguments
        // We only want the nested function's parameters and captures in scope
        symbol_table.clear();

        // Add global functions back (they should be accessible)
        for (auto& entry : function_table) {
            symbol_table[entry.first] = entry.second;
        }
        // Add global variables back
        for (auto& entry : global_symbol_table) {
            if (isa<GlobalVariable>(entry.second)) {
                symbol_table[entry.first] = entry.second;
            }
        }

        // RECURSIVE NESTED FIX: Re-register the nested function under its original name
        // This was cleared above but is needed for recursive calls to find the function
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;
        eshkol_debug("RECURSIVE FIX: Re-registered %s and %s_func in symbol_table",
                    orig_name.c_str(), orig_name.c_str());

        // Add parameters to symbol table
        arg_it = nested_func->arg_begin();
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    symbol_table[op->define_op.parameters[i].variable.id] = &(*arg_it);
                }
            }
        }

        // Add captured variables to symbol table
        // CLOSURE MUTATION FIX: Use the GlobalVariable storage directly so set! changes persist
        for (size_t i = 0; i < free_vars.size() && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
            arg_it->setName("captured_" + free_vars[i]);

            // Look up the GlobalVariable storage that was created earlier
            std::string capture_key = std::string(func_name) + "_capture_" + free_vars[i];
            eshkol_debug("Looking for GlobalVariable: %s", capture_key.c_str());

            // Try direct lookup first
            GlobalVariable* capture_storage = module->getGlobalVariable(capture_key);

            // If not found, search by iterating (handles name mangling edge cases)
            if (!capture_storage) {
                for (GlobalVariable& gv : module->globals()) {
                    if (gv.getName().str() == capture_key) {
                        capture_storage = &gv;
                        eshkol_debug("Found global via iteration: %s", capture_key.c_str());
                        break;
                    }
                }
            }

            if (capture_storage) {
                // Use the GlobalVariable directly - this allows set! to modify the shared storage
                symbol_table[free_vars[i]] = capture_storage;
                eshkol_debug("Using global capture storage for %s: %s", free_vars[i].c_str(), capture_key.c_str());
            } else {
                // MUTABLE CAPTURE FIX: Use the passed pointer directly (same as codegenLambda)
                // The argument is a pointer to the capture storage, use it directly
                symbol_table[free_vars[i]] = &(*arg_it);
                eshkol_debug("Using passed pointer for capture %s (global not found)", free_vars[i].c_str());
            }
        }

        // CRITICAL: Add self-reference for recursive calls using original name
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;

        // Generate function body
        Value* body_result = nullptr;
        if (op->define_op.value) {
            body_result = codegenAST(op->define_op.value);
        }

        // Handle return
        if (body_result) {
            if (body_result->getType() == tagged_value_type) {
                builder->CreateRet(body_result);
            } else if (body_result->getType()->isIntegerTy(64)) {
                builder->CreateRet(packInt64ToTaggedValue(body_result, true));
            } else if (body_result->getType()->isDoubleTy()) {
                builder->CreateRet(packDoubleToTaggedValue(body_result));
            } else if (isa<Function>(body_result)) {
                Value* func_ptr = builder->CreatePtrToInt(body_result, int64_type);
                builder->CreateRet(packInt64ToTaggedValue(func_ptr, true));
            } else {
                TypedValue tv = detectValueType(body_result);
                builder->CreateRet(typedValueToTaggedValue(tv));
            }
        } else {
            builder->CreateRet(packNullToTaggedValue());
        }

        // Restore state
        symbol_table = prev_symbols;
        current_function = prev_function;
        builder->restoreIP(old_point);
        builder->SetCurrentDebugLocation(old_debug_loc);
        anchorDebugLocationToCurrentFunction();

        // CLOSURE MUTATION FIX: Update outer scope to use GlobalVariables for captured variables
        // This ensures that both the nested function and outer scope share the same storage
        for (const std::string& var_name : free_vars) {
            std::string capture_key = std::string(func_name) + "_capture_" + var_name;

            // Try direct lookup first
            GlobalVariable* capture_storage = module->getGlobalVariable(capture_key);

            // If not found, search by iterating (handles name mangling edge cases)
            if (!capture_storage) {
                for (GlobalVariable& gv : module->globals()) {
                    if (gv.getName().str() == capture_key) {
                        capture_storage = &gv;
                        break;
                    }
                }
            }

            if (capture_storage) {
                // Update outer scope to use the shared GlobalVariable
                symbol_table[var_name] = capture_storage;
                eshkol_debug("Updated outer scope %s to use global storage %s", var_name.c_str(), capture_key.c_str());
            }
        }

        // Register the function in function_table under the unique name (for closure handling)
        function_table[func_name] = nested_func;
        nested_function_captures[func_name] = free_vars;

        // Also register under original name so it can be referenced in code
        // Note: We register the Function* in symbol_table, not function_table
        // This way each call to the outer function creates a new instance
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;

        eshkol_debug("Generated nested function: %s (original: %s) with %zu captures",
                    func_name.c_str(), orig_name.c_str(), free_vars.size());

        return nested_func;
    }

Value* EshkolLLVMCodeGen::codegenSet(const eshkol_operations_t* op) {
        const char* var_name = op->set_op.name;
        if (!var_name) {
            eshkol_error("set! requires a variable name");
            return packNullToTaggedValue();
        }

        // Generate code for the new value
        if (!op->set_op.value) {
            eshkol_error("set! requires a value");
            return packNullToTaggedValue();
        }

        TypedValue typed = codegenTypedAST(op->set_op.value);
        Value* new_value = typed.llvm_value;
        if (!new_value) {
            eshkol_error("set!: failed to evaluate value");
            return packNullToTaggedValue();
        }

        // Look up the variable in symbol tables
        Value* var_ptr = nullptr;

        // LIBRARY MODE FIX: In library init, prefer global variables over local allocas
        // This fixes the forward declaration pattern where set! should store to the global,
        // not a local alloca created during the define processing
        if (library_mode) {
            // Check global symbol table first in library mode
            auto git = global_symbol_table.find(var_name);
            if (git != global_symbol_table.end()) {
                if (isa<GlobalVariable>(git->second)) {
                    var_ptr = git->second;
                }
            }
        }

        // Check local symbol table
        if (!var_ptr) {
            auto it = symbol_table.find(var_name);
            if (it != symbol_table.end()) {
                var_ptr = it->second;
            }
        }

        // Check global symbol table (fallback for non-library mode or if not found locally)
        if (!var_ptr) {
            auto git = global_symbol_table.find(var_name);
            if (git != global_symbol_table.end()) {
                var_ptr = git->second;
            }
        }

        // REPL MODE: Check if variable exists in REPL registries
        if (!var_ptr && g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            auto repl_it = g_repl_symbol_addresses.find(var_name);
            if (repl_it != g_repl_symbol_addresses.end()) {
                // Variable exists in REPL context - create external global declaration
                std::string storage_name = replGlobalStorageSymbolNameLocked(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    // Create external declaration for this global variable
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer for external declaration
                        storage_name
                    );
                }
                var_ptr = global_var;
            }
        }

        if (!var_ptr) {
            eshkol_error("set!: undefined variable '%s'", var_name);
            return packNullToTaggedValue();
        }

        // OWNERSHIP ENFORCEMENT: Check if value is borrowed (immutable during borrow scope)
        if (isa<AllocaInst>(var_ptr) || isa<GlobalVariable>(var_ptr) || var_ptr->getType()->isPointerTy()) {
            Value* current_val = builder->CreateLoad(tagged_value_type, var_ptr, std::string(var_name) + ".borrow_check");
            emitBorrowMutationCheck(current_val, var_name);
        }

        // Determine if var_ptr is a pointer we can store to
        // MUTABLE CAPTURE FIX: Also accept any pointer type (for closure capture storage)
        // Valid storage types: GlobalVariable, AllocaInst, Argument pointer, or any pointer value
        // (e.g., IntToPtr result from unpacking an alloca pointer stored in closure env)
        bool is_valid_storage = isa<GlobalVariable>(var_ptr) || isa<AllocaInst>(var_ptr) ||
                                var_ptr->getType()->isPointerTy();

        if (is_valid_storage) {
            // Get the storage type
            Type* store_type = tagged_value_type;  // Default for Argument pointers
            if (GlobalVariable* gv = dyn_cast<GlobalVariable>(var_ptr)) {
                store_type = gv->getValueType();
            } else if (AllocaInst* ai = dyn_cast<AllocaInst>(var_ptr)) {
                store_type = ai->getAllocatedType();
            }
            // For Argument pointers (closure captures), assume tagged_value_type

            // Pack value to tagged_value if storage is tagged_value type
            Value* store_value = new_value;
            if (store_type == tagged_value_type && new_value->getType() != tagged_value_type) {
                // Use the TypedValue we already computed — it carries the correct
                // semantic type (BOOL, INT64, etc.) even for LLVM types like i1
                // that detectValueType would otherwise reduce to NULL.
                store_value = typedValueToTaggedValue(typed);
            } else if (store_type == int64_type && new_value->getType() != int64_type) {
                // Handle i64 storage (for function pointers, etc.)
                if (new_value->getType() == tagged_value_type) {
                    store_value = unpackInt64FromTaggedValue(new_value);
                } else if (new_value->getType()->isDoubleTy()) {
                    store_value = builder->CreateBitCast(new_value, int64_type);
                } else {
                    store_value = builder->CreateBitCast(new_value, int64_type);
                }
            }

            // ESH-0214c region write barrier: a set! that stores a region-
            // allocated value into a GLOBAL variable (which outlives every
            // region) would leave the global holding a dangling pointer after
            // region_pop. Deep-promote such a value into the global arena.
            // Restricted to GlobalVariable destinations: plain local allocas and
            // closure-capture pointers are conservatively NOT barriered here to
            // avoid over-promoting values that never actually cross a region
            // boundary (see runtime_regions.cpp / PR notes). Fast path (no active
            // region) is a single load+branch in the runtime helper.
            // A pointer-backed binding that is neither a global nor a stack
            // slot is an assignment cell: an arena cell allocated in the arena
            // current when the binding was made, shared with every closure
            // that captures it. Its address names its owning region exactly,
            // so the same barrier promotes a region value stored into a cell
            // that outlives the region (a captured variable, or a local
            // assigned from inside a with-region body; see astScanVar) and
            // leaves a store into a cell of the same region alone.
            if (ctx_ && store_type == tagged_value_type &&
                !isa<AllocaInst>(var_ptr) &&
                store_value->getType() == tagged_value_type) {
                store_value = ctx_->emitRegionWriteBarrier(
                    var_ptr, store_value,
                    isa<GlobalVariable>(var_ptr) ? "eshkol_region_write_barrier_into"
                                                 : "eshkol_region_cell_write_barrier_into");
            }

            builder->CreateStore(store_value, var_ptr);
            eshkol_debug("set! updated variable: %s", var_name);

            // ADR-0024: set! evaluates to the unspecified value.
            return tagged_->packUnspecified();
        } else {
            // Variable is not mutable (might be a function argument passed by value)
            eshkol_error("set!: variable '%s' is not mutable (not an alloca, global, or capture pointer)", var_name);
            return packNullToTaggedValue();
        }
    }

Value* EshkolLLVMCodeGen::codegenCallInlineLambda(const eshkol_operations_t* op) {
        // Generate the inline lambda
        Value* lambda = codegenLambda(&op->call_op.func->operation);
        if (!lambda) {
            eshkol_error("Failed to generate inline lambda in call expression");
            return nullptr;
        }

        // Generate arguments
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                // If block is terminated (tail call/branch), call is unreachable
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                // Otherwise use null tagged value to maintain correct arity
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed (lambdas expect tagged_value)
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // CAPTURE FIX: Use codegenClosureCall to properly handle lambdas with captures.
        // codegenLambda returns a closure (tagged_value) that contains both the function
        // pointer and captured values. codegenClosureCall extracts these and builds
        // the correct argument list including captures.
        return codegenClosureCall(lambda, call_args, "inline-lambda", true, nullptr, nullptr,
                                  !op->call_op.func->operation.lambda_op.is_variadic);
    }

Value* EshkolLLVMCodeGen::codegenCallResultAsFunc(const eshkol_operations_t* op) {
        // Evaluate the inner call to get the function value
        Value* func_result = codegenAST(op->call_op.func);
        if (!func_result) {
            if (!codegen_depth_exceeded_) {
                eshkol_error("Failed to evaluate function expression");
            }
            return nullptr;
        }

        // Generate all normal arguments first
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // Call runtime closure dispatch helper
        return codegenClosureCall(func_result, call_args, "call-result-as-func");
    }

const char* EshkolLLVMCodeGen::describeLiteralOperator(const eshkol_ast_t* head) {
        switch (head ? head->type : ESHKOL_INVALID) {
            case ESHKOL_UINT8: case ESHKOL_UINT16: case ESHKOL_UINT32:
            case ESHKOL_UINT64: case ESHKOL_INT8: case ESHKOL_INT16:
            case ESHKOL_INT32: case ESHKOL_INT64: case ESHKOL_BIGNUM_LITERAL:
                return "an integer literal";
            case ESHKOL_DOUBLE: return "a real-number literal";
            case ESHKOL_STRING: return "a string literal";
            case ESHKOL_CHAR: return "a character literal";
            case ESHKOL_BOOL: return "a boolean literal";
            case ESHKOL_NULL: return "the empty list";
            case ESHKOL_SYMBOL: return "a symbol literal";
            case ESHKOL_CONS: return "a list literal";
            case ESHKOL_TENSOR: return "a vector literal";
            default: return "this expression";
        }
    }

Value* EshkolLLVMCodeGen::codegenCallOperationResultAsFunc(const eshkol_operations_t* op) {
        // Evaluate the operation to get the closure value
        Value* func_result = codegenAST(op->call_op.func);
        if (!func_result) {
            eshkol_error("Failed to evaluate function-returning operation");
            return nullptr;
        }

        // Generate all arguments
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // Call the returned closure with the arguments
        return codegenClosureCall(func_result, call_args, "op-result-as-func");
    }

Value* EshkolLLVMCodeGen::codegenFormatBuiltin(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1) {
            return packBoolToTaggedValue(ConstantInt::get(int1_type, 0));
        }

        Value* fmt = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        if (!fmt) fmt = packNullToTaggedValue();

        Value* rest_list = packPtrToTaggedValue(
            ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
        for (int64_t i = (int64_t)op->call_op.num_vars - 1; i >= 1; i--) {
            Value* arg = ensureTaggedValue(codegenAST(&op->call_op.variables[i]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            if (!arg) arg = packNullToTaggedValue();
            Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(arg, rest_list);
            rest_list = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
        }

        Function* f = module->getFunction("eshkol_builtin_format_list");
        if (!f) {
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(), {ptr_type, ptr_type, ptr_type}, false);
            f = Function::Create(ft, Function::ExternalLinkage,
                                 "eshkol_builtin_format_list", module.get());
        }

        Value* result_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_out");
        Value* fmt_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_fmt");
        Value* args_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_args");
        builder->CreateStore(fmt, fmt_ptr);
        builder->CreateStore(rest_list, args_ptr);
        builder->CreateCall(f, {result_ptr, fmt_ptr, args_ptr});
        return builder->CreateLoad(tagged_value_type, result_ptr);
    }

int64_t EshkolLLVMCodeGen::replEnforceableArity(const std::string& func_name) {
        if (func_name.empty()) return -1;
        std::lock_guard<std::mutex> lock(g_repl_mutex);
        auto arity_it = g_repl_function_arities.find(func_name);
        if (arity_it == g_repl_function_arities.end()) {
            return -1;  // genuinely unknown / not yet defined: a real forward ref
        }
        auto var_it = g_repl_variadic_functions.find(func_name);
        if (var_it != g_repl_variadic_functions.end() && var_it->second.second) {
            return -1;  // rest slot: any count at or above `fixed` is legal
        }
        if (g_repl_lambda_captures.count(func_name)) {
            return -1;  // closure: signature carries capture slots
        }
        auto name_it = g_repl_lambda_names.find(func_name);
        if (name_it != g_repl_lambda_names.end() &&
            g_repl_lambda_captures.count(name_it->second)) {
            return -1;
        }
        return (int64_t)arity_it->second;
    }

bool EshkolLLVMCodeGen::replSlotArityMismatch(const std::string& func_name, uint64_t num_call_args) {
        int64_t expected = replEnforceableArity(func_name);
        if (expected < 0 || (uint64_t)expected == num_call_args) {
            return false;
        }
        eshkol_error_at(
            g_source_filepath.empty() ? nullptr : g_source_filepath.c_str(),
            current_source_line, current_source_column,
            g_source_text.empty() ? nullptr : g_source_text.c_str(),
            "Arity mismatch: %s requires exactly %llu argument%s but got %llu",
            source_symbol_name(func_name).c_str(), (unsigned long long)expected,
            expected == 1 ? "" : "s",
            (unsigned long long)num_call_args);
        markFatalCodegenError();
        return true;
    }

void EshkolLLVMCodeGen::emitFfiPointerArgGuard(Value* tagged_arg,
                                const std::string& extern_name,
                                const std::string& real_symbol,
                                uint64_t param_index,
                                const std::string& declared_type) {
        if (!ffiPointerArgGuardEnabled() || !tagged_arg) return;
        if (tagged_arg->getType() != tagged_value_type) return;
        BasicBlock* current_bb = builder->GetInsertBlock();
        if (!current_bb || eshkol::llvm_compat::terminatorOrNull(current_bb)) return;
        Function* current_fn = current_bb->getParent();
        if (!current_fn) return;

        Value* type_byte = getTaggedValueType(tagged_arg);
        Value* payload = unpackInt64FromTaggedValue(tagged_arg);

        // tags 1..7: INT64, DOUBLE, BOOL, CHAR, SYMBOL, DUAL_NUMBER, COMPLEX
        Value* immediate_span = builder->CreateICmpULE(
            builder->CreateSub(type_byte, ConstantInt::get(int8_type, 1)),
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX - 1));
        Value* is_logic_var = builder->CreateICmpEQ(
            type_byte, ConstantInt::get(int8_type, ESHKOL_VALUE_LOGIC_VAR));
        Value* rejected = builder->CreateOr(immediate_span, is_logic_var);

        // …except #f, the canonical spelling of a NULL pointer argument.
        Value* is_false = builder->CreateAnd(
            builder->CreateICmpEQ(type_byte,
                                  ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL)),
            builder->CreateICmpEQ(payload, ConstantInt::get(int64_type, 0)));
        rejected = builder->CreateAnd(rejected, builder->CreateNot(is_false));

        BasicBlock* ok_bb = BasicBlock::Create(*context, "ffi_ptr_arg_ok", current_fn);
        BasicBlock* err_bb = BasicBlock::Create(*context, "ffi_ptr_arg_type_error", current_fn);
        builder->CreateCondBr(rejected, err_bb, ok_bb);

        builder->SetInsertPoint(err_bb);

        // Source span, so the raised error carries "file:line:col:" like every
        // other v1.3 runtime type error.
        if (current_source_line > 0) {
            Function* set_loc_fn = module->getFunction("eshkol_set_error_location");
            if (!set_loc_fn) {
                FunctionType* set_loc_ft = FunctionType::get(
                    void_type,
                    {PointerType::getUnqual(*context), int32_type, int32_type},
                    false);
                set_loc_fn = Function::Create(set_loc_ft, Function::ExternalLinkage,
                                              "eshkol_set_error_location", module.get());
            }
            Value* file_val = g_source_filepath.empty()
                ? static_cast<Value*>(ConstantPointerNull::get(PointerType::getUnqual(*context)))
                : static_cast<Value*>(eshkol::llvm_compat::createGlobalString(*builder, g_source_filepath,
                                                                     "ffi_ptr_arg_file"));
            builder->CreateCall(set_loc_fn, {
                file_val,
                ConstantInt::get(int32_type, current_source_line),
                ConstantInt::get(int32_type, current_source_column)});
        }

        Function* err_fn = module->getFunction("eshkol_ffi_pointer_arg_type_error");
        if (!err_fn) {
            FunctionType* err_ft = FunctionType::get(
                void_type,
                {PointerType::getUnqual(*context),   // extern name (Eshkol-visible)
                 PointerType::getUnqual(*context),   // real C symbol
                 int32_type,                          // 1-based argument position
                 PointerType::getUnqual(*context),   // declared type keyword
                 int8_type,                           // observed tagged type byte
                 int64_type},                         // observed payload bits
                false);
            err_fn = Function::Create(err_ft, Function::ExternalLinkage,
                                      "eshkol_ffi_pointer_arg_type_error", module.get());
            err_fn->setDoesNotReturn();
        }
        builder->CreateCall(err_fn, {
            eshkol::llvm_compat::createGlobalString(*builder, extern_name, "ffi_ptr_arg_fn"),
            eshkol::llvm_compat::createGlobalString(*builder, real_symbol, "ffi_ptr_arg_sym"),
            ConstantInt::get(int32_type, (uint32_t)(param_index + 1)),
            eshkol::llvm_compat::createGlobalString(*builder, declared_type, "ffi_ptr_arg_decl"),
            type_byte,
            payload});
        builder->CreateUnreachable();

        builder->SetInsertPoint(ok_bb);
    }

AllocaInst* EshkolLLVMCodeGen::entryTaggedAlloca(uint64_t count, const char* name) {
        Function* fn = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        if (fn && !fn->empty()) {
            BasicBlock& entry = fn->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }
        AllocaInst* slot = builder->CreateAlloca(
            tagged_value_type,
            count > 1 ? ConstantInt::get(int64_type, count) : nullptr,
            name);
        builder->restoreIP(saved_ip);
        return slot;
    }

Value* EshkolLLVMCodeGen::codegenRegionHandleBuiltin(const eshkol_operations_t* op,
                                      const std::string& func_name) {
        const uint64_t nargs = op->call_op.num_vars;

        if (func_name == "region-open") {
            if (nargs > 2) {
                eshkol_error("region-open expects at most 2 arguments (name, size-hint), got %llu",
                             (unsigned long long)nargs);
                return packNullToTaggedValue();
            }
            AllocaInst* out = entryTaggedAlloca(1, "region_open_out");
            Value* null_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));
            Value* arg_ptrs[2] = {null_ptr, null_ptr};
            for (uint64_t i = 0; i < nargs && i < 2; i++) {
                Value* v = ensureTaggedValue(codegenAST(&op->call_op.variables[i]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    return UndefValue::get(tagged_value_type);
                }
                if (!v) v = packNullToTaggedValue();
                AllocaInst* slot = entryTaggedAlloca(1, "region_open_arg");
                builder->CreateStore(v, slot);
                arg_ptrs[i] = slot;
            }
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(),
                {ptr_type, ptr_type, ptr_type, builder->getInt32Ty()}, false);
            FunctionCallee fn = module->getOrInsertFunction("eshkol_region_open_builtin", ft);
            // reclaim = 1: the native substrate has the region machinery and the
            // escape evacuator, so a close genuinely frees.
            builder->CreateCall(fn, {out, arg_ptrs[0], arg_ptrs[1],
                                     ConstantInt::get(builder->getInt32Ty(), 1)});
            return builder->CreateLoad(tagged_value_type, out);
        }

        if (func_name == "region-open?") {
            if (nargs != 1) {
                eshkol_error("region-open? expects exactly 1 argument, got %llu",
                             (unsigned long long)nargs);
                return packNullToTaggedValue();
            }
            Value* h = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            if (!h) h = packNullToTaggedValue();
            AllocaInst* handle_slot = entryTaggedAlloca(1, "region_openp_handle");
            AllocaInst* out = entryTaggedAlloca(1, "region_openp_out");
            builder->CreateStore(h, handle_slot);
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(), {ptr_type, ptr_type}, false);
            FunctionCallee fn = module->getOrInsertFunction("eshkol_region_open_p_builtin", ft);
            builder->CreateCall(fn, {out, handle_slot});
            return builder->CreateLoad(tagged_value_type, out);
        }

        // region-close
        if (nargs < 1) {
            eshkol_error("region-close expects at least 1 argument (the handle), got 0");
            return packNullToTaggedValue();
        }

        Value* handle = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        if (!handle) handle = packNullToTaggedValue();
        AllocaInst* handle_slot = entryTaggedAlloca(1, "region_close_handle");
        builder->CreateStore(handle, handle_slot);

        const uint64_t nkeep = nargs - 1;
        Value* keeps_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));
        if (nkeep > 0) {
            AllocaInst* keeps = entryTaggedAlloca(nkeep, "region_close_keeps");
            for (uint64_t i = 0; i < nkeep; i++) {
                Value* v = ensureTaggedValue(codegenAST(&op->call_op.variables[i + 1]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    return UndefValue::get(tagged_value_type);
                }
                if (!v) v = packNullToTaggedValue();
                Value* slot = builder->CreateGEP(tagged_value_type, keeps,
                                                 ConstantInt::get(int64_type, i));
                builder->CreateStore(v, slot);
            }
            keeps_ptr = keeps;
        }

        AllocaInst* out = entryTaggedAlloca(1, "region_close_out");
        FunctionType* ft = FunctionType::get(
            builder->getVoidTy(), {ptr_type, ptr_type, ptr_type, int64_type}, false);
        FunctionCallee fn = module->getOrInsertFunction("eshkol_region_close_builtin", ft);
        builder->CreateCall(fn, {out, handle_slot, keeps_ptr,
                                 ConstantInt::get(int64_type, nkeep)});
        return builder->CreateLoad(tagged_value_type, out);
    }

void EshkolLLVMCodeGen::emitBoundsCheckRaise(Value* bad, const char* msg) {
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* ok_bb = BasicBlock::Create(*context, "bounds_ok", func);
        BasicBlock* fail_bb = BasicBlock::Create(*context, "bounds_fail", func);
        builder->CreateCondBr(bad, fail_bb, ok_bb);

        builder->SetInsertPoint(fail_bb);
        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(void_type, {ptr_type}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage,
                                          "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }
        Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type =
                FunctionType::get(ptr_type, {int32_type, ptr_type}, false);
            make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                                            "eshkol_make_exception_with_header", module.get());
        }
        Value* msg_str = builder->CreateGlobalString(msg);
        Value* exc = builder->CreateCall(make_exc_func,
            {ConstantInt::get(int32_type, ESHKOL_EXCEPTION_ERROR), msg_str});
        builder->CreateCall(raise_func, {exc});
        builder->CreateUnreachable();

        builder->SetInsertPoint(ok_bb);
    }

std::string EshkolLLVMCodeGen::externDeclaredParamType(const std::string& eshkol_name,
                                        const std::string& real_symbol,
                                        uint64_t param_index) const {
        for (const std::string& key : {eshkol_name, real_symbol}) {
            if (key.empty()) continue;
            auto it = extern_param_type_names_.find(key);
            if (it == extern_param_type_names_.end()) continue;
            if (param_index >= it->second.size()) continue;
            return it->second[param_index];
        }
        return std::string();
    }

bool EshkolLLVMCodeGen::externTypeIsPointerLike(const std::string& declared) {
        return declared == "ptr" || declared == "string" || declared == "char*" ||
               declared == "void*";
    }

Value* EshkolLLVMCodeGen::emitCheckedByte(Value* value, const std::string& who) {
        Function* fn = builder->GetInsertBlock()->getParent();
        Value* base = getBaseType(getTaggedValueType(value));
        Value* is_fixnum = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_bignum = isHeapSubtype(value, HEAP_SUBTYPE_BIGNUM);
        Value* is_exact_integer = builder->CreateOr(is_fixnum, is_bignum);
        BasicBlock* type_ok = BasicBlock::Create(*context, "byte_type_ok", fn);
        BasicBlock* bad_type = BasicBlock::Create(*context, "byte_bad_type", fn);
        BasicBlock* fixnum = BasicBlock::Create(*context, "byte_fixnum", fn);
        BasicBlock* bignum = BasicBlock::Create(*context, "byte_bignum", fn);
        BasicBlock* range_ok = BasicBlock::Create(*context, "byte_range_ok", fn);
        BasicBlock* bad_range = BasicBlock::Create(*context, "byte_bad_range", fn);
        builder->CreateCondBr(is_exact_integer, type_ok, bad_type);
        builder->SetInsertPoint(bad_type);
        arith_->emitTypeError((who + ": expected exact integer in range 0..255").c_str());
        builder->SetInsertPoint(type_ok);
        builder->CreateCondBr(is_fixnum, fixnum, bignum);
        builder->SetInsertPoint(fixnum);
        Value* raw = unpackInt64FromTaggedValue(value);
        Value* fix_ok = builder->CreateAnd(
            builder->CreateICmpSGE(raw, ConstantInt::get(int64_type, 0)),
            builder->CreateICmpSLE(raw, ConstantInt::get(int64_type, 255)));
        builder->CreateCondBr(fix_ok, range_ok, bad_range);
        builder->SetInsertPoint(bignum);
        Value* zero = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        Value* max = packInt64ToTaggedValue(ConstantInt::get(int64_type, 255), true);
        Value* ge0 = arith_->emitBignumCompareCall(value, zero, 4);
        Value* le255 = arith_->emitBignumCompareCall(value, max, 3);
        Value* bn_ok = builder->CreateAnd(
            builder->CreateICmpNE(unpackInt64FromTaggedValue(ge0), ConstantInt::get(int64_type, 0)),
            builder->CreateICmpNE(unpackInt64FromTaggedValue(le255), ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(bn_ok, range_ok, bad_range);
        builder->SetInsertPoint(bad_range);
        arith_->emitTypeError((who + ": expected exact integer in range 0..255").c_str());
        builder->SetInsertPoint(range_ok);
        Value* safe_number = arith_->extractAsDouble(value);
        Value* safe_integer = builder->CreateFPToSI(safe_number, int64_type);
        return builder->CreateTrunc(safe_integer, int8_type);
    }

Value* EshkolLLVMCodeGen::codegenCall(const eshkol_operations_t* op) {
        return codegenCallTask(op).run();
    }

namespace eshkol::llvm_codegen_detail {
llvm::GlobalValue::LinkageTypes sexprGlobalLinkage(
    bool library_mode, llvm::GlobalValue::LinkageTypes local_non_windows) {
    return ::sexprGlobalLinkage(library_mode, local_non_windows);
}
llvm::Value* resolveRegionAlias(llvm::IRBuilder<>& b, llvm::Module& module,
                                llvm::Type* tagged, llvm::Value* value) {
    return ::resolveRegionAlias(b, module, tagged, value);
}
} // namespace eshkol::llvm_codegen_detail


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
        g_llvm_modules[module_ref] = std::move(wrapper);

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
        g_llvm_modules[module_ref] = std::move(wrapper);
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
        g_llvm_modules[module_ref] = std::move(wrapper);

        return module_ref;
    } catch (const std::exception& e) {
        eshkol_error("Failed to generate LLVM IR (library mode): %s", e.what());
        return nullptr;
    }
}

int eshkol_add_stdlib_identity(LLVMModuleRef module_ref, const char* symbol) {
    if (!module_ref || !symbol || !*symbol) return -1;
    auto it = g_llvm_modules.find(module_ref);
    if (it == g_llvm_modules.end() || !it->second->module) return -1;

    Module& module = *it->second->module;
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
    
    std::error_code ec;
    raw_fd_ostream file(filename, ec, sys::fs::OF_None);
    
    if (ec) {
        eshkol_error("Failed to open file %s: %s", filename, ec.message().c_str());
        return -1;
    }
    
    module->print(file, nullptr);
    return 0;
}

int eshkol_compile_llvm_ir_to_object(LLVMModuleRef module_ref, const char* filename) {
    if (!module_ref || !filename) return -1;
    
    auto it = g_llvm_modules.find(module_ref);
    if (it == g_llvm_modules.end()) {
        eshkol_error("Invalid LLVM module reference");
        return -1;
    }
    
    Module* module = it->second->module.get();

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
        // Keep backend instruction selection and register allocation linear when
        // a module contains a huge generated function (e.g., deeply nested
        // quoted-datum builders), while preserving full -O codegen elsewhere.
        constexpr unsigned kMaxBackendOptInstructions = 50000;
        for (const llvm::Function& fn : *module) {
            if (!fn.isDeclaration() &&
                fn.getInstructionCount() > kMaxBackendOptInstructions) {
#if LLVM_VERSION_MAJOR >= 18
                codegen_opt = llvm::CodeGenOptLevel::None;
#else
                codegen_opt = llvm::CodeGenOpt::None;
#endif
                break;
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

    auto it = g_llvm_modules.find(module_ref);
    if (it == g_llvm_modules.end()) {
        eshkol_error("Module not found in registry for bitcode emission");
        return -1;
    }

    Module* module = it->second->module.get();
    if (!module) return -1;

    std::error_code ec;
    raw_fd_ostream dest(filename, ec, sys::fs::OF_None);
    if (ec) {
        eshkol_error("Failed to open bitcode file %s: %s", filename, ec.message().c_str());
        return -1;
    }

    WriteBitcodeToFile(*module, dest);
    dest.flush();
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
            return -1;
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
        int result = eshkol::pkg::run_subprocess(
            link_args, nullptr, link_subprocess_timeout_seconds());

        if (result == eshkol::pkg::SUBPROCESS_TIMEOUT) {
            std::remove(temp_obj.c_str());
            eshkol_error("Linking timed out after %u seconds and was aborted "
                         "(set ESHKOL_LINK_TIMEOUT_SECONDS to adjust)",
                         link_subprocess_timeout_seconds());
            return -1;
        }
        if (result != 0) {
            std::remove(temp_obj.c_str());
            eshkol_error("Linking failed with exit code %d", result);
            return -1;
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

    auto it = g_llvm_modules.find(module_ref);
    if (it != g_llvm_modules.end()) {
        // This will automatically destroy both the module and context
        g_llvm_modules.erase(it);
    }
}

void eshkol_release_module_for_jit(LLVMModuleRef module_ref) {
    if (!module_ref) return;

    auto it = g_llvm_modules.find(module_ref);
    if (it != g_llvm_modules.end()) {
        // Release ownership of the module (JIT will take it)
        // But keep the context alive by not erasing the entry, just releasing the module pointer
        it->second->module.release();  // Don't delete module - JIT owns it now
        // Note: Context stays alive in g_llvm_modules until process exit
        // This is intentional - the context must outlive the JIT-compiled code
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

    auto it = g_llvm_modules.find(module_ref);
    if (it == g_llvm_modules.end()) {
        eshkol_error("Invalid LLVM module reference");
        return -1;
    }

    Module* module = it->second->module.get();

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
        // Keep backend instruction selection and register allocation linear when
        // a module contains a huge generated function (e.g., deeply nested
        // quoted-datum builders), while preserving full -O codegen elsewhere.
        constexpr unsigned kMaxBackendOptInstructions = 50000;
        for (const llvm::Function& fn : *module) {
            if (!fn.isDeclaration() &&
                fn.getInstructionCount() > kMaxBackendOptInstructions) {
#if LLVM_VERSION_MAJOR >= 18
                codegen_opt = llvm::CodeGenOptLevel::None;
#else
                codegen_opt = llvm::CodeGenOpt::None;
#endif
                break;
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

    // Write buffer to file
    std::error_code ec;
    raw_fd_ostream file(filename, ec, sys::fs::OF_None);
    if (ec) {
        eshkol_error("Failed to open WASM output file %s: %s", filename, ec.message().c_str());
        free(buffer);
        return -1;
    }

    file.write(reinterpret_cast<const char*>(buffer), size);
    file.close();
    free(buffer);

    eshkol_info("Successfully wrote WebAssembly file: %s", filename);
    return 0;
}

} // extern "C"

#endif // ESHKOL_LLVM_BACKEND_ENABLED
