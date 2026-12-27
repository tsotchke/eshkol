// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#include <eshkol/build_config.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/DiagnosticPrinter.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/Transforms/Scalar/DCE.h>
#include <cstdlib>
#include <sstream>
#include <filesystem>
#ifdef ESHKOL_LLVM_BACKEND_ENABLED
using namespace llvm;
using namespace eshkol;
#define g_optimization_level (::eshkol::llvm_codegen_detail::optimizationLevel())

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
#ifndef ESHKOL_CODEGEN_FILETYPE
#define ESHKOL_CODEGEN_FILETYPE CodeGenFileType::ObjectFile
#endif
#ifndef ESHKOL_GET_INTRINSIC
#define ESHKOL_GET_INTRINSIC(mod, id, types) Intrinsic::getOrInsertDeclaration(mod, id, types)
#endif
#else
#ifndef ESHKOL_CODEGEN_FILETYPE
#define ESHKOL_CODEGEN_FILETYPE CGFT_ObjectFile
#endif
#define ESHKOL_GET_INTRINSIC(mod, id, types) Intrinsic::getDeclaration(mod, id, types)
#endif

// Optimization level (0-3), configurable via -O flag. Default: 0 (no optimization).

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
        unsigned count = fn.getInstructionCount();
        if (count > kMaxOptimizedFunctionInstructions) {
            fn.removeFnAttr(llvm::Attribute::AlwaysInline);
            fn.removeFnAttr(llvm::Attribute::OptimizeForSize);
            fn.removeFnAttr(llvm::Attribute::MinSize);
            fn.addFnAttr(llvm::Attribute::NoInline);
            fn.addFnAttr(llvm::Attribute::OptimizeNone);
            eshkol_info("Demoted function '%s' (%u instructions > %u) to optnone+noinline",
                        fn.getName().str().c_str(), count, kMaxOptimizedFunctionInstructions);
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

    // B-6: enable SLP vectorization at -O2+ (when not targeting a portable
    // stdlib baseline via ESHKOL_TARGET_CPU, where verify_portable_stdlib.py
    // enforces a 128-bit double vector ceiling) and function merging at -O1+.
    llvm::PipelineTuningOptions pto;
    if (opt_level != llvm::OptimizationLevel::O0) {
        const char* portable_cpu = std::getenv("ESHKOL_TARGET_CPU");
        const bool is_portable_target = portable_cpu && portable_cpu[0] != '\0';
        if (opt_level != llvm::OptimizationLevel::O1 && !is_portable_target) {
            pto.SLPVectorization = true;
        }
        pto.MergeFunctions = true;
    }
    llvm::PassBuilder PB(TM, pto, std::nullopt, &PIC);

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
        // Post-optimization guard for backend MachineScheduler: if IR passes
        // (e.g. SimplifyCFG/inlining) produced a giant single basic block or
        // oversized function, mark it optnone+noinline before instruction
        // selection/scheduling so AArch64 RegPressureTracker cannot go O(N^2).
        constexpr unsigned kMaxCodegenBasicBlockInstructions = 2500;
        for (llvm::Function& fn : module) {
            if (fn.isDeclaration() || fn.hasOptNone()) continue;
            bool too_large = fn.getInstructionCount() > kMaxOptimizedFunctionInstructions;
            if (!too_large) {
                for (const llvm::BasicBlock& bb : fn) {
                    if (bb.size() > kMaxCodegenBasicBlockInstructions) {
                        too_large = true;
                        break;
                    }
                }
            }
            if (too_large) {
                fn.removeFnAttr(llvm::Attribute::AlwaysInline);
                fn.removeFnAttr(llvm::Attribute::OptimizeForSize);
                fn.removeFnAttr(llvm::Attribute::MinSize);
                fn.addFnAttr(llvm::Attribute::NoInline);
                fn.addFnAttr(llvm::Attribute::OptimizeNone);
                eshkol_info("Post-opt demoted function '%s' (%u instructions) to optnone+noinline for MachineScheduler",
                            fn.getName().str().c_str(), fn.getInstructionCount());
            }
        }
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


namespace eshkol::llvm_codegen_detail {
void coerceCallArgIntegerTypes(llvm::Module& module) { ::coerceCallArgIntegerTypes(module); }
void coerceIntegerBinaryOperandTypes(llvm::Module& module) { ::coerceIntegerBinaryOperandTypes(module); }
void normalizeDebugLocations(llvm::Module& module, llvm::LLVMContext& ctx) { ::normalizeDebugLocations(module, ctx); }
void optimizeModule(llvm::Module& module, llvm::TargetMachine* TM, bool is_wasm) { ::optimizeModule(module, TM, is_wasm); }
void deadStripWasmModule(llvm::Module& module) { ::deadStripWasmModule(module); }
#if LLVM_VERSION_MAJOR >= 18
llvm::CodeGenOptLevel getCodeGenOptLevel() { return ::getCodeGenOptLevel(); }
#else
llvm::CodeGenOpt::Level getCodeGenOptLevel() { return ::getCodeGenOptLevel(); }
#endif
unsigned int linkSubprocessTimeoutSeconds() { return link_subprocess_timeout_seconds(); }
bool appendHostRuntimeLinkArgs(std::vector<std::string>& link_args) { return append_host_runtime_link_args(link_args); }
void appendConfiguredLinkArgs(const char* raw_args, std::vector<std::string>& link_args) { append_configured_link_args(raw_args, link_args); }
void appendHostAgentFfiDependencyLinkArgs(std::vector<std::string>& link_args,
                                          const std::filesystem::path& agent_library_dir) {
    append_host_agent_ffi_dependency_link_args(link_args, agent_library_dir);
}
void appendHostLlvmLinkArgs(std::vector<std::string>& link_args) { append_host_llvm_link_args(link_args); }
void appendHostTensorcoreLinkArgs(std::vector<std::string>& link_args) { append_host_tensorcore_link_args(link_args); }
}  // namespace eshkol::llvm_codegen_detail

#endif // ESHKOL_LLVM_BACKEND_ENABLED
