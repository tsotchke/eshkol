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

