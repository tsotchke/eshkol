// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#include <eshkol/abi_fingerprint.h>
#define g_repl_mode_enabled (::eshkol::llvm_codegen_detail::replModeEnabled())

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

// TypedValue lowering, tagged packing/unpacking, and polymorphic wrappers moved to lib/backend/llvm_codegen_typed_values.cpp


#endif // ESHKOL_LLVM_BACKEND_ENABLED
