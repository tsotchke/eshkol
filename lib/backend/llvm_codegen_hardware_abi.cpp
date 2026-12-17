//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Hardware layout, target intrinsic, inline-asm, and atomic/fence ABI lowering
// for EshkolLLVMCodeGen (extracted from llvm_codegen.cpp).
//

#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
#include <llvm/IR/InlineAsm.h>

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

#endif // ESHKOL_LLVM_BACKEND_ENABLED
