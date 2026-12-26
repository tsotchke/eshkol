//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//

#ifndef ESHKOL_JIT_TARGET_CONFIG_H
#define ESHKOL_JIT_TARGET_CONFIG_H

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/TargetParser/Triple.h>

#include <cstddef>
#include <vector>

namespace eshkol {

/**
 * @brief Returns whether @p triple is the Windows ARM64 COFF JIT target.
 */
inline bool is_windows_aarch64_coff(const llvm::Triple& triple) {
    return triple.getArch() == llvm::Triple::aarch64 &&
           triple.isOSWindows() &&
           triple.getObjectFormat() == llvm::Triple::COFF;
}

/**
 * @brief Applies target-specific IR contracts required before ORC codegen.
 *
 * LLVM 21's AArch64 COFF Small model emits direct ADRP/PAGEOFF references for
 * ordinary external data declarations. ORC's Windows ARM64 object layer is
 * RuntimeDyldCOFFAArch64, whose direct PAGEBASE relocation has only +/-4 GiB
 * reach; JIT allocations and data exported by the host executable routinely
 * occupy unrelated parts of the 64-bit address space. RuntimeDyld already has
 * the correct unlimited-reach mechanism for COFF imports: a per-section import
 * address cell populated with an absolute 64-bit relocation to the host datum.
 * Marking declarations dllimport makes LLVM emit the required __imp_ load and
 * lets RuntimeDyld build that nearby cell.
 *
 * Additionally, LLVM 21's RuntimeDyldCOFFAArch64 drops non-zero in-place
 * addends on IMAGE_REL_ARM64_PAGEOFFSET_12L / IMAGE_REL_ARM64_PAGEBASE_REL21
 * relocations when SelectionDAG folds `getelementptr(@global, +offset)` into
 * `adrp x, global+offset; ldr x, [x, #offset]` (e.g. loading the second word
 * of a 16-byte `eshkol_tagged_value_t` global at `+8` reads offset `+0`
 * instead). Inserting a zero-cost empty inline-asm register barrier on the
 * base `@global` forces zero-addend `adrp + add` followed by a plain hardware
 * `ldr [x, #offset]` with no relocation on the load.
 *
 * Only Windows ARM64 COFF targets are modified; non-Windows targets retain
 * their native visibility/relocation contract. The function is idempotent and
 * returns the number of IR sites updated.
 */
inline std::size_t prepare_jit_module_for_target(
    llvm::Module& module,
    const llvm::Triple& triple
) {
    if (!is_windows_aarch64_coff(triple)) {
        return 0;
    }

    std::size_t changed = 0;
    for (llvm::GlobalVariable& global : module.globals()) {
        if (!global.isDeclaration() ||
            global.getDLLStorageClass() != llvm::GlobalValue::DefaultStorageClass) {
            continue;
        }

        global.setDLLStorageClass(llvm::GlobalValue::DLLImportStorageClass);
        ++changed;
    }

    llvm::LLVMContext& ctx = module.getContext();
    auto* ptr_ty = llvm::PointerType::getUnqual(ctx);
    auto* barrier_fn_ty = llvm::FunctionType::get(ptr_ty, {ptr_ty}, false);
    llvm::InlineAsm* barrier_asm = llvm::InlineAsm::get(
        barrier_fn_ty, "", "=r,0", /*hasSideEffects=*/false);

    auto make_barrier = [&](llvm::Value* base, llvm::Instruction* insert_before) -> llvm::Value* {
        return llvm::CallInst::Create(
            barrier_fn_ty, barrier_asm, {base}, "", insert_before->getIterator());
    };

    for (llvm::Function& fn : module) {
        if (fn.isDeclaration()) {
            continue;
        }

        // 1. Materialize ConstantExpr GEPs rooted at a GlobalVariable with a
        //    non-zero offset behind a zero-cost register barrier so SelectionDAG
        //    cannot fold the offset into an IMAGE_REL_ARM64_PAGEOFFSET_12L addend.
        struct ConstGepUse {
            llvm::Instruction* user;
            unsigned op_idx;
            llvm::ConstantExpr* ce;
            llvm::GlobalVariable* base_gv;
        };
        std::vector<ConstGepUse> const_geps;
        std::vector<llvm::GetElementPtrInst*> inst_geps;

        for (llvm::BasicBlock& bb : fn) {
            for (llvm::Instruction& inst : bb) {
                if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
                    if (!gep->hasAllZeroIndices()) {
                        if (llvm::isa<llvm::GlobalVariable>(gep->getPointerOperand())) {
                            inst_geps.push_back(gep);
                        }
                    }
                }
                for (unsigned i = 0, e = inst.getNumOperands(); i < e; ++i) {
                    auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(inst.getOperand(i));
                    if (!ce || ce->getOpcode() != llvm::Instruction::GetElementPtr) {
                        continue;
                    }
                    auto* gep_op = llvm::cast<llvm::GEPOperator>(ce);
                    if (gep_op->hasAllZeroIndices()) {
                        continue;
                    }
                    auto* base_gv = llvm::dyn_cast<llvm::GlobalVariable>(
                        gep_op->getPointerOperand());
                    if (!base_gv) {
                        continue;
                    }
                    const_geps.push_back({&inst, i, ce, base_gv});
                }
            }
        }

        for (llvm::GetElementPtrInst* gep : inst_geps) {
            llvm::Value* opaque_base = make_barrier(gep->getPointerOperand(), gep);
            gep->setOperand(0, opaque_base);
            ++changed;
        }

        for (const ConstGepUse& use : const_geps) {
            llvm::Instruction* insert_before = use.user;
            if (auto* phi = llvm::dyn_cast<llvm::PHINode>(use.user)) {
                insert_before = phi->getIncomingBlock(use.op_idx)->getTerminator();
            }
            auto* gep_op = llvm::cast<llvm::GEPOperator>(use.ce);
            llvm::Value* opaque_base = make_barrier(use.base_gv, insert_before);
            std::vector<llvm::Value*> indices;
            indices.reserve(gep_op->getNumIndices());
            for (auto it = gep_op->idx_begin(), end = gep_op->idx_end(); it != end; ++it) {
                indices.push_back(it->get());
            }
            auto* new_gep = llvm::GetElementPtrInst::Create(
                gep_op->getSourceElementType(),
                opaque_base,
                indices,
                "",
                insert_before->getIterator());
            new_gep->setIsInBounds(gep_op->isInBounds());
            use.user->setOperand(use.op_idx, new_gep);
            ++changed;
        }
    }
    return changed;
}

}  // namespace eshkol

#endif  // ESHKOL_JIT_TARGET_CONFIG_H
