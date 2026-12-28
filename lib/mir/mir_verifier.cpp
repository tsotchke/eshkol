/*
 * mir_verifier.cpp — ADR-0067 Phase 2 Executable MIR Verifier & Printer.
 *
 * Enforces every structural, SSA, CFG, arity, and no_gc / allocation-domain
 * invariant before any backend (ESKB VM, C11 AOT, Baseline JIT, LLVM plugin)
 * is allowed to lower a MirModule. Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/mir/mir.h>

#include <sstream>
#include <unordered_set>

namespace eshkol::mir {

const char* mir_type_name(MirType t) noexcept {
    switch (t) {
        case MirType::Void:  return "void";
        case MirType::Bool:  return "bool";
        case MirType::I64:   return "i64";
        case MirType::F64:   return "f64";
        case MirType::Value: return "val";
        case MirType::Ptr:   return "ptr";
        case MirType::FnRef: return "fnref";
    }
    return "unknown";
}

const char* mir_op_name(MirOp op) noexcept {
    switch (op) {
        case MirOp::Invalid:      return "invalid";
        case MirOp::ConstUnit:    return "const.unit";
        case MirOp::ConstBool:    return "const.bool";
        case MirOp::ConstI64:     return "const.i64";
        case MirOp::ConstF64:     return "const.f64";
        case MirOp::ConstString:  return "const.str";
        case MirOp::ConstSymbol:  return "const.sym";
        case MirOp::Copy:         return "copy";
        case MirOp::LoadLocal:    return "load.local";
        case MirOp::StoreLocal:   return "store.local";
        case MirOp::LoadGlobal:   return "load.global";
        case MirOp::StoreGlobal:  return "store.global";
        case MirOp::Box:          return "box";
        case MirOp::Unbox:        return "unbox";
        case MirOp::VecCreate:    return "vec.create";
        case MirOp::VecMake:      return "vec.make";
        case MirOp::VecRef:       return "vec.ref";
        case MirOp::VecRefF64:    return "vec.ref.f64";
        case MirOp::VecSet:       return "vec.set";
        case MirOp::VecLen:       return "vec.len";
        case MirOp::IsInt:        return "is.int";
        case MirOp::IsReal:       return "is.real";
        case MirOp::IsString:     return "is.string";
        case MirOp::ReadLine:     return "io.read_line";
        case MirOp::StringToNumber: return "str.to_number";
        case MirOp::RegionEnter:  return "region.enter";
        case MirOp::RegionExit:   return "region.exit";
        case MirOp::Alloc:        return "alloc";
        case MirOp::Promote:      return "promote";
        case MirOp::Release:      return "release";
        case MirOp::Add:          return "add";
        case MirOp::Sub:          return "sub";
        case MirOp::Mul:          return "mul";
        case MirOp::Div:          return "div";
        case MirOp::Mod:          return "mod";
        case MirOp::Quotient:     return "quotient";
        case MirOp::Remainder:    return "remainder";
        case MirOp::Neg:          return "neg";
        case MirOp::Abs:          return "abs";
        case MirOp::Min:          return "min";
        case MirOp::Max:          return "max";
        case MirOp::Sqrt:         return "sqrt";
        case MirOp::Sin:          return "sin";
        case MirOp::Cos:          return "cos";
        case MirOp::Exp:          return "exp";
        case MirOp::Log:          return "log";
        case MirOp::Eq:           return "eq";
        case MirOp::Lt:           return "lt";
        case MirOp::Gt:           return "gt";
        case MirOp::Le:           return "le";
        case MirOp::Ge:           return "ge";
        case MirOp::Not:          return "not";
        case MirOp::Truthy:       return "truthy";
        case MirOp::CallDirect:   return "call.direct";
        case MirOp::CallIndirect: return "call.indirect";
        case MirOp::RuntimeCall:  return "call.runtime";
        case MirOp::TensorKernel: return "tensor.kernel";
        case MirOp::PushHandler:  return "handler.push";
        case MirOp::PopHandler:   return "handler.pop";
        case MirOp::Perform:      return "effect.perform";
        case MirOp::Resume:       return "effect.resume";
        case MirOp::Safepoint:    return "safepoint";
        case MirOp::Print:        return "print";
        case MirOp::Display:      return "display";
        case MirOp::Newline:      return "newline";
        case MirOp::Exit:         return "exit";
    }
    return "unknown";
}

MirVerifyResult MirVerifier::verify(const MirModule& mod) const {
    MirVerifyResult res;
    auto fail = [&](MirFunctionId fid, MirBlockId bid, const std::string& msg) {
        res.ok = false;
        res.errors.push_back(MirVerifyError{fid, bid, msg});
    };

    if (mod.abi_version != ESHKOL_MIR_ABI_VERSION) {
        fail(kInvalidMirFunction, kInvalidMirBlock,
             "MIR ABI version mismatch: expected " +
                 std::to_string(ESHKOL_MIR_ABI_VERSION) + ", got " +
                 std::to_string(mod.abi_version));
    }

    if (mod.functions.empty()) {
        fail(kInvalidMirFunction, kInvalidMirBlock, "MIR module has no functions");
        return res;
    }

    if (mod.entry_function != kInvalidMirFunction &&
        mod.entry_function >= mod.functions.size()) {
        fail(kInvalidMirFunction, kInvalidMirBlock,
             "entry_function index out of range");
    }

    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const MirFunction& fn = mod.functions[fi];
        if (fn.id != static_cast<MirFunctionId>(fi)) {
            fail(fn.id, kInvalidMirBlock, "function id does not match table index");
        }
        if (fn.blocks.empty()) {
            fail(fn.id, kInvalidMirBlock, "function '" + fn.name + "' has no basic blocks");
            continue;
        }

        std::unordered_set<MirValueId> defined_vals;
        for (const MirParam& p : fn.params) {
            if (p.value_id == kInvalidMirValue) {
                fail(fn.id, 0, "parameter '" + p.name + "' has invalid value id");
            } else if (!defined_vals.insert(p.value_id).second) {
                fail(fn.id, 0, "duplicate parameter value id %" + std::to_string(p.value_id));
            }
        }

        for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
            const MirBlock& blk = fn.blocks[bi];
            if (blk.id != static_cast<MirBlockId>(bi)) {
                fail(fn.id, blk.id, "block id does not match block table index");
            }
            for (const MirInstr& ins : blk.instrs) {
                if (ins.op == MirOp::Invalid) {
                    fail(fn.id, blk.id, "invalid MIR opcode");
                    continue;
                }
                /* ADR-0067 Section 4.1: no_gc functions cannot allocate in Managed domain */
                if (fn.no_gc && ins.op == MirOp::Alloc &&
                    ins.alloc_domain == MirAllocDomain::Managed) {
                    fail(fn.id, blk.id,
                         "no_gc function '" + fn.name +
                             "' cannot perform Managed domain allocation");
                }
                if (ins.op == MirOp::LoadLocal || ins.op == MirOp::StoreLocal) {
                    if (ins.local_slot >= fn.locals.size()) {
                        fail(fn.id, blk.id,
                             "local slot #" + std::to_string(ins.local_slot) +
                                 " out of range");
                    }
                }
                if (ins.op == MirOp::LoadGlobal || ins.op == MirOp::StoreGlobal) {
                    if (ins.global_slot >= mod.globals.size()) {
                        fail(fn.id, blk.id,
                             "global slot #" + std::to_string(ins.global_slot) +
                                 " out of range");
                    }
                }
                if (ins.op == MirOp::CallDirect) {
                    if (ins.callee_fn >= mod.functions.size()) {
                        fail(fn.id, blk.id,
                             "CallDirect target function id out of range");
                    } else {
                        const MirFunction& callee = mod.functions[ins.callee_fn];
                        if (ins.operands.size() != callee.params.size()) {
                            fail(fn.id, blk.id,
                                 "CallDirect arity mismatch calling '" + callee.name +
                                     "': expected " + std::to_string(callee.params.size()) +
                                     ", got " + std::to_string(ins.operands.size()));
                        }
                    }
                }
                for (MirValueId opv : ins.operands) {
                    if (opv == kInvalidMirValue || !defined_vals.count(opv)) {
                        fail(fn.id, blk.id,
                             "operand %" + std::to_string(opv) +
                                 " used before definition in " + mir_op_name(ins.op));
                    }
                }
                if (ins.result != kInvalidMirValue) {
                    if (!defined_vals.insert(ins.result).second) {
                        fail(fn.id, blk.id,
                             "SSA value %" + std::to_string(ins.result) +
                                 " redefined");
                    }
                }
            }

            /* Verify terminator */
            const MirTerminator& t = blk.term;
            switch (t.kind) {
                case MirTermKind::Unreachable:
                    break;
                case MirTermKind::Jump:
                    if (t.target_then >= fn.blocks.size()) {
                        fail(fn.id, blk.id, "Jump target block out of range");
                    }
                    break;
                case MirTermKind::Branch:
                    if (t.cond == kInvalidMirValue || !defined_vals.count(t.cond)) {
                        fail(fn.id, blk.id, "Branch condition undefined");
                    }
                    if (t.target_then >= fn.blocks.size() ||
                        t.target_else >= fn.blocks.size()) {
                        fail(fn.id, blk.id, "Branch target block out of range");
                    }
                    break;
                case MirTermKind::Return:
                case MirTermKind::ReturnValues:
                    for (MirValueId rv : t.values) {
                        if (rv == kInvalidMirValue || !defined_vals.count(rv)) {
                            fail(fn.id, blk.id, "Return value %" + std::to_string(rv) + " undefined");
                        }
                    }
                    break;
                case MirTermKind::TailCallDirect:
                    if (t.tail_callee >= mod.functions.size()) {
                        fail(fn.id, blk.id, "TailCallDirect target function out of range");
                    } else {
                        const MirFunction& callee = mod.functions[t.tail_callee];
                        if (t.values.size() != callee.params.size()) {
                            fail(fn.id, blk.id,
                                 "TailCallDirect arity mismatch calling '" + callee.name + "'");
                        }
                    }
                    for (MirValueId av : t.values) {
                        if (av == kInvalidMirValue || !defined_vals.count(av)) {
                            fail(fn.id, blk.id, "TailCallDirect arg undefined");
                        }
                    }
                    break;
                case MirTermKind::TailCallIndirect:
                    for (MirValueId av : t.values) {
                        if (av == kInvalidMirValue || !defined_vals.count(av)) {
                            fail(fn.id, blk.id, "TailCallIndirect arg undefined");
                        }
                    }
                    break;
            }
        }
    }

    return res;
}

std::string print_mir_module(const MirModule& mod) {
    std::ostringstream os;
    os << "; Eshkol Executable MIR v" << mod.abi_version << "\n";
    for (const MirFunction& fn : mod.functions) {
        os << "fn @" << fn.name << "#" << fn.id << "(";
        for (size_t i = 0; i < fn.params.size(); ++i) {
            if (i > 0) os << ", ";
            os << "%" << fn.params[i].value_id << ": " << mir_type_name(fn.params[i].type);
        }
        os << ") -> " << mir_type_name(fn.return_type);
        if (fn.no_gc) os << " [no_gc]";
        if (fn.is_entry) os << " [entry]";
        os << " {\n";
        for (const MirBlock& blk : fn.blocks) {
            os << "  bb" << blk.id << " ; " << blk.label << "\n";
            for (const MirInstr& ins : blk.instrs) {
                os << "    ";
                if (ins.result != kInvalidMirValue) {
                    os << "%" << ins.result << ": " << mir_type_name(ins.type) << " = ";
                }
                os << mir_op_name(ins.op);
                if (ins.op == MirOp::ConstI64) os << " " << ins.imm_i64;
                else if (ins.op == MirOp::ConstF64) os << " " << ins.imm_f64;
                else if (ins.op == MirOp::ConstBool) os << " " << (ins.imm_bool ? "true" : "false");
                else if (ins.op == MirOp::LoadLocal || ins.op == MirOp::StoreLocal) os << " $" << ins.local_slot;
                else if (ins.op == MirOp::CallDirect) os << " @" << ins.callee_fn;
                for (MirValueId ov : ins.operands) os << " %" << ov;
                os << "\n";
            }
            os << "    ";
            switch (blk.term.kind) {
                case MirTermKind::Unreachable: os << "unreachable\n"; break;
                case MirTermKind::Jump: os << "jump bb" << blk.term.target_then << "\n"; break;
                case MirTermKind::Branch:
                    os << "br %" << blk.term.cond << ", bb" << blk.term.target_then
                       << ", bb" << blk.term.target_else << "\n";
                    break;
                case MirTermKind::Return:
                case MirTermKind::ReturnValues:
                    os << "ret";
                    for (MirValueId rv : blk.term.values) os << " %" << rv;
                    os << "\n";
                    break;
                case MirTermKind::TailCallDirect:
                    os << "tailcall @" << blk.term.tail_callee;
                    for (MirValueId av : blk.term.values) os << " %" << av;
                    os << "\n";
                    break;
                case MirTermKind::TailCallIndirect:
                    os << "tailcall.indirect\n";
                    break;
            }
        }
        os << "}\n";
    }
    return os.str();
}

}  // namespace eshkol::mir
