/*
 * mir_lower_eskb.cpp — Executable MIR -> Production ESKB v2 Bytecode Lowerer
 * (ADR-0067 Phase 3).
 *
 * Emits production ESKB v2 bytecode directly from verified Executable MIR:
 *   - Multi-function modules via OP_CLOSURE / OP_CALL / OP_TAIL_CALL / OP_RETURN
 *   - O(1)-stack tail calls on the production VM (`OP_TAIL_CALL`)
 *   - Full CFG basic-block lowering with patched jump/branch targets
 *   - Exact IEEE 802.3 CRC-32 checksum & ADR-0012 ABI provenance
 *   - Fail-closed on unsupported MIR ops. Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/mir/mir_lower_eskb.h>
#include "../backend/eskb_format.h"

#include <cstring>
#include <unordered_map>

namespace eshkol::mir {

namespace {

enum VmOp : uint8_t {
    OP_NOP           = 0,
    OP_CONST         = 1,
    OP_NIL           = 2,
    OP_TRUE          = 3,
    OP_FALSE         = 4,
    OP_POP           = 5,
    OP_DUP           = 6,
    OP_ADD           = 7,
    OP_SUB           = 8,
    OP_MUL           = 9,
    OP_DIV           = 10,
    OP_MOD           = 11,
    OP_NEG           = 12,
    OP_ABS           = 13,
    OP_EQ            = 14,
    OP_LT            = 15,
    OP_GT            = 16,
    OP_LE            = 17,
    OP_GE            = 18,
    OP_NOT           = 19,
    OP_GET_LOCAL     = 20,
    OP_SET_LOCAL     = 21,
    OP_CLOSURE       = 24,
    OP_CALL          = 25,
    OP_TAIL_CALL     = 26,
    OP_RETURN        = 27,
    OP_JUMP          = 28,
    OP_JUMP_IF_FALSE = 29,
    OP_PRINT         = 35,
    OP_HALT          = 36,
    OP_NATIVE_CALL   = 37
};

/* Production VM native call IDs (lib/backend/vm_native.c) */
constexpr int32_t kNativeSin       = 20;
constexpr int32_t kNativeCos       = 21;
constexpr int32_t kNativeExp       = 23;
constexpr int32_t kNativeLog       = 24;
constexpr int32_t kNativeSqrt      = 25;
constexpr int32_t kNativeMin       = 33;
constexpr int32_t kNativeMax       = 34;
constexpr int32_t kNativeModulo    = 36;
constexpr int32_t kNativeRemainder = 37;
constexpr int32_t kNativeQuotient  = 38;

struct ConstEntry {
    uint8_t tag{ESKB_CONST_NIL};
    int64_t iv{0};
    double fv{0.0};
    std::string sv;
};

struct Instr {
    uint8_t op{OP_NOP};
    int32_t operand{0};
};

void push_leb_u64(std::vector<uint8_t>& out, uint64_t v) {
    do {
        uint8_t byte = static_cast<uint8_t>(v & 0x7Fu);
        v >>= 7;
        if (v != 0) byte |= 0x80u;
        out.push_back(byte);
    } while (v != 0);
}

uint64_t zigzag_i32(int32_t v) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(v) << 1)) ^
           static_cast<uint64_t>(v >> 31);
}

void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

class MirEskbEmitter {
public:
    explicit MirEskbEmitter(const MirModule& mod) : mod_(mod) {}

    bool emit() {
        if (mod_.entry_function == kInvalidMirFunction ||
            mod_.entry_function >= mod_.functions.size()) {
            error_ = "MirLowerESKB: module has no valid entry function";
            return false;
        }

        /* Pre-allocate a constant pool slot for every function's PC (patched after layout) */
        fn_const_idx_.assign(mod_.functions.size(), -1);
        for (size_t fi = 0; fi < mod_.functions.size(); ++fi) {
            fn_const_idx_[fi] = add_const_int(0);
        }

        /* Instruction 0: jump to __main__ entry (patched once __main__ PC is known) */
        size_t entry_jump_pc = code_.size();
        code_.push_back({OP_JUMP, 0});

        /* Emit all non-entry helper functions first */
        for (size_t fi = 0; fi < mod_.functions.size(); ++fi) {
            if (fi == mod_.entry_function) continue;
            int32_t fn_pc = static_cast<int32_t>(code_.size());
            consts_[fn_const_idx_[fi]].iv = static_cast<int64_t>(fn_pc);
            if (!emit_function(mod_.functions[fi], /*is_entry=*/false)) return false;
        }

        /* Emit entry function (__main__) and patch entry jump */
        int32_t main_pc = static_cast<int32_t>(code_.size());
        consts_[fn_const_idx_[mod_.entry_function]].iv = static_cast<int64_t>(main_pc);
        code_[entry_jump_pc].operand = main_pc;
        if (!emit_function(mod_.functions[mod_.entry_function], /*is_entry=*/true)) return false;

        return true;
    }

    std::vector<uint8_t> serialize(uint32_t& out_crc) const {
        std::vector<uint8_t> const_sec;
        push_leb_u64(const_sec, consts_.size());
        for (const ConstEntry& c : consts_) {
            const_sec.push_back(c.tag);
            if (c.tag == ESKB_CONST_INT64) {
                uint64_t bits = 0;
                std::memcpy(&bits, &c.iv, sizeof(bits));
                for (int i = 0; i < 8; ++i) const_sec.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
            } else if (c.tag == ESKB_CONST_F64) {
                uint64_t bits = 0;
                std::memcpy(&bits, &c.fv, sizeof(bits));
                for (int i = 0; i < 8; ++i) const_sec.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
            } else if (c.tag == ESKB_CONST_STRING) {
                push_leb_u64(const_sec, c.sv.size());
                const_sec.insert(const_sec.end(), c.sv.begin(), c.sv.end());
            }
        }

        std::vector<uint8_t> code_sec;
        push_leb_u64(code_sec, 1u);
        const char* main_name = "__main__";
        push_leb_u64(code_sec, 8u);
        code_sec.insert(code_sec.end(), main_name, main_name + 8);
        push_leb_u64(code_sec, 0u);
        push_leb_u64(code_sec, static_cast<uint64_t>(max_entry_locals_));
        push_leb_u64(code_sec, 0u);
        push_leb_u64(code_sec, code_.size());
        for (const Instr& ins : code_) {
            code_sec.push_back(ins.op);
            push_leb_u64(code_sec, zigzag_i32(ins.operand));
        }

        std::vector<uint8_t> payload;
        push_leb_u64(payload, 2u);
        payload.push_back(ESKB_SECTION_CONST);
        push_leb_u64(payload, const_sec.size());
        payload.push_back(ESKB_SECTION_CODE);
        push_leb_u64(payload, code_sec.size());
        payload.insert(payload.end(), const_sec.begin(), const_sec.end());
        payload.insert(payload.end(), code_sec.begin(), code_sec.end());

        out_crc = crc32_ieee(payload.data(), payload.size());

        std::vector<uint8_t> out(16u + payload.size(), 0);
        put_u32_le(&out[0], ESKB_MAGIC);
        put_u32_le(&out[4], ESKB_VERSION);
        put_u32_le(&out[8], ESKB_FLAG_LITTLE_ENDIAN | ESKB_FLAG_OBJECT_ABI_V2);
        put_u32_le(&out[12], out_crc);
        std::memcpy(&out[16], payload.data(), payload.size());
        return out;
    }

    size_t const_count() const { return consts_.size(); }
    size_t instr_count() const { return code_.size(); }
    const std::string& error() const { return error_; }

private:
    const MirModule& mod_;
    std::vector<ConstEntry> consts_;
    std::vector<Instr> code_;
    std::vector<int32_t> fn_const_idx_;
    int32_t max_entry_locals_{0};
    std::string error_;

    int32_t add_const_int(int64_t v) {
        int32_t idx = static_cast<int32_t>(consts_.size());
        ConstEntry e;
        e.tag = ESKB_CONST_INT64;
        e.iv = v;
        consts_.push_back(e);
        return idx;
    }

    int32_t add_const_float(double v) {
        int32_t idx = static_cast<int32_t>(consts_.size());
        ConstEntry e;
        e.tag = ESKB_CONST_F64;
        e.fv = v;
        consts_.push_back(e);
        return idx;
    }

    int32_t add_const_string(const std::string& s) {
        int32_t idx = static_cast<int32_t>(consts_.size());
        ConstEntry e;
        e.tag = ESKB_CONST_STRING;
        e.sv = s;
        consts_.push_back(e);
        return idx;
    }

    bool emit_function(const MirFunction& fn, bool is_entry) {
        /* Slot layout relative to fp:
         *   [0 .. n_params-1]                   : caller-pushed params
         *   [n_params .. n_params+n_locals-1]   : MIR mutable locals
         *   [n_params+n_locals .. total-1]      : SSA value slots */
        int32_t next_slot = static_cast<int32_t>(fn.params.size());
        std::unordered_map<MirValueId, int32_t> val_slot;
        for (size_t i = 0; i < fn.params.size(); ++i) {
            val_slot[fn.params[i].value_id] = static_cast<int32_t>(i);
        }
        std::vector<int32_t> local_slot(fn.locals.size(), 0);
        for (size_t i = 0; i < fn.locals.size(); ++i) {
            local_slot[i] = next_slot++;
        }
        for (const MirBlock& blk : fn.blocks) {
            for (const MirInstr& ins : blk.instrs) {
                if (ins.result != kInvalidMirValue) {
                    val_slot[ins.result] = next_slot++;
                }
            }
        }

        int32_t extra_slots = next_slot - static_cast<int32_t>(fn.params.size());
        if (is_entry) max_entry_locals_ = next_slot;
        for (int32_t s = 0; s < extra_slots; ++s) {
            code_.push_back({OP_NIL, 0});
        }

        /* Emit basic blocks and record jump patches */
        std::vector<int32_t> block_pc(fn.blocks.size(), -1);
        struct Patch {
            size_t instr_idx;
            MirBlockId target_bb;
        };
        std::vector<Patch> patches;

        auto push_val = [&](MirValueId v) {
            code_.push_back({OP_GET_LOCAL, val_slot.at(v)});
        };
        auto store_res = [&](MirValueId r) {
            code_.push_back({OP_SET_LOCAL, val_slot.at(r)});
        };

        for (const MirBlock& blk : fn.blocks) {
            block_pc[blk.id] = static_cast<int32_t>(code_.size());

            for (const MirInstr& ins : blk.instrs) {
                switch (ins.op) {
                    case MirOp::ConstUnit:
                        code_.push_back({OP_NIL, 0});
                        if (ins.result != kInvalidMirValue) store_res(ins.result);
                        else code_.push_back({OP_POP, 0});
                        break;
                    case MirOp::ConstBool:
                        code_.push_back({ins.imm_bool ? OP_TRUE : OP_FALSE, 0});
                        store_res(ins.result);
                        break;
                    case MirOp::ConstI64:
                        code_.push_back({OP_CONST, add_const_int(ins.imm_i64)});
                        store_res(ins.result);
                        break;
                    case MirOp::ConstF64:
                        code_.push_back({OP_CONST, add_const_float(ins.imm_f64)});
                        store_res(ins.result);
                        break;
                    case MirOp::ConstString:
                    case MirOp::ConstSymbol:
                        code_.push_back({OP_CONST, add_const_string(ins.symbol)});
                        store_res(ins.result);
                        break;
                    case MirOp::Copy:
                    case MirOp::Promote:
                    case MirOp::Box:
                    case MirOp::Unbox:
                        push_val(ins.operands[0]);
                        store_res(ins.result);
                        break;
                    case MirOp::LoadLocal:
                        code_.push_back({OP_GET_LOCAL, local_slot[ins.local_slot]});
                        store_res(ins.result);
                        break;
                    case MirOp::StoreLocal:
                        push_val(ins.operands[0]);
                        code_.push_back({OP_SET_LOCAL, local_slot[ins.local_slot]});
                        break;
                    case MirOp::RegionEnter:
                    case MirOp::RegionExit:
                    case MirOp::Release:
                    case MirOp::Safepoint:
                        break;
                    case MirOp::Add:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_ADD, 0}); store_res(ins.result); break;
                    case MirOp::Sub:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_SUB, 0}); store_res(ins.result); break;
                    case MirOp::Mul:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_MUL, 0}); store_res(ins.result); break;
                    case MirOp::Div:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_DIV, 0}); store_res(ins.result); break;
                    case MirOp::Quotient:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_NATIVE_CALL, kNativeQuotient}); store_res(ins.result); break;
                    case MirOp::Remainder:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_NATIVE_CALL, kNativeRemainder}); store_res(ins.result); break;
                    case MirOp::Mod:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_NATIVE_CALL, kNativeModulo}); store_res(ins.result); break;
                    case MirOp::Neg:
                        push_val(ins.operands[0]); code_.push_back({OP_NEG, 0}); store_res(ins.result); break;
                    case MirOp::Abs:
                        push_val(ins.operands[0]); code_.push_back({OP_ABS, 0}); store_res(ins.result); break;
                    case MirOp::Min:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_NATIVE_CALL, kNativeMin}); store_res(ins.result); break;
                    case MirOp::Max:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_NATIVE_CALL, kNativeMax}); store_res(ins.result); break;
                    case MirOp::Sqrt:
                        push_val(ins.operands[0]); code_.push_back({OP_NATIVE_CALL, kNativeSqrt}); store_res(ins.result); break;
                    case MirOp::Sin:
                        push_val(ins.operands[0]); code_.push_back({OP_NATIVE_CALL, kNativeSin}); store_res(ins.result); break;
                    case MirOp::Cos:
                        push_val(ins.operands[0]); code_.push_back({OP_NATIVE_CALL, kNativeCos}); store_res(ins.result); break;
                    case MirOp::Exp:
                        push_val(ins.operands[0]); code_.push_back({OP_NATIVE_CALL, kNativeExp}); store_res(ins.result); break;
                    case MirOp::Log:
                        push_val(ins.operands[0]); code_.push_back({OP_NATIVE_CALL, kNativeLog}); store_res(ins.result); break;
                    case MirOp::Eq:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_EQ, 0}); store_res(ins.result); break;
                    case MirOp::Lt:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_LT, 0}); store_res(ins.result); break;
                    case MirOp::Gt:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_GT, 0}); store_res(ins.result); break;
                    case MirOp::Le:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_LE, 0}); store_res(ins.result); break;
                    case MirOp::Ge:
                        push_val(ins.operands[0]); push_val(ins.operands[1]);
                        code_.push_back({OP_GE, 0}); store_res(ins.result); break;
                    case MirOp::Not:
                        push_val(ins.operands[0]); code_.push_back({OP_NOT, 0}); store_res(ins.result); break;
                    case MirOp::Truthy:
                        /* Production VM OP_NOT implements exact Scheme truthiness:
                         * (not #f) -> #t, (not 0) -> #f; double OP_NOT yields exact boolean! */
                        push_val(ins.operands[0]);
                        code_.push_back({OP_NOT, 0});
                        code_.push_back({OP_NOT, 0});
                        store_res(ins.result);
                        break;
                    case MirOp::CallDirect: {
                        code_.push_back({OP_CLOSURE, fn_const_idx_[ins.callee_fn]});
                        for (MirValueId av : ins.operands) push_val(av);
                        code_.push_back({OP_CALL, static_cast<int32_t>(ins.operands.size())});
                        store_res(ins.result);
                        break;
                    }
                    case MirOp::Print:
                        push_val(ins.operands[0]);
                        code_.push_back({OP_PRINT, 0});
                        break;
                    default:
                        error_ = std::string("MirLowerESKB: unsupported MIR op '") +
                                 mir_op_name(ins.op) + "' — fail closed";
                        return false;
                }
            }

            /* Terminator */
            const MirTerminator& term = blk.term;
            switch (term.kind) {
                case MirTermKind::Unreachable:
                    code_.push_back({OP_HALT, 0});
                    break;
                case MirTermKind::Jump:
                    patches.push_back({code_.size(), term.target_then});
                    code_.push_back({OP_JUMP, 0});
                    break;
                case MirTermKind::Branch:
                    push_val(term.cond);
                    patches.push_back({code_.size(), term.target_else});
                    code_.push_back({OP_JUMP_IF_FALSE, 0});
                    patches.push_back({code_.size(), term.target_then});
                    code_.push_back({OP_JUMP, 0});
                    break;
                case MirTermKind::Return:
                case MirTermKind::ReturnValues:
                    if (term.values.empty()) code_.push_back({OP_NIL, 0});
                    else push_val(term.values[0]);
                    code_.push_back({is_entry ? OP_HALT : OP_RETURN, 0});
                    break;
                case MirTermKind::TailCallDirect:
                    code_.push_back({OP_CLOSURE, fn_const_idx_[term.tail_callee]});
                    for (MirValueId av : term.values) push_val(av);
                    code_.push_back({OP_TAIL_CALL, static_cast<int32_t>(term.values.size())});
                    break;
                default:
                    error_ = "MirLowerESKB: unsupported terminator — fail closed";
                    return false;
            }
        }

        for (const Patch& p : patches) {
            code_[p.instr_idx].operand = block_pc[p.target_bb];
        }
        return true;
    }
};

}  // namespace

MirEskbEmitResult MirLowerESKB::emit(const MirModule& mod) const {
    MirEskbEmitResult res;
    MirVerifier verifier;
    MirVerifyResult vr = verifier.verify(mod);
    if (!vr.ok) {
        res.error = "MirLowerESKB refused unverified MIR: " +
                    (vr.errors.empty() ? "unknown error" : vr.errors.front().message);
        return res;
    }

    MirEskbEmitter emitter(mod);
    if (!emitter.emit()) {
        res.error = emitter.error();
        return res;
    }
    res.eskb_bytes = emitter.serialize(res.crc32);
    res.constant_count = emitter.const_count();
    res.instruction_count = emitter.instr_count();
    res.ok = true;
    return res;
}

}  // namespace eshkol::mir
