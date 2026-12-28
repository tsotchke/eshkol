/*
 * hir_lower_vm.cpp — Direct Erased-HIR -> ESKB v2 VM bytecode lowerer (ADR-0004).
 *
 * Emits portable ESKB v2 bytecode (matching lib/backend/eskb_format.h and
 * lib/core/os_self_host.c) with IEEE 802.3 CRC-32 footer/header checksum and
 * ADR-0012 Stage 5 ABI provenance flag.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir_lower_vm.h>
#include "../backend/eskb_format.h"

#include <cstring>
#include <unordered_map>

namespace eshkol::hir {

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
    OP_RETURN        = 27,
    OP_JUMP          = 28,
    OP_JUMP_IF_FALSE = 29,
    OP_PRINT         = 35,
    OP_HALT          = 36,
    OP_VOID          = 63
};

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

class VMEmitter {
public:
    explicit VMEmitter(const HirModule& mod) : mod_(mod) {}

    bool emit() {
        for (size_t i = 0; i < mod_.roots().size(); ++i) {
            if (!emit_node(mod_.roots()[i])) return false;
            if (i + 1 < mod_.roots().size()) {
                code_.push_back({OP_POP, 0});
            }
        }
        code_.push_back({OP_HALT, 0});
        /* Production vm_run.c stores locals on the operand stack at fp + slot.
         * Reserve next_slot_ slots at function entry and shift all absolute jump
         * targets by +next_slot_ so temporary pushes never overwrite locals. */
        if (next_slot_ > 0) {
            std::vector<Instr> prefixed;
            prefixed.reserve(static_cast<size_t>(next_slot_) + code_.size());
            for (int32_t s = 0; s < next_slot_; ++s) {
                prefixed.push_back({OP_NIL, 0});
            }
            for (Instr ins : code_) {
                if (ins.op == OP_JUMP || ins.op == OP_JUMP_IF_FALSE) {
                    ins.operand += next_slot_;
                }
                prefixed.push_back(ins);
            }
            for (int32_t ci : fn_pc_consts_) {
                consts_[static_cast<size_t>(ci)].iv += static_cast<int64_t>(next_slot_);
            }
            code_ = std::move(prefixed);
        }
        return true;
    }

    const std::vector<ConstEntry>& consts() const noexcept { return consts_; }
    const std::vector<Instr>& code() const noexcept { return code_; }
    int32_t local_count() const noexcept { return next_slot_; }
    const std::string& error() const noexcept { return error_; }

private:
    const HirModule& mod_;
    std::vector<ConstEntry> consts_;
    std::vector<Instr> code_;
    std::unordered_map<PlaceId, int32_t> locals_;
    std::unordered_map<std::string, int32_t> fn_consts_;
    std::vector<int32_t> fn_pc_consts_;
    int32_t next_slot_{0};
    int32_t last_lambda_const_{-1};
    std::string error_;

    int32_t add_unique_int(int64_t v) {
        consts_.push_back({ESKB_CONST_INT64, v, 0.0, {}});
        return static_cast<int32_t>(consts_.size() - 1);
    }

    int32_t add_int(int64_t v) {
        for (size_t i = 0; i < consts_.size(); ++i) {
            if (consts_[i].tag == ESKB_CONST_INT64 && consts_[i].iv == v) {
                return static_cast<int32_t>(i);
            }
        }
        consts_.push_back({ESKB_CONST_INT64, v, 0.0, {}});
        return static_cast<int32_t>(consts_.size() - 1);
    }

    int32_t add_f64(double v) {
        consts_.push_back({ESKB_CONST_F64, 0, v, {}});
        return static_cast<int32_t>(consts_.size() - 1);
    }

    int32_t add_str(const std::string& s) {
        consts_.push_back({ESKB_CONST_STRING, 0, 0.0, s});
        return static_cast<int32_t>(consts_.size() - 1);
    }

    bool emit_node(HirNodeId id) {
        const HirNode* n = mod_.node(id);
        if (!n) {
            error_ = "invalid HIR node id";
            return false;
        }
        switch (n->kind) {
            case HirKind::Unit:
            case HirKind::ProofTerm:
                code_.push_back({OP_VOID, 0});
                return true;

            case HirKind::LiteralInt:
                code_.push_back({OP_CONST, add_int(n->int_val)});
                return true;

            case HirKind::LiteralFloat:
                code_.push_back({OP_CONST, add_f64(n->float_val)});
                return true;

            case HirKind::LiteralBool:
                code_.push_back({n->bool_val ? OP_TRUE : OP_FALSE, 0});
                return true;

            case HirKind::LiteralString:
            case HirKind::LiteralSymbol:
                code_.push_back({OP_CONST, add_str(n->text)});
                return true;

            case HirKind::Var: {
                auto it = locals_.find(n->place);
                if (it == locals_.end()) {
                    code_.push_back({OP_NIL, 0});
                } else {
                    code_.push_back({OP_GET_LOCAL, it->second});
                }
                return true;
            }

            case HirKind::Set: {
                if (!n->children.empty()) {
                    if (!emit_node(n->children[0])) return false;
                } else {
                    code_.push_back({OP_VOID, 0});
                }
                auto it = locals_.find(n->place);
                if (it != locals_.end()) {
                    /* Production vm_run.c OP_SET_LOCAL pops the stack top;
                     * duplicate so set! still yields a value on the stack. */
                    code_.push_back({OP_DUP, 0});
                    code_.push_back({OP_SET_LOCAL, it->second});
                }
                return true;
            }

            case HirKind::Lambda: {
                if (n->children.empty()) {
                    error_ = "HirLowerVM: lambda missing body";
                    return false;
                }
                const int32_t fn_const_idx = add_unique_int(0);
                fn_pc_consts_.push_back(fn_const_idx);
                const size_t skip_idx = code_.size();
                code_.push_back({OP_JUMP, 0});

                const int32_t body_pc = static_cast<int32_t>(code_.size());
                consts_[static_cast<size_t>(fn_const_idx)].iv = static_cast<int64_t>(body_pc);

                auto saved_locals = std::move(locals_);
                const int32_t saved_next_slot = next_slot_;
                locals_.clear();
                next_slot_ = 0;
                for (const HirBinding& b : n->bindings) {
                    locals_[b.place] = next_slot_++;
                }
                const int32_t n_params = next_slot_;
                const size_t body_start = code_.size();
                if (!emit_node(n->children[0])) return false;
                const int32_t extra_locals = next_slot_ - n_params;
                if (extra_locals > 0) {
                    std::vector<Instr> fn_body(code_.begin() + static_cast<std::ptrdiff_t>(body_start),
                                               code_.end());
                    code_.resize(body_start);
                    for (int32_t s = 0; s < extra_locals; ++s) {
                        code_.push_back({OP_NIL, 0});
                    }
                    for (Instr ins : fn_body) {
                        if (ins.op == OP_JUMP || ins.op == OP_JUMP_IF_FALSE) {
                            ins.operand += extra_locals;
                        }
                        code_.push_back(ins);
                    }
                }
                code_.push_back({OP_RETURN, 0});

                locals_ = std::move(saved_locals);
                next_slot_ = saved_next_slot;
                code_[skip_idx].operand = static_cast<int32_t>(code_.size());
                code_.push_back({OP_CLOSURE, fn_const_idx});
                last_lambda_const_ = fn_const_idx;
                return true;
            }

            case HirKind::Define: {
                last_lambda_const_ = -1;
                if (!n->children.empty()) {
                    if (!emit_node(n->children[0])) return false;
                } else {
                    code_.push_back({OP_VOID, 0});
                }
                int32_t slot = next_slot_++;
                locals_[n->place] = slot;
                if (last_lambda_const_ >= 0 && !n->text.empty()) {
                    fn_consts_[n->text] = last_lambda_const_;
                }
                code_.push_back({OP_DUP, 0});
                code_.push_back({OP_SET_LOCAL, slot});
                return true;
            }

            case HirKind::Let: {
                for (const HirBinding& b : n->bindings) {
                    if (!emit_node(b.init)) return false;
                    int32_t slot = next_slot_++;
                    locals_[b.place] = slot;
                    /* Production vm_run.c OP_SET_LOCAL pops the initializer value. */
                    code_.push_back({OP_SET_LOCAL, slot});
                }
                if (n->children.empty()) {
                    code_.push_back({OP_VOID, 0});
                    return true;
                }
                if (!emit_node(n->children[0])) return false;
                /* Run cleanup Drop/Close nodes without disturbing result on stack */
                for (size_t i = 1; i < n->children.size(); ++i) {
                    const HirNode* ch = mod_.node(n->children[i]);
                    if (ch && (ch->kind == HirKind::Drop || ch->kind == HirKind::Close)) {
                        continue;
                    }
                    code_.push_back({OP_POP, 0});
                    if (!emit_node(n->children[i])) return false;
                }
                return true;
            }

            case HirKind::If: {
                if (n->children.size() != 3) {
                    error_ = "HirKind::If expects 3 children";
                    return false;
                }
                if (!emit_node(n->children[0])) return false;
                const size_t jz_idx = code_.size();
                code_.push_back({OP_JUMP_IF_FALSE, 0});
                if (!emit_node(n->children[1])) return false;
                const size_t jmp_idx = code_.size();
                code_.push_back({OP_JUMP, 0});
                /* Production eskb_reader.c relocates function-local absolute targets. */
                code_[jz_idx].operand = static_cast<int32_t>(code_.size());
                if (!emit_node(n->children[2])) return false;
                code_[jmp_idx].operand = static_cast<int32_t>(code_.size());
                return true;
            }

            case HirKind::Seq:
            case HirKind::Region: {
                bool emitted_any = false;
                for (HirNodeId ch_id : n->children) {
                    const HirNode* ch = mod_.node(ch_id);
                    if (ch && (ch->kind == HirKind::Drop || ch->kind == HirKind::Close)) {
                        continue;
                    }
                    if (emitted_any) code_.push_back({OP_POP, 0});
                    if (!emit_node(ch_id)) return false;
                    emitted_any = true;
                }
                if (!emitted_any) code_.push_back({OP_VOID, 0});
                return true;
            }

            case HirKind::Owned:
            case HirKind::Move:
            case HirKind::Promote:
            case HirKind::Cast:
            case HirKind::RefinementGuard:
                return n->children.empty() ? (code_.push_back({OP_VOID, 0}), true)
                                           : emit_node(n->children[0]);

            case HirKind::Borrow:
                if (n->children.size() >= 2) return emit_node(n->children[1]);
                if (!n->children.empty()) return emit_node(n->children[0]);
                code_.push_back({OP_VOID, 0});
                return true;

            case HirKind::Drop:
            case HirKind::Close:
                code_.push_back({OP_VOID, 0});
                return true;

            case HirKind::Call: {
                const std::string& op = n->text;
                /* User-defined function call: production VM OP_CALL expects
                 * [callee, arg0, ..., argN-1] on the operand stack. */
                auto fn_it = fn_consts_.find(op);
                if (fn_it != fn_consts_.end()) {
                    code_.push_back({OP_CLOSURE, fn_it->second});
                    for (HirNodeId cid : n->children) {
                        if (!emit_node(cid)) return false;
                    }
                    code_.push_back({OP_CALL, static_cast<int32_t>(n->children.size())});
                    return true;
                }
                if (n->place != kInvalidPlace) {
                    auto loc_it = locals_.find(n->place);
                    if (loc_it != locals_.end()) {
                        code_.push_back({OP_GET_LOCAL, loc_it->second});
                        for (HirNodeId cid : n->children) {
                            if (!emit_node(cid)) return false;
                        }
                        code_.push_back({OP_CALL, static_cast<int32_t>(n->children.size())});
                        return true;
                    }
                }
                if (op == "-" && n->children.size() == 1) {
                    code_.push_back({OP_CONST, add_int(0)});
                    if (!emit_node(n->children[0])) return false;
                    code_.push_back({OP_SUB, 0});
                    return true;
                }
                if (n->children.size() >= 2 && (op == "+" || op == "-" || op == "*")) {
                    if (!emit_node(n->children[0])) return false;
                    const uint8_t vm_op = (op == "+") ? OP_ADD : (op == "-") ? OP_SUB : OP_MUL;
                    for (size_t i = 1; i < n->children.size(); ++i) {
                        if (!emit_node(n->children[i])) return false;
                        code_.push_back({vm_op, 0});
                    }
                    return true;
                }
                for (HirNodeId cid : n->children) {
                    if (!emit_node(cid)) return false;
                }
                if (n->children.size() == 2) {
                    if (op == "+")  { code_.push_back({OP_ADD, 0}); return true; }
                    if (op == "-")  { code_.push_back({OP_SUB, 0}); return true; }
                    if (op == "*")  { code_.push_back({OP_MUL, 0}); return true; }
                    if (op == "/")  { code_.push_back({OP_DIV, 0}); return true; }
                    if (op == "quotient")  { code_.push_back({37 /* OP_NATIVE_CALL */, 38}); return true; }
                    if (op == "remainder") { code_.push_back({37 /* OP_NATIVE_CALL */, 37}); return true; }
                    if (op == "modulo") { code_.push_back({OP_MOD, 0}); return true; }
                    if (op == "=")  { code_.push_back({OP_EQ,  0}); return true; }
                    if (op == "<")  { code_.push_back({OP_LT,  0}); return true; }
                    if (op == ">")  { code_.push_back({OP_GT,  0}); return true; }
                    if (op == "<=") { code_.push_back({OP_LE,  0}); return true; }
                    if (op == ">=") { code_.push_back({OP_GE,  0}); return true; }
                }
                if (op == "not" && n->children.size() == 1) {
                    code_.push_back({OP_NOT, 0});
                    return true;
                }
                if (op == "display" && n->children.size() == 1) {
                    code_.push_back({OP_PRINT, 0});
                    return true;
                }
                /* ADR-0067 Phase 0: fail closed instead of discarding args and emitting void. */
                error_ = "HirLowerVM: unsupported call '" + op + "' (arity " +
                         std::to_string(n->children.size()) + ")";
                return false;
            }

            default:
                error_ = "HirLowerVM: unsupported HIR node kind (" +
                         std::to_string(static_cast<int>(n->kind)) + ")";
                return false;
        }
    }
};

}  // namespace

HirLowerVMResult HirLowerVM::lower_to_eskb(const HirModule& erased_mod,
                                           bool allow_unerased) const {
    HirLowerVMResult res{};
    if (!allow_unerased) {
        for (const HirNode& n : erased_mod.all_nodes()) {
            if (!n.erased) {
                res.error = "HirLowerVM requires erased HIR (run HirEraser first)";
                return res;
            }
        }
    }

    VMEmitter emitter(erased_mod);
    if (!emitter.emit()) {
        res.error = emitter.error();
        return res;
    }

    /* Serialize CONST section */
    std::vector<uint8_t> const_sec;
    push_leb_u64(const_sec, emitter.consts().size());
    for (const ConstEntry& c : emitter.consts()) {
        const_sec.push_back(c.tag);
        if (c.tag == ESKB_CONST_INT64) {
            uint64_t bits = 0;
            std::memcpy(&bits, &c.iv, sizeof(bits));
            for (int b = 0; b < 8; ++b) const_sec.push_back(static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu));
        } else if (c.tag == ESKB_CONST_F64) {
            uint64_t bits = 0;
            std::memcpy(&bits, &c.fv, sizeof(bits));
            for (int b = 0; b < 8; ++b) const_sec.push_back(static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu));
        } else if (c.tag == ESKB_CONST_STRING) {
            push_leb_u64(const_sec, c.sv.size());
            const_sec.insert(const_sec.end(), c.sv.begin(), c.sv.end());
        }
    }

    /* Serialize CODE section in production ESKB format (eskb_reader.c):
     *   n_functions (LEB)
     *   for each function:
     *     name_len (LEB) + name bytes
     *     n_params (u8 for ESKB_VERSION=2)
     *     n_locals (LEB)
     *     n_upvalues (LEB)
     *     code_len (LEB)
     *     instructions[code_len]: opcode (u8) + zigzag(operand) (LEB) */
    std::vector<uint8_t> code_sec;
    push_leb_u64(code_sec, 1u); /* 1 entry function: __main__ */
    static constexpr const char kMainName[] = "__main__";
    const size_t main_len = sizeof(kMainName) - 1u;
    push_leb_u64(code_sec, main_len);
    code_sec.insert(code_sec.end(), kMainName, kMainName + main_len);
    code_sec.push_back(0u); /* n_params = 0 */
    push_leb_u64(code_sec, static_cast<uint64_t>(emitter.local_count()));
    push_leb_u64(code_sec, 0u); /* n_upvalues = 0 */
    push_leb_u64(code_sec, emitter.code().size());
    for (const Instr& ins : emitter.code()) {
        code_sec.push_back(ins.op);
        push_leb_u64(code_sec, zigzag_i32(ins.operand));
    }

    /* Assemble 16-byte ESKB v2 header + 2-section body */
    std::vector<uint8_t> out(16u, 0u);
    push_leb_u64(out, 2u);
    out.push_back(ESKB_SECTION_CONST);
    push_leb_u64(out, const_sec.size());
    out.push_back(ESKB_SECTION_CODE);
    push_leb_u64(out, code_sec.size());
    out.insert(out.end(), const_sec.begin(), const_sec.end());
    out.insert(out.end(), code_sec.begin(), code_sec.end());

    const uint32_t crc = crc32_ieee(out.data() + 16u, out.size() - 16u);
    uint32_t flags = ESKB_FLAG_LITTLE_ENDIAN;
#if ESHKOL_MEMORY_ABI_V2_ENABLED
    flags |= ESKB_FLAG_OBJECT_ABI_V2;
#endif
    put_u32_le(out.data() + 0u, ESKB_MAGIC);
    put_u32_le(out.data() + 4u, ESKB_VERSION);
    put_u32_le(out.data() + 8u, flags);
    put_u32_le(out.data() + 12u, crc);

    res.ok = true;
    res.eskb_bytes = std::move(out);
    res.crc32 = crc;
    res.constant_count = emitter.consts().size();
    res.instruction_count = emitter.code().size();
    return res;
}

}  // namespace eshkol::hir
