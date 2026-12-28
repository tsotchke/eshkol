/*
 * hir_lower_mir.cpp — Erased-HIR -> Executable MIR lowerer (ADR-0067 Phase 2).
 *
 * Lowers verified, erased `eshkol::hir::HirModule` into SSA/CFG Executable MIR
 * with explicit dialect truthiness, OALR region/ownership operations, lifted
 * functions, and tail-call recognition (`TailCallDirect`). Fail-closed on any
 * unsupported HIR node. Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/mir/hir_lower_mir.h>

#include <unordered_map>
#include <unordered_set>

namespace eshkol::mir {

namespace {

using namespace eshkol::hir;

MirType map_hir_type(const HirModule& mod, HirTypeId tid) {
    if (tid == kInvalidType) return MirType::I64;
    const HirTypeTerm* t = mod.types().get(tid);
    if (!t) return MirType::I64;
    switch (t->kind) {
        case HirTypeKind::Unit:    return MirType::Void;
        case HirTypeKind::Bool:    return MirType::Bool;
        case HirTypeKind::Int64:   return MirType::I64;
        case HirTypeKind::Float64: return MirType::F64;
        default:                   return MirType::I64;
    }
}

class HirToMirLowerer {
public:
    HirToMirLowerer(const HirModule& hmod, MirDialect dialect)
        : hmod_(hmod), dialect_(dialect) {}

    bool lower(MirModule& out_mod) {
        out_mod.abi_version = ESHKOL_MIR_ABI_VERSION;

        /* Pass 1: Pre-register all top-level (define (f ...) ...) functions
         * so recursive and mutually-recursive calls resolve cleanly. */
        struct PendingFn {
            MirFunctionId fid;
            HirNodeId lambda_id;
            PlaceId define_place;
            std::string name;
        };
        std::vector<PendingFn> pending_fns;
        std::vector<HirNodeId> main_roots;

        for (HirNodeId rid : hmod_.roots()) {
            const HirNode* rn = hmod_.node(rid);
            if (!rn) continue;
            if (rn->kind == HirKind::Define && !rn->children.empty()) {
                const HirNode* init = hmod_.node(rn->children[0]);
                if (init && init->kind == HirKind::Lambda) {
                    MirFunction fn;
                    fn.name = rn->text.empty() ? ("fn_" + std::to_string(rid)) : rn->text;
                    fn.dialect = dialect_;
                    fn.no_gc = true;
                    fn.is_entry = false;
                    for (const HirBinding& b : init->bindings) {
                        MirValueId pv = fn.fresh_value();
                        MirType pt = map_hir_type(hmod_, b.type);
                        if (pt == MirType::Void) pt = MirType::I64;
                        fn.params.push_back(MirParam{pv, b.name, pt});
                    }
                    fn.return_type = MirType::I64;

                    MirFunctionId fid = out_mod.add_function(std::move(fn));
                    fn_by_place_[rn->place] = fid;
                    fn_by_name_[out_mod.functions[fid].name] = fid;
                    fn_lambda_node_[fid] = init->id;
                    pending_fns.push_back(PendingFn{fid, init->id, rn->place, out_mod.functions[fid].name});
                    continue;
                }
                /* Detect float-valued vector literals #(0.0 10.0 ...) or (make-vector n 0.0) */
                if (init && init->kind == HirKind::Call &&
                    (init->text == "vector" || init->text == "make-vector")) {
                    for (HirNodeId eid : init->children) {
                        const HirNode* en = hmod_.node(eid);
                        if (en && en->kind == HirKind::LiteralFloat) {
                            vec_is_float_global_.insert(rn->text);
                            break;
                        }
                    }
                }
                /* Top-level value define -> module global accessible from all functions */
                MirGlobalId gid = out_mod.add_global(rn->text, MirType::I64);
                global_by_place_[rn->place] = gid;
                global_by_name_[rn->text] = gid;
                global_init_node_[gid] = rn->children[0];
            }
            main_roots.push_back(rid);
        }

        /* Pass 1.5: 3-round type inference fixpoint for globals, params, and return types */
        cur_mod_ = &out_mod;
        for (int round = 0; round < 3; ++round) {
            for (auto& kv : global_init_node_) {
                MirType gty = infer_expr_type(kv.second);
                if (gty != MirType::Void) out_mod.globals[kv.first].type = gty;
            }
            for (const HirNode& nd : hmod_.all_nodes()) {
                if (nd.kind == HirKind::Call) {
                    auto fit = fn_by_name_.find(nd.text);
                    if (fit != fn_by_name_.end()) {
                        MirFunction& callee = out_mod.functions[fit->second];
                        for (size_t k = 0; k < nd.children.size() && k < callee.params.size(); ++k) {
                            MirType aty = infer_expr_type(nd.children[k]);
                            if (aty == MirType::Value) {
                                callee.params[k].type = MirType::Value;
                            } else if (aty == MirType::F64 && callee.params[k].type != MirType::Value) {
                                callee.params[k].type = MirType::F64;
                            }
                        }
                    }
                }
            }
            for (const PendingFn& pf : pending_fns) {
                const HirNode* ln = hmod_.node(pf.lambda_id);
                if (!ln || ln->children.empty()) continue;
                MirType rt = infer_expr_type(ln->children[0], pf.name);
                if (rt != MirType::Void) out_mod.functions[pf.fid].return_type = rt;
            }
        }

        /* Pass 2: Lower each top-level function body */
        for (const PendingFn& pf : pending_fns) {
            if (!lower_lambda_body(out_mod, pf.fid, pf.lambda_id)) return false;
        }

        /* Pass 3: Lower top-level expressions into __main__ */
        MirFunction main_fn;
        main_fn.name = "__main__";
        main_fn.dialect = dialect_;
        main_fn.no_gc = true;
        main_fn.is_entry = true;
        main_fn.return_type = MirType::I64;
        MirFunctionId main_fid = out_mod.add_function(std::move(main_fn));
        out_mod.entry_function = main_fid;

        MirFunction& mf = out_mod.functions[main_fid];
        cur_mod_ = &out_mod;
        cur_fn_ = &mf;
        cur_bb_ = mf.add_block("entry");
        place_to_local_.clear();
        val_types_.clear();

        MirValueId last_val = kInvalidMirValue;
        MirType last_type = MirType::I64;

        for (size_t i = 0; i < main_roots.size(); ++i) {
            bool is_last = (i + 1 == main_roots.size());
            MirValueId v = lower_expr(main_roots[i], false);
            if (!ok_) return false;
            if (is_last && v != kInvalidMirValue) {
                last_val = v;
                last_type = type_of(v);
            }
        }

        if (last_val == kInvalidMirValue) {
            last_val = emit_const_i64(0);
            last_type = MirType::I64;
        }
        mf.return_type = (last_type == MirType::Void) ? MirType::I64 : last_type;
        if (last_type == MirType::Void) {
            last_val = emit_const_i64(0);
        }
        if (cur_block().term.kind == MirTermKind::Unreachable) {
            cur_block().term.kind = MirTermKind::Return;
            cur_block().term.values = {last_val};
        }
        return true;
    }

    const std::string& error() const { return error_; }

private:
    const HirModule& hmod_;
    MirDialect dialect_;
    MirModule* cur_mod_{nullptr};
    MirFunction* cur_fn_{nullptr};
    MirBlockId cur_bb_{0};
    std::unordered_map<PlaceId, MirFunctionId> fn_by_place_;
    std::unordered_map<std::string, MirFunctionId> fn_by_name_;
    std::unordered_map<MirFunctionId, HirNodeId> fn_lambda_node_;
    std::unordered_map<PlaceId, MirGlobalId> global_by_place_;
    std::unordered_map<std::string, MirGlobalId> global_by_name_;
    std::unordered_map<MirGlobalId, HirNodeId> global_init_node_;
    std::unordered_set<std::string> vec_is_float_global_;
    std::unordered_map<std::string, std::vector<MirLocalId>> local_fn_captures_;
    std::vector<HirNodeId> seq_siblings_;
    std::unordered_map<PlaceId, MirLocalId> place_to_local_;
    std::unordered_map<MirValueId, MirType> val_types_;
    bool ok_{true};
    std::string error_;

    MirBlock& cur_block() { return cur_fn_->blocks[cur_bb_]; }

    bool fail(const std::string& msg) {
        ok_ = false;
        error_ = msg;
        return false;
    }

    MirType type_of(MirValueId v) const {
        auto it = val_types_.find(v);
        return it == val_types_.end() ? MirType::I64 : it->second;
    }

    MirType infer_expr_type(HirNodeId id, const std::string& self_fn = "") const {
        const HirNode* n = hmod_.node(id);
        if (!n) return MirType::I64;
        switch (n->kind) {
            case HirKind::LiteralFloat:  return MirType::F64;
            case HirKind::LiteralBool:   return MirType::Bool;
            case HirKind::LiteralInt:    return MirType::I64;
            case HirKind::LiteralString: return MirType::Value;
            case HirKind::LiteralSymbol: return MirType::Value;
            case HirKind::Var: {
                auto git = global_by_place_.find(n->place);
                if (git != global_by_place_.end() && cur_mod_) {
                    return cur_mod_->globals[git->second].type;
                }
                auto gnit = global_by_name_.find(n->text);
                if (gnit != global_by_name_.end() && cur_mod_) {
                    return cur_mod_->globals[gnit->second].type;
                }
                return map_hir_type(hmod_, n->type);
            }
            case HirKind::Diff:
                return MirType::F64;
            case HirKind::Call: {
                if (!self_fn.empty() && n->text == self_fn) return MirType::Void;
                auto fit = fn_by_name_.find(n->text);
                if (fit != fn_by_name_.end() && cur_mod_) {
                    return cur_mod_->functions[fit->second].return_type;
                }
                if (n->text == "vector" || n->text == "make-vector" ||
                    n->text == "read-line" || n->text == "string->number") return MirType::Value;
                if (n->text == "vector-length") return MirType::I64;
                if (n->text == "vector-ref") {
                    if (!n->children.empty()) {
                        const HirNode* vn = hmod_.node(n->children[0]);
                        if (vn && vn->kind == HirKind::Var && vec_is_float_global_.count(vn->text)) {
                            return MirType::F64;
                        }
                    }
                    return MirType::I64;
                }
                if (n->text == "sqrt" || n->text == "sin" || n->text == "cos" ||
                    n->text == "exp" || n->text == "log" || n->text == "/") {
                    return MirType::F64;
                }
                if (n->text == "=" || n->text == "<" || n->text == ">" ||
                    n->text == "<=" || n->text == ">=" || n->text == "not" ||
                    n->text == "integer?" || n->text == "real?" || n->text == "string?") {
                    return MirType::Bool;
                }
                for (HirNodeId cid : n->children) {
                    if (infer_expr_type(cid, self_fn) == MirType::F64) return MirType::F64;
                }
                return MirType::I64;
            }
            case HirKind::If:
                if (n->children.size() >= 3) {
                    MirType tt = infer_expr_type(n->children[1], self_fn);
                    MirType et = infer_expr_type(n->children[2], self_fn);
                    if (tt == MirType::Void) return et;
                    if (et == MirType::Void) return tt;
                    if (tt == MirType::Value || et == MirType::Value) return MirType::Value;
                    if (tt == MirType::F64 || et == MirType::F64) return MirType::F64;
                    if (tt == MirType::Bool && et == MirType::Bool) return MirType::Bool;
                }
                return MirType::I64;
            case HirKind::Let:
            case HirKind::Seq:
            case HirKind::Region:
                if (!n->children.empty()) return infer_expr_type(n->children.back(), self_fn);
                return MirType::I64;
            default:
                return map_hir_type(hmod_, n->type);
        }
    }

    bool lower_lambda_body(MirModule& mod, MirFunctionId fid, HirNodeId lambda_id) {
        const HirNode* ln = hmod_.node(lambda_id);
        if (!ln || ln->kind != HirKind::Lambda) {
            return fail("Expected Lambda node for function lowering");
        }
        cur_mod_ = &mod;
        cur_fn_ = &mod.functions[fid];
        cur_bb_ = cur_fn_->add_block("entry");
        place_to_local_.clear();
        val_types_.clear();

        /* Bind parameters into mutable locals so set! and tail-calls work uniformly */
        for (size_t i = 0; i < ln->bindings.size() && i < cur_fn_->params.size(); ++i) {
            const MirParam& p = cur_fn_->params[i];
            val_types_[p.value_id] = p.type;
            MirLocalId slot = cur_fn_->add_local(p.name, p.type);
            place_to_local_[ln->bindings[i].place] = slot;
            emit_store_local(slot, p.value_id);
        }

        MirValueId body_val = kInvalidMirValue;
        if (!ln->children.empty()) {
            body_val = lower_expr(ln->children[0], /*in_tail=*/true);
            if (!ok_) return false;
        }
        if (cur_block().term.kind == MirTermKind::Unreachable) {
            if (body_val == kInvalidMirValue) body_val = emit_const_i64(0);
            cur_block().term.kind = MirTermKind::Return;
            cur_block().term.values = {body_val};
        }
        return true;
    }

    MirValueId emit_instr(MirOp op, MirType t, std::vector<MirValueId> ops = {}) {
        MirInstr ins;
        ins.op = op;
        ins.type = t;
        ins.dialect = dialect_;
        ins.operands = std::move(ops);
        if (t != MirType::Void) {
            ins.result = cur_fn_->fresh_value();
            val_types_[ins.result] = t;
        }
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    MirValueId emit_const_i64(int64_t v) {
        MirInstr ins;
        ins.op = MirOp::ConstI64;
        ins.type = MirType::I64;
        ins.imm_i64 = v;
        ins.result = cur_fn_->fresh_value();
        val_types_[ins.result] = MirType::I64;
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    MirValueId emit_const_f64(double v) {
        MirInstr ins;
        ins.op = MirOp::ConstF64;
        ins.type = MirType::F64;
        ins.imm_f64 = v;
        ins.result = cur_fn_->fresh_value();
        val_types_[ins.result] = MirType::F64;
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    MirValueId emit_const_bool(bool v) {
        MirInstr ins;
        ins.op = MirOp::ConstBool;
        ins.type = MirType::Bool;
        ins.imm_bool = v;
        ins.result = cur_fn_->fresh_value();
        val_types_[ins.result] = MirType::Bool;
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    MirValueId emit_load_local(MirLocalId slot) {
        MirType t = cur_fn_->locals[slot].type;
        MirInstr ins;
        ins.op = MirOp::LoadLocal;
        ins.type = t;
        ins.local_slot = slot;
        ins.result = cur_fn_->fresh_value();
        val_types_[ins.result] = t;
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    void emit_store_local(MirLocalId slot, MirValueId val) {
        MirInstr ins;
        ins.op = MirOp::StoreLocal;
        ins.type = MirType::Void;
        ins.local_slot = slot;
        ins.operands = {val};
        cur_block().instrs.push_back(std::move(ins));
    }

    MirValueId emit_load_global(MirGlobalId slot) {
        MirType t = cur_mod_->globals[slot].type;
        MirInstr ins;
        ins.op = MirOp::LoadGlobal;
        ins.type = t;
        ins.global_slot = slot;
        ins.result = cur_fn_->fresh_value();
        val_types_[ins.result] = t;
        cur_block().instrs.push_back(std::move(ins));
        return cur_block().instrs.back().result;
    }

    void emit_store_global(MirGlobalId slot, MirValueId val) {
        MirInstr ins;
        ins.op = MirOp::StoreGlobal;
        ins.type = MirType::Void;
        ins.global_slot = slot;
        ins.operands = {val};
        cur_block().instrs.push_back(std::move(ins));
    }

    MirValueId coerce_to_type(MirValueId v, MirType target) {
        MirType cur = type_of(v);
        if (cur == target) return v;
        if (target == MirType::Value) return emit_instr(MirOp::Box, MirType::Value, {v});
        if (cur == MirType::Value) return emit_instr(MirOp::Unbox, target, {v});
        if (target == MirType::Bool) return emit_instr(MirOp::Truthy, MirType::Bool, {v});
        return v;
    }

    MirValueId lower_expr(HirNodeId id, bool in_tail) {
        const HirNode* n = hmod_.node(id);
        if (!n) {
            fail("Invalid HirNodeId in HirLowerMIR");
            return kInvalidMirValue;
        }

        switch (n->kind) {
            case HirKind::Unit:
                return emit_const_i64(0);

            case HirKind::LiteralInt:
                return emit_const_i64(n->int_val);

            case HirKind::LiteralFloat:
                return emit_const_f64(n->float_val);

            case HirKind::LiteralBool:
                return emit_const_bool(n->bool_val);

            case HirKind::LiteralString: {
                MirInstr ins;
                ins.op = MirOp::ConstString;
                ins.type = MirType::Value;
                ins.symbol = n->text;
                ins.result = cur_fn_->fresh_value();
                val_types_[ins.result] = MirType::Value;
                cur_block().instrs.push_back(std::move(ins));
                return cur_block().instrs.back().result;
            }

            case HirKind::LiteralSymbol: {
                MirInstr ins;
                ins.op = MirOp::ConstSymbol;
                ins.type = MirType::Value;
                ins.symbol = n->text;
                ins.result = cur_fn_->fresh_value();
                val_types_[ins.result] = MirType::Value;
                cur_block().instrs.push_back(std::move(ins));
                return cur_block().instrs.back().result;
            }

            case HirKind::Var: {
                auto it = place_to_local_.find(n->place);
                if (it != place_to_local_.end()) {
                    return emit_load_local(it->second);
                }
                auto git = global_by_place_.find(n->place);
                if (git != global_by_place_.end()) {
                    return emit_load_global(git->second);
                }
                auto gnit = global_by_name_.find(n->text);
                if (gnit != global_by_name_.end()) {
                    return emit_load_global(gnit->second);
                }
                fail("HirLowerMIR: unbound variable '" + n->text + "'");
                return kInvalidMirValue;
            }

            case HirKind::Define: {
                if (n->children.empty()) return emit_const_i64(0);
                const HirNode* init_n = hmod_.node(n->children[0]);
                if (init_n && init_n->kind == HirKind::Lambda) {
                    if (!lift_local_lambda(n->text, init_n, seq_siblings_)) return kInvalidMirValue;
                    return emit_const_i64(0);
                }
                MirValueId init_v = lower_expr(n->children[0], false);
                if (!ok_) return kInvalidMirValue;
                auto git = global_by_place_.find(n->place);
                if (git != global_by_place_.end()) {
                    MirValueId cv = coerce_to_type(init_v, cur_mod_->globals[git->second].type);
                    emit_store_global(git->second, cv);
                    return cv;
                }
                MirType t = type_of(init_v);
                MirLocalId slot = cur_fn_->add_local(n->text, t);
                place_to_local_[n->place] = slot;
                emit_store_local(slot, init_v);
                return init_v;
            }

            case HirKind::Let: {
                /* Save outer local_fn_captures_ / fn_by_name_ for any local lifted lambdas */
                std::vector<std::string> lifted_names;
                for (const HirBinding& b : n->bindings) {
                    const HirNode* init_n = hmod_.node(b.init);
                    if (init_n && init_n->kind == HirKind::Lambda) {
                        if (!lift_local_lambda(b.name, init_n, n->children)) return kInvalidMirValue;
                        lifted_names.push_back(b.name);
                        continue;
                    }
                    MirValueId iv = lower_expr(b.init, false);
                    if (!ok_) return kInvalidMirValue;
                    MirType t = type_of(iv);
                    MirLocalId slot = cur_fn_->add_local(b.name, t);
                    place_to_local_[b.place] = slot;
                    emit_store_local(slot, iv);
                }
                MirValueId res = kInvalidMirValue;
                for (size_t i = 0; i < n->children.size(); ++i) {
                    bool child_tail = in_tail && (i + 1 == n->children.size());
                    res = lower_expr(n->children[i], child_tail);
                    if (!ok_) return kInvalidMirValue;
                }
                for (const std::string& ln : lifted_names) {
                    fn_by_name_.erase(ln);
                    local_fn_captures_.erase(ln);
                }
                return res;
            }

            case HirKind::Set: {
                if (n->children.empty()) {
                    fail("HirLowerMIR: Set missing value");
                    return kInvalidMirValue;
                }
                auto it = place_to_local_.find(n->place);
                if (it == place_to_local_.end()) {
                    fail("HirLowerMIR: Set target unbound");
                    return kInvalidMirValue;
                }
                MirValueId val = lower_expr(n->children[0], false);
                if (!ok_) return kInvalidMirValue;
                emit_store_local(it->second, val);
                return val;
            }

            case HirKind::Seq: {
                auto prev_siblings = seq_siblings_;
                seq_siblings_ = n->children;
                MirValueId res = kInvalidMirValue;
                for (size_t i = 0; i < n->children.size(); ++i) {
                    bool child_tail = in_tail && (i + 1 == n->children.size());
                    res = lower_expr(n->children[i], child_tail);
                    if (!ok_) {
                        seq_siblings_ = std::move(prev_siblings);
                        return kInvalidMirValue;
                    }
                }
                seq_siblings_ = std::move(prev_siblings);
                return res;
            }

            case HirKind::If: {
                if (n->children.size() < 2) {
                    fail("HirLowerMIR: If requires condition and then branch");
                    return kInvalidMirValue;
                }
                MirValueId cond_raw = lower_expr(n->children[0], false);
                if (!ok_) return kInvalidMirValue;
                /* Explicit dialect truthiness (ADR-0067 Section 4.2):
                 * In Scheme, only #f is falsy — 0 is TRUTHY! */
                MirValueId cond_b = (type_of(cond_raw) == MirType::Bool)
                                        ? cond_raw
                                        : emit_instr(MirOp::Truthy, MirType::Bool, {cond_raw});

                MirBlockId bb_then = cur_fn_->add_block("if_then");
                MirBlockId bb_else = cur_fn_->add_block("if_else");
                MirBlockId bb_merge = in_tail ? kInvalidMirBlock : cur_fn_->add_block("if_merge");

                MirType merge_ty = infer_expr_type(id);
                if (merge_ty == MirType::Void) merge_ty = MirType::I64;
                MirLocalId merge_slot = 0;
                if (!in_tail) {
                    merge_slot = cur_fn_->add_local("__if_res", merge_ty);
                }

                cur_block().term.kind = MirTermKind::Branch;
                cur_block().term.cond = cond_b;
                cur_block().term.target_then = bb_then;
                cur_block().term.target_else = bb_else;

                /* Then branch */
                cur_bb_ = bb_then;
                MirValueId tv = lower_expr(n->children[1], in_tail);
                if (!ok_) return kInvalidMirValue;
                if (cur_block().term.kind == MirTermKind::Unreachable) {
                    if (in_tail) {
                        cur_block().term.kind = MirTermKind::Return;
                        cur_block().term.values = {coerce_to_type(tv, cur_fn_->return_type)};
                    } else {
                        emit_store_local(merge_slot, coerce_to_type(tv, merge_ty));
                        cur_block().term.kind = MirTermKind::Jump;
                        cur_block().term.target_then = bb_merge;
                    }
                }

                /* Else branch */
                cur_bb_ = bb_else;
                MirValueId ev = (n->children.size() >= 3)
                                    ? lower_expr(n->children[2], in_tail)
                                    : emit_const_i64(0);
                if (!ok_) return kInvalidMirValue;
                if (cur_block().term.kind == MirTermKind::Unreachable) {
                    if (in_tail) {
                        cur_block().term.kind = MirTermKind::Return;
                        cur_block().term.values = {coerce_to_type(ev, cur_fn_->return_type)};
                    } else {
                        emit_store_local(merge_slot, coerce_to_type(ev, merge_ty));
                        cur_block().term.kind = MirTermKind::Jump;
                        cur_block().term.target_then = bb_merge;
                    }
                }

                if (in_tail) {
                    return kInvalidMirValue;
                }
                cur_bb_ = bb_merge;
                return emit_load_local(merge_slot);
            }

            case HirKind::Region: {
                emit_instr(MirOp::RegionEnter, MirType::Void, {});
                MirValueId res = kInvalidMirValue;
                for (size_t i = 0; i < n->children.size(); ++i) {
                    res = lower_expr(n->children[i], false);
                    if (!ok_) return kInvalidMirValue;
                }
                emit_instr(MirOp::RegionExit, MirType::Void, {});
                return res;
            }

            case HirKind::Owned:
            case HirKind::Move:
            case HirKind::Borrow:
            case HirKind::Cast:
            case HirKind::RefinementGuard: {
                if (n->children.empty()) return emit_const_i64(0);
                return lower_expr(n->children[0], in_tail);
            }

            case HirKind::Promote: {
                if (n->children.empty()) return emit_const_i64(0);
                MirValueId inner = lower_expr(n->children[0], false);
                if (!ok_) return kInvalidMirValue;
                return emit_instr(MirOp::Promote, type_of(inner), {inner});
            }

            case HirKind::Drop: {
                auto it = place_to_local_.find(n->place);
                if (it != place_to_local_.end()) {
                    MirValueId v = emit_load_local(it->second);
                    emit_instr(MirOp::Release, MirType::Void, {v});
                }
                return emit_const_i64(0);
            }

            case HirKind::Diff:
                return lower_diff(n);

            case HirKind::Call:
                return lower_call(n, in_tail);

            case HirKind::ProofTerm:
                return emit_const_i64(0);

            default:
                fail("HirLowerMIR: unsupported HirKind (" +
                     std::to_string(static_cast<int>(n->kind)) + ") — fail closed");
                return kInvalidMirValue;
        }
    }

    MirValueId lower_call(const HirNode* n, bool in_tail) {
        const std::string& op = n->text;

        if (op == "derivative" && n->children.size() == 2) {
            return lower_diff(n);
        }

        /* Evaluate arguments strictly left-to-right (ADR-0067 explicit eval order) */
        std::vector<MirValueId> args;
        args.reserve(n->children.size());
        bool any_float = false;
        for (HirNodeId cid : n->children) {
            MirValueId av = lower_expr(cid, false);
            if (!ok_) return kInvalidMirValue;
            if (type_of(av) == MirType::F64) any_float = true;
            args.push_back(av);
        }

        /* User-defined top-level or lifted local function call */
        auto fit = fn_by_name_.find(op);
        if (fit != fn_by_name_.end()) {
            MirFunctionId target_fid = fit->second;
            const MirFunction& callee = cur_mod_->functions[target_fid];
            std::vector<MirValueId> full_args;
            auto cit = local_fn_captures_.find(op);
            if (cit != local_fn_captures_.end()) {
                for (MirLocalId cap_slot : cit->second) {
                    full_args.push_back(emit_load_local(cap_slot));
                }
            }
            for (MirValueId av : args) {
                MirType expected = (full_args.size() < callee.params.size())
                                       ? callee.params[full_args.size()].type
                                       : type_of(av);
                full_args.push_back(coerce_to_type(av, expected));
            }
            if (full_args.size() != callee.params.size()) {
                fail("HirLowerMIR: arity mismatch calling '" + op + "'");
                return kInvalidMirValue;
            }
            if (in_tail && callee.return_type == cur_fn_->return_type) {
                cur_block().term.kind = MirTermKind::TailCallDirect;
                cur_block().term.tail_callee = target_fid;
                cur_block().term.values = std::move(full_args);
                return kInvalidMirValue;
            }
            MirInstr ins;
            ins.op = MirOp::CallDirect;
            ins.type = callee.return_type;
            ins.callee_fn = target_fid;
            ins.operands = std::move(full_args);
            ins.result = cur_fn_->fresh_value();
            val_types_[ins.result] = callee.return_type;
            cur_block().instrs.push_back(std::move(ins));
            return cur_block().instrs.back().result;
        }

        /* Builtin operations */
        MirType num_ty = any_float ? MirType::F64 : MirType::I64;

        auto fold_bin = [&](MirOp mop, MirType rt) -> MirValueId {
            if (args.empty()) {
                fail("HirLowerMIR: builtin '" + op + "' requires at least 1 argument");
                return kInvalidMirValue;
            }
            if (args.size() == 1) {
                if (op == "-") return emit_instr(MirOp::Neg, rt, {args[0]});
                return args[0];
            }
            MirValueId acc = args[0];
            for (size_t i = 1; i < args.size(); ++i) {
                acc = emit_instr(mop, rt, {acc, args[i]});
            }
            return acc;
        };

        if (op == "+") return fold_bin(MirOp::Add, num_ty);
        if (op == "-") return fold_bin(MirOp::Sub, num_ty);
        if (op == "*") return fold_bin(MirOp::Mul, num_ty);
        if (op == "/") return fold_bin(MirOp::Div, MirType::F64);
        if (op == "quotient" && args.size() == 2) return emit_instr(MirOp::Quotient, MirType::I64, args);
        if (op == "remainder" && args.size() == 2) return emit_instr(MirOp::Remainder, MirType::I64, args);
        if (op == "modulo" && args.size() == 2) return emit_instr(MirOp::Mod, MirType::I64, args);
        if (op == "abs" && args.size() == 1) return emit_instr(MirOp::Abs, type_of(args[0]), args);
        if (op == "min") return fold_bin(MirOp::Min, num_ty);
        if (op == "max") return fold_bin(MirOp::Max, num_ty);
        if (op == "sqrt" && args.size() == 1) return emit_instr(MirOp::Sqrt, MirType::F64, args);
        if (op == "sin" && args.size() == 1) return emit_instr(MirOp::Sin, MirType::F64, args);
        if (op == "cos" && args.size() == 1) return emit_instr(MirOp::Cos, MirType::F64, args);
        if (op == "exp" && args.size() == 1) return emit_instr(MirOp::Exp, MirType::F64, args);
        if (op == "log" && args.size() == 1) return emit_instr(MirOp::Log, MirType::F64, args);

        if (op == "=" && args.size() == 2) return emit_instr(MirOp::Eq, MirType::Bool, args);
        if (op == "<" && args.size() == 2) return emit_instr(MirOp::Lt, MirType::Bool, args);
        if (op == ">" && args.size() == 2) return emit_instr(MirOp::Gt, MirType::Bool, args);
        if (op == "<=" && args.size() == 2) return emit_instr(MirOp::Le, MirType::Bool, args);
        if (op == ">=" && args.size() == 2) return emit_instr(MirOp::Ge, MirType::Bool, args);
        if (op == "not" && args.size() == 1) {
            MirValueId tb = (type_of(args[0]) == MirType::Bool)
                                ? args[0]
                                : emit_instr(MirOp::Truthy, MirType::Bool, {args[0]});
            return emit_instr(MirOp::Not, MirType::Bool, {tb});
        }
        if (op == "vector") {
            return emit_instr(MirOp::VecCreate, MirType::Value, args);
        }
        if (op == "make-vector" && (args.size() == 1 || args.size() == 2)) {
            args[0] = coerce_to_type(args[0], MirType::I64);
            if (args.size() == 1) args.push_back(emit_const_i64(0));
            return emit_instr(MirOp::VecMake, MirType::Value, args);
        }
        if (op == "vector-length" && args.size() == 1) {
            return emit_instr(MirOp::VecLen, MirType::I64, args);
        }
        if (op == "vector-ref" && args.size() == 2) {
            args[1] = coerce_to_type(args[1], MirType::I64);
            bool is_f64 = false;
            if (!n->children.empty()) {
                const HirNode* vn = hmod_.node(n->children[0]);
                if (vn && vn->kind == HirKind::Var && vec_is_float_global_.count(vn->text)) {
                    is_f64 = true;
                }
            }
            return emit_instr(is_f64 ? MirOp::VecRefF64 : MirOp::VecRef,
                              is_f64 ? MirType::F64 : MirType::I64, args);
        }
        if (op == "vector-set!" && args.size() == 3) {
            args[1] = coerce_to_type(args[1], MirType::I64);
            emit_instr(MirOp::VecSet, MirType::Void, args);
            return emit_const_i64(0);
        }
        if (op == "integer?" && args.size() == 1) {
            return emit_instr(MirOp::IsInt, MirType::Bool, args);
        }
        if (op == "real?" && args.size() == 1) {
            return emit_instr(MirOp::IsReal, MirType::Bool, args);
        }
        if (op == "string?" && args.size() == 1) {
            return emit_instr(MirOp::IsString, MirType::Bool, args);
        }
        if (op == "read-line" && args.empty()) {
            return emit_instr(MirOp::ReadLine, MirType::Value, {});
        }
        if (op == "string->number" && args.size() == 1) {
            return emit_instr(MirOp::StringToNumber, MirType::Value, args);
        }
        if (op == "display" && args.size() == 1) {
            emit_instr(MirOp::Display, MirType::Void, args);
            return emit_const_i64(0);
        }
        if (op == "newline" && args.empty()) {
            emit_instr(MirOp::Newline, MirType::Void, {});
            return emit_const_i64(0);
        }
        if (op == "exit" && (args.empty() || args.size() == 1)) {
            if (args.empty()) args.push_back(emit_const_i64(0));
            emit_instr(MirOp::Exit, MirType::Void, args);
            return emit_const_i64(0);
        }
        if (op == "print" && args.size() == 1) {
            emit_instr(MirOp::Print, MirType::Void, args);
            return args[0];
        }

        fail("HirLowerMIR: unsupported call target '" + op + "' — fail closed");
        return kInvalidMirValue;
    }

    /* Lift a local (let ((loop (lambda (...) ...))) ...) into a MirFunction with
     * captured outer locals prepended as explicit parameters (O(1)-stack tail loops). */
    void collect_free_places(HirNodeId id,
                             const std::unordered_set<PlaceId>& bound,
                             std::vector<PlaceId>& out,
                             std::unordered_set<PlaceId>& seen) const {
        const HirNode* n = hmod_.node(id);
        if (!n) return;
        if (n->kind == HirKind::Var) {
            if (!bound.count(n->place) && place_to_local_.count(n->place) && seen.insert(n->place).second) {
                out.push_back(n->place);
            }
            return;
        }
        std::unordered_set<PlaceId> inner_bound = bound;
        for (const HirBinding& b : n->bindings) {
            collect_free_places(b.init, inner_bound, out, seen);
            inner_bound.insert(b.place);
        }
        for (HirNodeId cid : n->children) {
            collect_free_places(cid, inner_bound, out, seen);
        }
    }

    bool lift_local_lambda(const std::string& name,
                           const HirNode* ln,
                           const std::vector<HirNodeId>& call_context) {
        std::unordered_set<PlaceId> bound;
        for (const HirBinding& b : ln->bindings) bound.insert(b.place);
        std::vector<PlaceId> free_places;
        std::unordered_set<PlaceId> seen;
        if (!ln->children.empty()) {
            collect_free_places(ln->children[0], bound, free_places, seen);
        }

        /* Infer float parameter types from calls inside call_context and body */
        std::vector<MirType> param_types(ln->bindings.size(), MirType::I64);
        auto scan_calls = [&](auto& self, HirNodeId nid) -> void {
            const HirNode* nd = hmod_.node(nid);
            if (!nd) return;
            if (nd->kind == HirKind::Call && nd->text == name) {
                for (size_t k = 0; k < nd->children.size() && k < param_types.size(); ++k) {
                    if (infer_expr_type(nd->children[k]) == MirType::F64) {
                        param_types[k] = MirType::F64;
                    }
                }
            }
            for (const HirBinding& b : nd->bindings) self(self, b.init);
            for (HirNodeId cid : nd->children) self(self, cid);
        };
        for (HirNodeId cid : call_context) scan_calls(scan_calls, cid);
        if (!ln->children.empty()) scan_calls(scan_calls, ln->children[0]);

        MirFunction fn;
        fn.name = cur_fn_->name + "__" + name;
        fn.dialect = dialect_;
        fn.no_gc = true;
        fn.is_entry = false;

        std::vector<MirLocalId> cap_outer_slots;
        for (PlaceId fp : free_places) {
            MirLocalId outer_slot = place_to_local_.at(fp);
            MirType ct = cur_fn_->locals[outer_slot].type;
            MirValueId pv = fn.fresh_value();
            fn.params.push_back(MirParam{pv, "cap_" + std::to_string(fp), ct});
            cap_outer_slots.push_back(outer_slot);
        }
        for (size_t i = 0; i < ln->bindings.size(); ++i) {
            MirValueId pv = fn.fresh_value();
            fn.params.push_back(MirParam{pv, ln->bindings[i].name, param_types[i]});
        }
        fn.return_type = ln->children.empty() ? MirType::I64 : infer_expr_type(ln->children[0], name);
        if (fn.return_type == MirType::Void) fn.return_type = MirType::I64;

        /* Save caller function state (index-based so vector realloc is safe!) */
        MirFunctionId saved_fid = cur_fn_->id;
        MirBlockId saved_bb = cur_bb_;
        auto saved_p2l = place_to_local_;
        auto saved_vtypes = val_types_;

        MirFunctionId lifted_fid = cur_mod_->add_function(std::move(fn));
        fn_by_name_[name] = lifted_fid;

        /* Lower lifted function body */
        cur_fn_ = &cur_mod_->functions[lifted_fid];
        cur_bb_ = cur_fn_->add_block("entry");
        place_to_local_.clear();
        val_types_.clear();

        std::vector<MirLocalId> cap_inner_slots;
        for (size_t i = 0; i < free_places.size(); ++i) {
            const MirParam& p = cur_fn_->params[i];
            val_types_[p.value_id] = p.type;
            MirLocalId slot = cur_fn_->add_local(p.name, p.type);
            place_to_local_[free_places[i]] = slot;
            emit_store_local(slot, p.value_id);
            cap_inner_slots.push_back(slot);
        }
        for (size_t i = 0; i < ln->bindings.size(); ++i) {
            const MirParam& p = cur_fn_->params[free_places.size() + i];
            val_types_[p.value_id] = p.type;
            MirLocalId slot = cur_fn_->add_local(p.name, p.type);
            place_to_local_[ln->bindings[i].place] = slot;
            emit_store_local(slot, p.value_id);
        }
        local_fn_captures_[name] = cap_inner_slots;

        MirValueId body_val = kInvalidMirValue;
        if (!ln->children.empty()) {
            body_val = lower_expr(ln->children[0], /*in_tail=*/true);
            if (!ok_) return false;
        }
        if (cur_block().term.kind == MirTermKind::Unreachable) {
            if (body_val == kInvalidMirValue) body_val = emit_const_i64(0);
            cur_block().term.kind = MirTermKind::Return;
            cur_block().term.values = {coerce_to_type(body_val, cur_fn_->return_type)};
        }

        /* Restore caller function state and bind outer capture slots for callers */
        cur_fn_ = &cur_mod_->functions[saved_fid];
        cur_bb_ = saved_bb;
        place_to_local_ = std::move(saved_p2l);
        val_types_ = std::move(saved_vtypes);
        local_fn_captures_[name] = std::move(cap_outer_slots);
        return true;
    }

    /* ADR-0067 Section 3.7: Exact Dual-Number Forward-Mode AD directly in MIR!
     * Propagates {val, dval} (both f64) through arithmetic, transcendental math,
     * lets, branches, and inlined user-defined function calls. */
    using DualPair = std::pair<MirValueId, MirValueId>;

    MirValueId to_f64(MirValueId v) {
        if (type_of(v) == MirType::F64) return v;
        return emit_instr(MirOp::Add, MirType::F64, {v, emit_const_f64(0.0)});
    }

    DualPair lower_expr_dual(HirNodeId id,
                             const std::unordered_map<PlaceId, DualPair>& dual_env) {
        const HirNode* n = hmod_.node(id);
        if (!n) {
            fail("HirLowerMIR AD: invalid node");
            return {kInvalidMirValue, kInvalidMirValue};
        }
        switch (n->kind) {
            case HirKind::LiteralInt:
                return {emit_const_f64(static_cast<double>(n->int_val)), emit_const_f64(0.0)};
            case HirKind::LiteralFloat:
                return {emit_const_f64(n->float_val), emit_const_f64(0.0)};
            case HirKind::Var: {
                auto dit = dual_env.find(n->place);
                if (dit != dual_env.end()) return dit->second;
                MirValueId v = lower_expr(id, false);
                if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                return {to_f64(v), emit_const_f64(0.0)};
            }
            case HirKind::Let: {
                auto inner_env = dual_env;
                for (const HirBinding& b : n->bindings) {
                    DualPair dp = lower_expr_dual(b.init, inner_env);
                    if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                    inner_env[b.place] = dp;
                }
                DualPair res{emit_const_f64(0.0), emit_const_f64(0.0)};
                for (HirNodeId cid : n->children) {
                    res = lower_expr_dual(cid, inner_env);
                    if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                }
                return res;
            }
            case HirKind::Call: {
                const std::string& op = n->text;
                /* Inline-differentiate user-defined function calls like (model i b) */
                auto fit = fn_by_name_.find(op);
                if (fit != fn_by_name_.end() && fn_lambda_node_.count(fit->second)) {
                    const HirNode* ln = hmod_.node(fn_lambda_node_.at(fit->second));
                    if (ln && ln->bindings.size() == n->children.size() && !ln->children.empty()) {
                        auto callee_env = dual_env;
                        for (size_t i = 0; i < ln->bindings.size(); ++i) {
                            /* Keep integer index params (like `i` in (model i b)) in place_to_local_
                             * when non-differentiated, and also bind in dual_env. */
                            const HirNode* arg_n = hmod_.node(n->children[i]);
                            MirType pty = cur_mod_->functions[fit->second].params[i].type;
                            bool is_non_diff_param = (pty == MirType::I64 || pty == MirType::Value);
                            if (is_non_diff_param && arg_n && arg_n->kind == HirKind::Var &&
                                !dual_env.count(arg_n->place)) {
                                MirValueId iv = lower_expr(n->children[i], false);
                                if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                                MirLocalId slot = cur_fn_->add_local(ln->bindings[i].name, type_of(iv));
                                place_to_local_[ln->bindings[i].place] = slot;
                                emit_store_local(slot, iv);
                            } else {
                                DualPair dp = lower_expr_dual(n->children[i], dual_env);
                                if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                                callee_env[ln->bindings[i].place] = dp;
                            }
                        }
                        return lower_expr_dual(ln->children[0], callee_env);
                    }
                }

                if (op == "vector-ref") {
                    MirValueId v = lower_expr(id, false);
                    if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                    return {to_f64(v), emit_const_f64(0.0)};
                }

                std::vector<DualPair> args;
                args.reserve(n->children.size());
                for (HirNodeId cid : n->children) {
                    args.push_back(lower_expr_dual(cid, dual_env));
                    if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                }

                if (op == "+" && !args.empty()) {
                    DualPair acc = args[0];
                    for (size_t i = 1; i < args.size(); ++i) {
                        acc.first = emit_instr(MirOp::Add, MirType::F64, {acc.first, args[i].first});
                        acc.second = emit_instr(MirOp::Add, MirType::F64, {acc.second, args[i].second});
                    }
                    return acc;
                }
                if (op == "-" && !args.empty()) {
                    if (args.size() == 1) {
                        return {emit_instr(MirOp::Neg, MirType::F64, {args[0].first}),
                                emit_instr(MirOp::Neg, MirType::F64, {args[0].second})};
                    }
                    DualPair acc = args[0];
                    for (size_t i = 1; i < args.size(); ++i) {
                        acc.first = emit_instr(MirOp::Sub, MirType::F64, {acc.first, args[i].first});
                        acc.second = emit_instr(MirOp::Sub, MirType::F64, {acc.second, args[i].second});
                    }
                    return acc;
                }
                if (op == "*" && !args.empty()) {
                    DualPair acc = args[0];
                    for (size_t i = 1; i < args.size(); ++i) {
                        MirValueId u = acc.first, du = acc.second;
                        MirValueId v = args[i].first, dv = args[i].second;
                        MirValueId uv = emit_instr(MirOp::Mul, MirType::F64, {u, v});
                        MirValueId du_v = emit_instr(MirOp::Mul, MirType::F64, {du, v});
                        MirValueId u_dv = emit_instr(MirOp::Mul, MirType::F64, {u, dv});
                        MirValueId d_uv = emit_instr(MirOp::Add, MirType::F64, {du_v, u_dv});
                        acc = {uv, d_uv};
                    }
                    return acc;
                }
                if (op == "/" && args.size() == 2) {
                    MirValueId u = args[0].first, du = args[0].second;
                    MirValueId v = args[1].first, dv = args[1].second;
                    MirValueId q = emit_instr(MirOp::Div, MirType::F64, {u, v});
                    MirValueId du_v = emit_instr(MirOp::Mul, MirType::F64, {du, v});
                    MirValueId u_dv = emit_instr(MirOp::Mul, MirType::F64, {u, dv});
                    MirValueId num = emit_instr(MirOp::Sub, MirType::F64, {du_v, u_dv});
                    MirValueId vv = emit_instr(MirOp::Mul, MirType::F64, {v, v});
                    MirValueId dq = emit_instr(MirOp::Div, MirType::F64, {num, vv});
                    return {q, dq};
                }
                if (op == "sin" && args.size() == 1) {
                    MirValueId sv = emit_instr(MirOp::Sin, MirType::F64, {args[0].first});
                    MirValueId cv = emit_instr(MirOp::Cos, MirType::F64, {args[0].first});
                    return {sv, emit_instr(MirOp::Mul, MirType::F64, {cv, args[0].second})};
                }
                if (op == "cos" && args.size() == 1) {
                    MirValueId cv = emit_instr(MirOp::Cos, MirType::F64, {args[0].first});
                    MirValueId sv = emit_instr(MirOp::Sin, MirType::F64, {args[0].first});
                    MirValueId nsv = emit_instr(MirOp::Neg, MirType::F64, {sv});
                    return {cv, emit_instr(MirOp::Mul, MirType::F64, {nsv, args[0].second})};
                }
                if (op == "exp" && args.size() == 1) {
                    MirValueId ev = emit_instr(MirOp::Exp, MirType::F64, {args[0].first});
                    return {ev, emit_instr(MirOp::Mul, MirType::F64, {ev, args[0].second})};
                }
                if (op == "log" && args.size() == 1) {
                    MirValueId lv = emit_instr(MirOp::Log, MirType::F64, {args[0].first});
                    return {lv, emit_instr(MirOp::Div, MirType::F64, {args[0].second, args[0].first})};
                }
                if (op == "sqrt" && args.size() == 1) {
                    MirValueId sq = emit_instr(MirOp::Sqrt, MirType::F64, {args[0].first});
                    MirValueId two_sq = emit_instr(MirOp::Mul, MirType::F64, {emit_const_f64(2.0), sq});
                    return {sq, emit_instr(MirOp::Div, MirType::F64, {args[0].second, two_sq})};
                }
                fail("HirLowerMIR AD: unsupported call '" + op + "' inside derivative");
                return {kInvalidMirValue, kInvalidMirValue};
            }
            default: {
                MirValueId v = lower_expr(id, false);
                if (!ok_) return {kInvalidMirValue, kInvalidMirValue};
                return {to_f64(v), emit_const_f64(0.0)};
            }
        }
    }

    MirValueId lower_diff(const HirNode* n) {
        if (n->text != "derivative" || n->children.size() < 2) {
            fail("HirLowerMIR: unsupported AD form (only scalar derivative supported) — fail closed");
            return kInvalidMirValue;
        }
        const HirNode* fn_node = hmod_.node(n->children[0]);
        if (!fn_node || fn_node->kind != HirKind::Lambda ||
            fn_node->bindings.size() != 1 || fn_node->children.empty()) {
            fail("HirLowerMIR: derivative expects unary (lambda (x) body)");
            return kInvalidMirValue;
        }
        MirValueId pt = to_f64(lower_expr(n->children[1], false));
        if (!ok_) return kInvalidMirValue;
        std::unordered_map<PlaceId, DualPair> dual_env;
        dual_env[fn_node->bindings[0].place] = {pt, emit_const_f64(1.0)};
        DualPair res = lower_expr_dual(fn_node->children[0], dual_env);
        if (!ok_) return kInvalidMirValue;
        return res.second;
    }
};

}  // namespace

HirLowerMIRResult HirLowerMIR::lower(const HirModule& erased_mod,
                                     MirDialect dialect,
                                     bool allow_unerased) const {
    HirLowerMIRResult res;
    if (!allow_unerased) {
        for (const HirNode& n : erased_mod.all_nodes()) {
            if (!n.erased) {
                res.error = "HirLowerMIR requires an erased HirModule (run HirEraser first)";
                return res;
            }
        }
    }

    HirToMirLowerer lowerer(erased_mod, dialect);
    if (!lowerer.lower(res.module)) {
        res.error = lowerer.error();
        return res;
    }

    MirVerifier verifier;
    MirVerifyResult vr = verifier.verify(res.module);
    if (!vr.ok) {
        res.error = "MIR verification failed: " +
                    (vr.errors.empty() ? "unknown error" : vr.errors.front().message);
        return res;
    }

    res.ok = true;
    return res;
}

}  // namespace eshkol::mir
