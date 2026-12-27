/*
 * hir_lower_llvm.cpp — Direct Erased-HIR -> LLVM 21 IR lowerer (ADR-0004).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir_lower_llvm.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <unordered_map>
#include <unordered_set>

namespace eshkol::hir {

namespace {

class LLVMEmitter {
public:
    LLVMEmitter(const HirModule& mod, llvm::LLVMContext& ctx, llvm::Module& lmod)
        : mod_(mod), ctx_(ctx), lmod_(lmod), builder_(ctx) {
        i64_ty_ = llvm::Type::getInt64Ty(ctx_);
        f64_ty_ = llvm::Type::getDoubleTy(ctx_);
        i1_ty_ = llvm::Type::getInt1Ty(ctx_);
        ptr_ty_ = llvm::PointerType::getUnqual(ctx_);
    }

    llvm::Type* llvm_type_for(HirTypeId tid) const {
        const HirTypeTerm* t = mod_.types().get(tid);
        if (!t) return i64_ty_;
        switch (t->kind) {
            case HirTypeKind::Float64:
                return f64_ty_;
            case HirTypeKind::Bool:
                return i1_ty_;
            case HirTypeKind::Tensor:
            case HirTypeKind::TensorView:
            case HirTypeKind::Borrow:
                return ptr_ty_;
            default:
                return i64_ty_;
        }
    }

    bool is_pointer_hir_type(HirTypeId tid) const {
        const HirTypeTerm* t = mod_.types().get(tid);
        return t && (t->kind == HirTypeKind::Tensor ||
                     t->kind == HirTypeKind::TensorView ||
                     t->kind == HirTypeKind::Borrow);
    }

    void apply_param_attrs(llvm::Argument& arg, const HirBinding& pb) {
        if (!is_pointer_hir_type(pb.type)) return;
        const HirTypeTerm* pt = mod_.types().get(pb.type);
        const UsageMode eff = (pb.mode != UsageMode::Unrestricted)
                                  ? pb.mode
                                  : (pt ? pt->mode : UsageMode::Unrestricted);
        if (eff == UsageMode::Linear || eff == UsageMode::BorrowedMut) {
            arg.addAttr(llvm::Attribute::NoAlias);
            arg.addAttr(llvm::Attribute::NonNull);
            arg.addAttr(llvm::Attribute::getWithAlignment(ctx_, llvm::Align(16)));
        } else if (eff == UsageMode::BorrowedShared) {
            arg.addAttr(llvm::Attribute::ReadOnly);
        }
    }

    llvm::FunctionType* function_type_for_lambda(const HirNode* ln) const {
        std::vector<llvm::Type*> param_tys;
        param_tys.reserve(ln->bindings.size());
        for (const HirBinding& b : ln->bindings) {
            param_tys.push_back(llvm_type_for(b.type));
        }
        llvm::Type* ret_ty = i64_ty_;
        const HirTypeTerm* fn_ty = mod_.types().get(ln->type);
        if (fn_ty && fn_ty->kind == HirTypeKind::Function && !fn_ty->children.empty()) {
            ret_ty = llvm_type_for(fn_ty->children.back());
        }
        return llvm::FunctionType::get(ret_ty, param_tys, false);
    }

    bool emit_module(std::string* error_out) {
        /* Identify outer lexical places captured by nested lambdas so they can be
         * promoted to internal module globals (supporting both reads and set!). */
        std::unordered_set<PlaceId> top_bound;
        for (HirNodeId root : mod_.roots()) {
            collect_captured_places(root, top_bound, false);
        }

        /* Pre-declare all top-level function definitions so mutual recursion works. */
        for (HirNodeId root : mod_.roots()) {
            const HirNode* rn = mod_.node(root);
            if (!rn || rn->kind != HirKind::Define || rn->text.empty() || rn->children.empty()) continue;
            const HirNode* ln = mod_.node(rn->children[0]);
            if (!ln || ln->kind != HirKind::Lambda) continue;
            llvm::FunctionType* fty = function_type_for_lambda(ln);
            llvm::Function* lfn = llvm::Function::Create(
                fty, llvm::Function::InternalLinkage, rn->text, lmod_);
            user_funcs_[rn->text] = lfn;
        }

        llvm::FunctionType* main_ty = llvm::FunctionType::get(i64_ty_, false);
        llvm::Function* main_fn = llvm::Function::Create(
            main_ty, llvm::Function::ExternalLinkage, "eshkol_hir_main", lmod_);
        llvm::BasicBlock* entry = llvm::BasicBlock::Create(ctx_, "entry", main_fn);
        builder_.SetInsertPoint(entry);

        llvm::Value* last = llvm::ConstantInt::get(i64_ty_, 0);
        for (HirNodeId root : mod_.roots()) {
            llvm::Value* v = emit_node(root, main_fn);
            if (!v) {
                if (error_out) *error_out = error_;
                return false;
            }
            last = coerce_to_i64(v);
        }
        builder_.CreateRet(last);
        return true;
    }

private:
    const HirModule& mod_;
    llvm::LLVMContext& ctx_;
    llvm::Module& lmod_;
    llvm::IRBuilder<> builder_;
    llvm::Type* i64_ty_{nullptr};
    llvm::Type* f64_ty_{nullptr};
    llvm::Type* i1_ty_{nullptr};
    llvm::Type* ptr_ty_{nullptr};
    std::unordered_map<PlaceId, llvm::AllocaInst*> locals_;
    std::unordered_set<PlaceId> captured_places_;
    std::unordered_map<PlaceId, std::pair<llvm::GlobalVariable*, llvm::Type*>> captured_globals_;
    std::unordered_map<std::string, llvm::Function*> user_funcs_;
    llvm::Function* last_emitted_lambda_{nullptr};
    uint32_t lambda_counter_{0};
    std::string error_;

    void collect_captured_places(HirNodeId id,
                                 const std::unordered_set<PlaceId>& fn_bound,
                                 bool inside_lambda) {
        const HirNode* n = mod_.node(id);
        if (!n) return;
        if (n->kind == HirKind::Lambda) {
            std::unordered_set<PlaceId> inner_bound;
            for (const HirBinding& b : n->bindings) {
                inner_bound.insert(b.place);
            }
            for (HirNodeId ch : n->children) {
                collect_captured_places(ch, inner_bound, true);
            }
            return;
        }
        if (inside_lambda && (n->kind == HirKind::Var || n->kind == HirKind::Set)) {
            if (n->place != kInvalidPlace && !fn_bound.count(n->place)) {
                captured_places_.insert(n->place);
            }
        }
        if (n->kind == HirKind::Let) {
            for (const HirBinding& b : n->bindings) {
                if (b.init != kInvalidHirNode) {
                    collect_captured_places(b.init, fn_bound, inside_lambda);
                }
            }
            std::unordered_set<PlaceId> next_bound = fn_bound;
            for (const HirBinding& b : n->bindings) {
                next_bound.insert(b.place);
            }
            for (HirNodeId ch : n->children) {
                collect_captured_places(ch, next_bound, inside_lambda);
            }
            return;
        }
        for (HirNodeId ch : n->children) {
            collect_captured_places(ch, fn_bound, inside_lambda);
        }
    }

    llvm::GlobalVariable* get_or_create_captured_global(PlaceId place,
                                                        llvm::Type* ty,
                                                        const std::string& name) {
        auto it = captured_globals_.find(place);
        if (it != captured_globals_.end()) return it->second.first;
        auto* gv = new llvm::GlobalVariable(
            lmod_, ty, false, llvm::GlobalValue::InternalLinkage,
            llvm::Constant::getNullValue(ty), "hir_cap_" + name);
        captured_globals_[place] = {gv, ty};
        return gv;
    }

    llvm::Value* coerce_to_i64(llvm::Value* v) {
        if (!v) return llvm::ConstantInt::get(i64_ty_, 0);
        if (v->getType() == i64_ty_) return v;
        if (v->getType() == i1_ty_) return builder_.CreateZExt(v, i64_ty_);
        if (v->getType() == f64_ty_) return builder_.CreateBitCast(v, i64_ty_);
        return llvm::ConstantInt::get(i64_ty_, 0);
    }

    llvm::Value* coerce_to_bool(llvm::Value* v) {
        if (!v) return llvm::ConstantInt::getFalse(ctx_);
        /* Scheme truthiness (R7RS §6.3): only #f (i1 false) is false;
         * integers including 0, floats including 0.0, and pointers are truthy. */
        if (v->getType() == i1_ty_) return v;
        return llvm::ConstantInt::getTrue(ctx_);
    }

    llvm::AllocaInst* create_entry_alloca(llvm::Function* fn, llvm::Type* ty, const std::string& name) {
        llvm::IRBuilder<> tmp(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        return tmp.CreateAlloca(ty, nullptr, name);
    }

    llvm::Value* emit_node(HirNodeId id, llvm::Function* fn) {
        const HirNode* n = mod_.node(id);
        if (!n) {
            error_ = "invalid HIR node id";
            return nullptr;
        }

        switch (n->kind) {
            case HirKind::Unit:
            case HirKind::ProofTerm:
                return llvm::ConstantInt::get(i64_ty_, 0);

            case HirKind::LiteralInt:
                return llvm::ConstantInt::get(i64_ty_, static_cast<uint64_t>(n->int_val), true);

            case HirKind::LiteralFloat:
                return llvm::ConstantFP::get(f64_ty_, n->float_val);

            case HirKind::LiteralBool:
                return llvm::ConstantInt::get(i1_ty_, n->bool_val ? 1 : 0);

            case HirKind::LiteralString:
            case HirKind::LiteralSymbol: {
                llvm::Value* str = builder_.CreateGlobalString(n->text, "hir_str");
                return builder_.CreatePtrToInt(str, i64_ty_);
            }

            case HirKind::Var: {
                auto it = locals_.find(n->place);
                if (it != locals_.end()) {
                    return builder_.CreateLoad(it->second->getAllocatedType(), it->second, n->text);
                }
                auto git = captured_globals_.find(n->place);
                if (git != captured_globals_.end()) {
                    return builder_.CreateLoad(git->second.second, git->second.first, n->text);
                }
                return llvm::ConstantInt::get(i64_ty_, 0);
            }

            case HirKind::Lambda: {
                const std::string fname = n->text.empty()
                                              ? ("hir_lambda_" + std::to_string(lambda_counter_++))
                                              : n->text;
                llvm::Function* lfn = nullptr;
                if (!n->text.empty()) {
                    auto existing = user_funcs_.find(n->text);
                    if (existing != user_funcs_.end() && existing->second && existing->second->empty()) {
                        lfn = existing->second;
                    }
                }
                if (!lfn) {
                    llvm::FunctionType* fty = function_type_for_lambda(n);
                    lfn = llvm::Function::Create(
                        fty, llvm::Function::InternalLinkage, fname, lmod_);
                    if (!n->text.empty()) {
                        user_funcs_[n->text] = lfn;
                    }
                }
                llvm::BasicBlock* saved_bb = builder_.GetInsertBlock();
                auto saved_pt = builder_.GetInsertPoint();
                auto saved_locals = locals_;

                llvm::BasicBlock* fentry = llvm::BasicBlock::Create(ctx_, "entry", lfn);
                builder_.SetInsertPoint(fentry);
                size_t idx = 0;
                for (llvm::Argument& arg : lfn->args()) {
                    const HirBinding& pb = n->bindings[idx++];
                    arg.setName(pb.name);
                    apply_param_attrs(arg, pb);
                    llvm::AllocaInst* slot = create_entry_alloca(lfn, arg.getType(), pb.name);
                    builder_.CreateStore(&arg, slot);
                    locals_[pb.place] = slot;
                }
                llvm::Type* ret_ty = lfn->getReturnType();
                llvm::Value* ret_val = llvm::Constant::getNullValue(ret_ty);
                for (size_t i = 0; i < n->children.size(); ++i) {
                    const HirNode* ch = mod_.node(n->children[i]);
                    llvm::Value* v = emit_node(n->children[i], lfn);
                    if (!v) return nullptr;
                    if (i == 0 || (ch && ch->kind != HirKind::Drop && ch->kind != HirKind::Close)) {
                        ret_val = v;
                    }
                }
                if (ret_val->getType() == ret_ty) {
                    builder_.CreateRet(ret_val);
                } else if (ret_ty == f64_ty_ && ret_val->getType() == i64_ty_) {
                    builder_.CreateRet(builder_.CreateSIToFP(ret_val, f64_ty_));
                } else if (ret_ty == i1_ty_) {
                    builder_.CreateRet(coerce_to_bool(ret_val));
                } else {
                    builder_.CreateRet(coerce_to_i64(ret_val));
                }

                locals_ = std::move(saved_locals);
                if (saved_bb) builder_.SetInsertPoint(saved_bb, saved_pt);
                last_emitted_lambda_ = lfn;
                return builder_.CreatePtrToInt(lfn, i64_ty_);
            }

            case HirKind::Define: {
                if (!n->children.empty()) {
                    const HirNode* init_n = mod_.node(n->children[0]);
                    if (init_n && init_n->kind == HirKind::Lambda) {
                        llvm::Value* fn_val = emit_node(n->children[0], fn);
                        if (!fn_val) return nullptr;
                        if (llvm::Function* lf = lmod_.getFunction(n->text)) {
                            user_funcs_[n->text] = lf;
                        }
                        return llvm::ConstantInt::get(i64_ty_, 0);
                    }
                }
                llvm::Value* init = n->children.empty()
                                        ? llvm::ConstantInt::get(i64_ty_, 0)
                                        : emit_node(n->children[0], fn);
                if (!init) return nullptr;
                if (captured_places_.count(n->place)) {
                    llvm::GlobalVariable* gv = get_or_create_captured_global(n->place, init->getType(), n->text);
                    builder_.CreateStore(init, gv);
                } else {
                    llvm::AllocaInst* slot = create_entry_alloca(fn, init->getType(), n->text);
                    builder_.CreateStore(init, slot);
                    locals_[n->place] = slot;
                }
                return llvm::ConstantInt::get(i64_ty_, 0);
            }

            case HirKind::Set: {
                llvm::Value* val = n->children.empty()
                                       ? llvm::ConstantInt::get(i64_ty_, 0)
                                       : emit_node(n->children[0], fn);
                if (!val) return nullptr;
                auto it = locals_.find(n->place);
                if (it != locals_.end() && it->second->getAllocatedType() == val->getType()) {
                    builder_.CreateStore(val, it->second);
                } else {
                    auto git = captured_globals_.find(n->place);
                    if (git != captured_globals_.end() && git->second.second == val->getType()) {
                        builder_.CreateStore(val, git->second.first);
                    }
                }
                return llvm::ConstantInt::get(i64_ty_, 0);
            }

            case HirKind::Let: {
                for (const HirBinding& b : n->bindings) {
                    const HirNode* init_n = mod_.node(b.init);
                    last_emitted_lambda_ = nullptr;
                    llvm::Value* init = emit_node(b.init, fn);
                    if (!init) return nullptr;
                    if (init_n && init_n->kind == HirKind::Lambda && last_emitted_lambda_ && !b.name.empty()) {
                        user_funcs_[b.name] = last_emitted_lambda_;
                    }
                    if (captured_places_.count(b.place)) {
                        llvm::GlobalVariable* gv = get_or_create_captured_global(b.place, init->getType(), b.name);
                        builder_.CreateStore(init, gv);
                    } else {
                        llvm::AllocaInst* slot = create_entry_alloca(fn, init->getType(), b.name);
                        builder_.CreateStore(init, slot);
                        locals_[b.place] = slot;
                    }
                }
                llvm::Value* res = llvm::ConstantInt::get(i64_ty_, 0);
                for (size_t i = 0; i < n->children.size(); ++i) {
                    const HirNode* ch = mod_.node(n->children[i]);
                    llvm::Value* v = emit_node(n->children[i], fn);
                    if (!v) return nullptr;
                    /* Cleanup Drop/Close nodes run after body without clobbering return value */
                    if (i == 0 || (ch && ch->kind != HirKind::Drop && ch->kind != HirKind::Close)) {
                        res = v;
                    }
                }
                return res;
            }

            case HirKind::If: {
                if (n->children.size() != 3) {
                    error_ = "HirKind::If expects 3 children";
                    return nullptr;
                }
                llvm::Value* cond = coerce_to_bool(emit_node(n->children[0], fn));
                llvm::BasicBlock* then_bb = llvm::BasicBlock::Create(ctx_, "hir.then", fn);
                llvm::BasicBlock* else_bb = llvm::BasicBlock::Create(ctx_, "hir.else", fn);
                llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_, "hir.merge", fn);
                builder_.CreateCondBr(cond, then_bb, else_bb);

                builder_.SetInsertPoint(then_bb);
                llvm::Value* raw_tv = emit_node(n->children[1], fn);
                if (!raw_tv) return nullptr;
                llvm::BasicBlock* then_end = builder_.GetInsertBlock();

                builder_.SetInsertPoint(else_bb);
                llvm::Value* raw_ev = emit_node(n->children[2], fn);
                if (!raw_ev) return nullptr;
                llvm::BasicBlock* else_end = builder_.GetInsertBlock();

                llvm::Type* phi_ty = i64_ty_;
                llvm::Value* tv = raw_tv;
                llvm::Value* ev = raw_ev;
                if (raw_tv->getType() == i1_ty_ && raw_ev->getType() == i1_ty_) {
                    phi_ty = i1_ty_;
                } else if (raw_tv->getType() == f64_ty_ && raw_ev->getType() == f64_ty_) {
                    phi_ty = f64_ty_;
                } else {
                    builder_.SetInsertPoint(then_end);
                    tv = coerce_to_i64(raw_tv);
                    builder_.SetInsertPoint(else_end);
                    ev = coerce_to_i64(raw_ev);
                }
                builder_.SetInsertPoint(then_end);
                builder_.CreateBr(merge_bb);
                builder_.SetInsertPoint(else_end);
                builder_.CreateBr(merge_bb);

                builder_.SetInsertPoint(merge_bb);
                llvm::PHINode* phi = builder_.CreatePHI(phi_ty, 2, "hir.ifval");
                phi->addIncoming(tv, then_end);
                phi->addIncoming(ev, else_end);
                return phi;
            }

            case HirKind::Seq:
            case HirKind::Region: {
                llvm::Value* last = llvm::ConstantInt::get(i64_ty_, 0);
                for (HirNodeId ch_id : n->children) {
                    const HirNode* ch = mod_.node(ch_id);
                    llvm::Value* v = emit_node(ch_id, fn);
                    if (!v) return nullptr;
                    if (ch && ch->kind != HirKind::Drop && ch->kind != HirKind::Close) {
                        last = v;
                    }
                }
                return last;
            }

            case HirKind::Owned:
            case HirKind::Move:
            case HirKind::Promote:
            case HirKind::Cast:
            case HirKind::RefinementGuard:
            case HirKind::ShiftUp:
            case HirKind::ShiftDown:
            case HirKind::Transport: {
                if (n->children.empty()) return llvm::ConstantInt::get(i64_ty_, 0);
                return emit_node(n->children[0], fn);
            }

            case HirKind::CoWeaken:
                return llvm::ConstantFP::get(f64_ty_, 0.0);

            case HirKind::TensorOp: {
                if (n->text == "tensor-fma" && n->children.size() == 3) {
                    llvm::Value* a = emit_node(n->children[0], fn);
                    llvm::Value* b = emit_node(n->children[1], fn);
                    llvm::Value* c = emit_node(n->children[2], fn);
                    if (!a || !b || !c) return nullptr;
                    if (a->getType() == f64_ty_ && b->getType() == f64_ty_ && c->getType() == f64_ty_) {
                        llvm::Value* prod = builder_.CreateFMul(a, b, "hir.fma.mul");
                        return builder_.CreateFAdd(prod, c, "hir.fma.add");
                    }
                    return builder_.CreateAdd(builder_.CreateMul(coerce_to_i64(a), coerce_to_i64(b)),
                                              coerce_to_i64(c), "hir.fma.i");
                }
                return llvm::ConstantInt::get(i64_ty_, 0);
            }

            case HirKind::Borrow: {
                if (n->children.size() >= 2) return emit_node(n->children[1], fn);
                if (!n->children.empty()) return emit_node(n->children[0], fn);
                return llvm::ConstantInt::get(i64_ty_, 0);
            }

            case HirKind::Drop:
            case HirKind::Close:
                /* Deterministic resource release hook (zero-cost for scalar values) */
                return llvm::ConstantInt::get(i64_ty_, 0);

            case HirKind::Call: {
                std::vector<llvm::Value*> args;
                args.reserve(n->children.size());
                for (HirNodeId cid : n->children) {
                    llvm::Value* av = emit_node(cid, fn);
                    if (!av) return nullptr;
                    args.push_back(av);
                }
                const std::string& op = n->text;
                if (op == "-" && args.size() == 1) {
                    if (args[0]->getType() == f64_ty_) {
                        return builder_.CreateFNeg(args[0], "hir.fneg");
                    }
                    return builder_.CreateSub(llvm::ConstantInt::get(i64_ty_, 0),
                                              coerce_to_i64(args[0]), "hir.neg");
                }
                if (args.size() >= 2 && (op == "+" || op == "-" || op == "*")) {
                    bool is_fp = false;
                    for (llvm::Value* a : args) {
                        if (a->getType() == f64_ty_) { is_fp = true; break; }
                    }
                    if (is_fp) {
                        auto to_f = [&](llvm::Value* v) {
                            return v->getType() == f64_ty_ ? v : builder_.CreateSIToFP(coerce_to_i64(v), f64_ty_);
                        };
                        llvm::Value* acc = to_f(args[0]);
                        for (size_t i = 1; i < args.size(); ++i) {
                            llvm::Value* rhs = to_f(args[i]);
                            if (op == "+") acc = builder_.CreateFAdd(acc, rhs, "hir.fadd");
                            else if (op == "-") acc = builder_.CreateFSub(acc, rhs, "hir.fsub");
                            else acc = builder_.CreateFMul(acc, rhs, "hir.fmul");
                        }
                        return acc;
                    }
                    llvm::Value* acc = coerce_to_i64(args[0]);
                    for (size_t i = 1; i < args.size(); ++i) {
                        llvm::Value* rhs = coerce_to_i64(args[i]);
                        if (op == "+") acc = builder_.CreateAdd(acc, rhs, "hir.add");
                        else if (op == "-") acc = builder_.CreateSub(acc, rhs, "hir.sub");
                        else acc = builder_.CreateMul(acc, rhs, "hir.mul");
                    }
                    return acc;
                }
                if (args.size() == 2) {
                    const bool is_fp = (args[0]->getType() == f64_ty_ || args[1]->getType() == f64_ty_);
                    if (is_fp) {
                        llvm::Value* a = (args[0]->getType() == f64_ty_) ? args[0] : builder_.CreateSIToFP(coerce_to_i64(args[0]), f64_ty_);
                        llvm::Value* b = (args[1]->getType() == f64_ty_) ? args[1] : builder_.CreateSIToFP(coerce_to_i64(args[1]), f64_ty_);
                        if (op == "+") return builder_.CreateFAdd(a, b, "hir.fadd");
                        if (op == "-") return builder_.CreateFSub(a, b, "hir.fsub");
                        if (op == "*") return builder_.CreateFMul(a, b, "hir.fmul");
                        if (op == "/") return builder_.CreateFDiv(a, b, "hir.fdiv");
                        if (op == "=") return builder_.CreateFCmpOEQ(a, b, "hir.feq");
                        if (op == "<") return builder_.CreateFCmpOLT(a, b, "hir.flt");
                        if (op == ">") return builder_.CreateFCmpOGT(a, b, "hir.fgt");
                        if (op == "<=") return builder_.CreateFCmpOLE(a, b, "hir.fle");
                        if (op == ">=") return builder_.CreateFCmpOGE(a, b, "hir.fge");
                    } else {
                        llvm::Value* a = coerce_to_i64(args[0]);
                        llvm::Value* b = coerce_to_i64(args[1]);
                        if (op == "+") return builder_.CreateAdd(a, b, "hir.add");
                        if (op == "-") return builder_.CreateSub(a, b, "hir.sub");
                        if (op == "*") return builder_.CreateMul(a, b, "hir.mul");
                        if (op == "/" || op == "quotient") return builder_.CreateSDiv(a, b, "hir.sdiv");
                        if (op == "remainder" || op == "modulo") return builder_.CreateSRem(a, b, "hir.srem");
                        if (op == "=") return builder_.CreateICmpEQ(a, b, "hir.eq");
                        if (op == "<") return builder_.CreateICmpSLT(a, b, "hir.lt");
                        if (op == ">") return builder_.CreateICmpSGT(a, b, "hir.gt");
                        if (op == "<=") return builder_.CreateICmpSLE(a, b, "hir.le");
                        if (op == ">=") return builder_.CreateICmpSGE(a, b, "hir.ge");
                    }
                }
                if (op == "not" && args.size() == 1) {
                    return builder_.CreateNot(coerce_to_bool(args[0]), "hir.not");
                }
                if (op == "abs" && args.size() == 1) {
                    llvm::Value* v = coerce_to_i64(args[0]);
                    llvm::Value* is_neg = builder_.CreateICmpSLT(v, llvm::ConstantInt::get(i64_ty_, 0), "hir.isneg");
                    llvm::Value* neg_v = builder_.CreateSub(llvm::ConstantInt::get(i64_ty_, 0), v, "hir.absneg");
                    return builder_.CreateSelect(is_neg, neg_v, v, "hir.abs");
                }
                /* Direct call to user-defined HIR function */
                auto ufit = user_funcs_.find(op);
                if (ufit != user_funcs_.end() && ufit->second->arg_size() == args.size()) {
                    std::vector<llvm::Value*> call_args;
                    call_args.reserve(args.size());
                    for (llvm::Value* a : args) call_args.push_back(coerce_to_i64(a));
                    return builder_.CreateCall(ufit->second, call_args, "hir.call");
                }
                /* ADR-0067 Phase 0: fail closed instead of fabricating a value. */
                error_ = "HirLowerLLVM: unsupported call '" + op + "' (arity " +
                         std::to_string(args.size()) + ")";
                return nullptr;
            }

            default:
                error_ = "HirLowerLLVM: unsupported HIR node kind (" +
                         std::to_string(static_cast<int>(n->kind)) + ")";
                return nullptr;
        }
    }
};

}  // namespace

std::unique_ptr<llvm::Module> HirLowerLLVM::lower_to_module(const HirModule& erased_mod,
                                                            llvm::LLVMContext& ctx,
                                                            const std::string& module_name,
                                                            std::string* error_out) const {
    auto lmod = std::make_unique<llvm::Module>(module_name, ctx);
    LLVMEmitter emitter(erased_mod, ctx, *lmod);
    if (!emitter.emit_module(error_out)) {
        return nullptr;
    }
    std::string verify_err;
    llvm::raw_string_ostream vos(verify_err);
    if (llvm::verifyModule(*lmod, &vos)) {
        if (error_out) *error_out = "LLVM verifyModule failed: " + verify_err;
        return nullptr;
    }
    return lmod;
}

HirLowerLLVMResult HirLowerLLVM::lower_to_ir(const HirModule& erased_mod,
                                             const std::string& module_name,
                                             bool allow_unerased) const {
    HirLowerLLVMResult out{};
    if (!allow_unerased) {
        for (const HirNode& n : erased_mod.all_nodes()) {
            if (!n.erased) {
                out.error = "HirLowerLLVM requires erased HIR (run HirEraser first)";
                return out;
            }
        }
    }
    llvm::LLVMContext ctx;
    std::string err;
    auto lmod = lower_to_module(erased_mod, ctx, module_name, &err);
    if (!lmod) {
        out.error = err;
        return out;
    }
    out.functions_emitted = lmod->size();
    for (const llvm::Function& f : *lmod) {
        for (const llvm::BasicBlock& bb : f) {
            out.instructions_emitted += bb.size();
        }
    }
    llvm::raw_string_ostream os(out.ir_text);
    lmod->print(os, nullptr);
    os.flush();
    out.ok = true;
    return out;
}

}  // namespace eshkol::hir

#else

namespace eshkol::hir {
HirLowerLLVMResult HirLowerLLVM::lower_to_ir(const HirModule&, const std::string&, bool) const {
    HirLowerLLVMResult out{};
    out.error = "LLVM backend not enabled in this build";
    return out;
}
}  // namespace eshkol::hir

#endif
