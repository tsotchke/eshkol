//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Variadic/by-count builtin closure wrappers and user-shadowing helpers
// for EshkolLLVMCodeGen (extracted from llvm_codegen.cpp).
//

#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Function* EshkolLLVMCodeGen::getOrCreateVariadicIdentityWrapper(const std::string& wrapper_name) {
        Function* wrapper = module->getFunction(wrapper_name);
        if (wrapper) return wrapper;

        FunctionType* wrapper_type = FunctionType::get(
            tagged_value_type, {tagged_value_type}, false);
        wrapper = Function::Create(
            wrapper_type,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());

        IRBuilderBase::InsertPoint saved = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper);
        builder->SetInsertPoint(entry);
        builder->CreateRet(&*wrapper->arg_begin());
        builder->restoreIP(saved);
        return wrapper;
    }

Value* EshkolLLVMCodeGen::makeVariadicIdentityClosureValue(const std::string& wrapper_name) {
        return makeVariadicClosureValueFor(
            getOrCreateVariadicIdentityWrapper(wrapper_name));
    }

Value* EshkolLLVMCodeGen::makeVariadicClosureValueFor(Function* wrapper) {
        if (!wrapper) return nullptr;
        Value* func_ptr_int = builder->CreatePtrToInt(wrapper, intptr_type);
        Value* arena_ptr = getArenaPtr();

        // Packed info: 0 captures, 0 fixed params, variadic bit set (bit 63).
        // The allocator also reads this and writes the CLOSURE_FLAG_VARIADIC
        // byte at offset 34; both representations are consistent because the
        // closure dispatcher can choose either source. Keeping the high bit
        // set here is the belt-and-suspenders path used by existing user
        // variadics.
        uint64_t packed_info = (uint64_t)1 << 63;
        Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
        Value* sexpr_ptr = intPtrConst(0);
        // input_arity=0 (variadic accepts any), return=HEAP_PTR list.
        uint64_t return_type_info_val = CLOSURE_RETURN_UNKNOWN;
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
        Value* closure_ptr = builder->CreateCall(
            getArenaAllocateClosureWithHeaderFunc(),
            {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
             return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);
        return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

Function* EshkolLLVMCodeGen::getOrCreateBytevectorRestWrapper() {
        static const char* const name = "builtin_bytevector_rest_v1";
        FunctionType* ty = FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* fn = nullptr;
        if (llvm::NamedMDNode* ids = module->getNamedMetadata("eshkol.generated.functions")) {
            for (unsigned i = 0; i < ids->getNumOperands(); ++i) {
                llvm::MDNode* record = ids->getOperand(i);
                if (record->getNumOperands() != 2) continue;
                auto* function_id = llvm::dyn_cast<llvm::ValueAsMetadata>(record->getOperand(0));
                auto* kind_id = llvm::dyn_cast<llvm::MDString>(record->getOperand(1));
                auto* identified_fn = function_id
                    ? llvm::dyn_cast<Function>(function_id->getValue()) : nullptr;
                if (identified_fn && kind_id &&
                    kind_id->getString() == "bytevector-rest-v1") {
                    fn = identified_fn;
                    break;
                }
            }
        }
        if (fn) {
            if (fn->getFunctionType() != ty ||
                !fn->hasFnAttribute("eshkol.generated.bytevector-rest.v1")) {
                eshkol_error("bytevector generated wrapper identity collision");
                return nullptr;
            }
            return fn;
        }

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_function = current_function;
        DebugLoc old_debug_location = builder->getCurrentDebugLocation();
        fn = Function::Create(ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            name, module.get());
        fn->addFnAttr("eshkol.generated.bytevector-rest.v1");
        llvm::Metadata* id_fields[] = {llvm::ValueAsMetadata::get(fn),
            llvm::MDString::get(*context, "bytevector-rest-v1")};
        llvm::NamedMDNode* ids = module->getOrInsertNamedMetadata("eshkol.generated.functions");
        ids->addOperand(llvm::MDNode::get(*context, id_fields));

        current_function = fn;
        builder->SetCurrentDebugLocation(DebugLoc());
        BasicBlock* entry = BasicBlock::Create(*context, "entry", fn);
        BasicBlock* count_head = BasicBlock::Create(*context, "count_head", fn);
        BasicBlock* count_check = BasicBlock::Create(*context, "count_check", fn);
        BasicBlock* count_body = BasicBlock::Create(*context, "count_body", fn);
        BasicBlock* counted = BasicBlock::Create(*context, "counted", fn);
        BasicBlock* size_ok = BasicBlock::Create(*context, "size_ok", fn);
        BasicBlock* size_bad = BasicBlock::Create(*context, "size_bad", fn);
        BasicBlock* fill_head = BasicBlock::Create(*context, "fill_head", fn);
        BasicBlock* fill_body = BasicBlock::Create(*context, "fill_body", fn);
        BasicBlock* done = BasicBlock::Create(*context, "done", fn);
        Value* rest = &*fn->arg_begin();
        builder->SetInsertPoint(entry);
        builder->CreateBr(count_head);
        builder->SetInsertPoint(count_head);
        PHINode* node = builder->CreatePHI(tagged_value_type, 2, "rest_node");
        PHINode* length = builder->CreatePHI(int64_type, 2, "rest_length");
        node->addIncoming(rest, entry);
        length->addIncoming(ConstantInt::get(int64_type, 0), entry);
        Value* base = getBaseType(getTaggedValueType(node));
        Value* is_null = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
        builder->CreateCondBr(is_null, counted, count_check);
        builder->SetInsertPoint(count_check);
        Value* is_heap = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        BasicBlock* cons_check = BasicBlock::Create(*context, "cons_check", fn);
        BasicBlock* improper = BasicBlock::Create(*context, "improper", fn);
        builder->CreateCondBr(is_heap, cons_check, improper);
        builder->SetInsertPoint(improper);
        arith_->emitTypeError("bytevector: expected a proper rest list");
        builder->SetInsertPoint(cons_check);
        Value* is_cons = isHeapSubtype(node, HEAP_SUBTYPE_CONS);
        builder->CreateCondBr(is_cons, count_body, improper);
        builder->SetInsertPoint(count_body);
        Value* cons_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(node), builder->getPtrTy());
        Value* car_ptr = builder->CreatePointerCast(cons_ptr, PointerType::getUnqual(tagged_value_type));
        Value* car = builder->CreateLoad(tagged_value_type, car_ptr);
        (void)emitCheckedByte(car, "bytevector");
        Value* cdr_ptr = builder->CreateGEP(tagged_value_type, car_ptr, ConstantInt::get(int64_type, 1));
        Value* cdr = builder->CreateLoad(tagged_value_type, cdr_ptr);
        BasicBlock* count_latch = builder->GetInsertBlock();
        Value* next_len = builder->CreateAdd(length, ConstantInt::get(int64_type, 1));
        node->addIncoming(cdr, count_latch);
        length->addIncoming(next_len, count_latch);
        builder->CreateBr(count_head);

        builder->SetInsertPoint(counted);
        builder->CreateCondBr(
            builder->CreateICmpULE(length,
                ConstantInt::get(int64_type, UINT64_MAX - 8)), size_ok, size_bad);
        builder->SetInsertPoint(size_bad);
        arith_->emitTypeError("bytevector: argument list is too large");
        builder->SetInsertPoint(size_ok);
        Value* alloc_size = builder->CreateAdd(length, ConstantInt::get(int64_type, 8));
        Value* arena = getArenaPtr();
        Value* bv = builder->CreateCall(mem->getArenaAllocateWithHeader(),
            {arena, alloc_size, ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
             ConstantInt::get(int8_type, 0)});
        ctx_->emitConstructorAllocationCheck(bv);
        builder->CreateStore(length, bv);
        Value* data = builder->CreateGEP(int8_type, bv, ConstantInt::get(int64_type, 8));
        BasicBlock* fill_entry = builder->GetInsertBlock();
        builder->CreateBr(fill_head);
        builder->SetInsertPoint(fill_head);
        PHINode* fill_node = builder->CreatePHI(tagged_value_type, 2, "fill_node");
        PHINode* index = builder->CreatePHI(int64_type, 2, "fill_index");
        fill_node->addIncoming(rest, fill_entry);
        index->addIncoming(ConstantInt::get(int64_type, 0), fill_entry);
        builder->CreateCondBr(builder->CreateICmpUGE(index, length), done, fill_body);
        builder->SetInsertPoint(fill_body);
        Value* fill_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(fill_node), builder->getPtrTy());
        Value* fill_car = builder->CreateLoad(tagged_value_type,
            builder->CreatePointerCast(fill_ptr, PointerType::getUnqual(tagged_value_type)));
        Value* byte = emitCheckedByte(fill_car, "bytevector");
        Value* dest = builder->CreateGEP(int8_type, data, index);
        builder->CreateStore(byte, dest);
        Value* fill_cdr = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type,
                builder->CreatePointerCast(fill_ptr, PointerType::getUnqual(tagged_value_type)),
                ConstantInt::get(int64_type, 1)));
        BasicBlock* fill_latch = builder->GetInsertBlock();
        fill_node->addIncoming(fill_cdr, fill_latch);
        index->addIncoming(builder->CreateAdd(index, ConstantInt::get(int64_type, 1)), fill_latch);
        builder->CreateBr(fill_head);
        builder->SetInsertPoint(done);
        builder->CreateRet(packPtrToTaggedValue(bv, ESHKOL_VALUE_HEAP_PTR));
        current_function = old_function;
        builder->SetCurrentDebugLocation(old_debug_location);
        if (old_point.isSet()) builder->restoreIP(old_point);
        return fn;
    }

Value* EshkolLLVMCodeGen::makeByCountBuiltinClosureValue(const std::string& name,
                                          const InlineBuiltinSpec& spec) {
        const std::string wrapper_name =
            "builtin_" + inlineBuiltinSymbolSuffix(name) + "_bycount";
        if (Function* existing = module->getFunction(wrapper_name)) {
            return makeVariadicClosureValueFor(existing);
        }
        std::vector<Function*> by_arity(spec.max_arity + 1, nullptr);
        for (size_t k = spec.arity; k <= spec.max_arity; ++k) {
            by_arity[k] = createInlineBuiltinWrapper(name, k);
            if (!by_arity[k]) return nullptr;
        }
        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", wrap_fn));
        Value* cur = &*wrap_fn->arg_begin();
        cur->setName("rest");
        std::vector<Value*> args;
        auto is_null = [&](Value* v) {
            return builder->CreateICmpEQ(getBaseType(getTaggedValueType(v)),
                                         ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
        };
        BasicBlock* arity_error = BasicBlock::Create(*context, "bycount_arity_error", wrap_fn);
        for (size_t i = 0; i <= spec.max_arity; ++i) {
            BasicBlock* ends_here = BasicBlock::Create(*context, "bycount_ends", wrap_fn);
            BasicBlock* more = BasicBlock::Create(*context, "bycount_more", wrap_fn);
            builder->CreateCondBr(is_null(cur), ends_here, more);
            builder->SetInsertPoint(ends_here);
            if (i >= spec.arity && by_arity[i]) {
                builder->CreateRet(builder->CreateCall(by_arity[i], args));
            } else {
                builder->CreateBr(arity_error);
            }
            builder->SetInsertPoint(more);
            if (i == spec.max_arity) {
                builder->CreateBr(arity_error);
                break;
            }
            Value* cell = unpackInt64FromTaggedValue(cur);
            args.push_back(extractCarAsTaggedValue(cell));
            cur = extractCdrAsTaggedValue(cell);
        }
        builder->SetInsertPoint(arity_error);
        ctx_->emitRaise((name + ": wrong number of arguments (expected " +
                         std::to_string(spec.arity) + " to " +
                         std::to_string(spec.max_arity) + ")").c_str());
        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

Value* EshkolLLVMCodeGen::makeVariadicBuiltinClosureValue(const std::string& name,
                                           const InlineBuiltinSpec& spec) {
        // `error` is variadic in R7RS, but unlike the ordinary rest-list
        // builtins it raises rather than returning a value.  Its wrapper must
        // preserve every irritant; a fixed-arity first-class wrapper silently
        // discarded them.  Build the closure directly over the tagged rest
        // list and use the canonical exception runtime entry points.
        if (name == "error") {
            const std::string wrapper_name = "builtin_error_varargs";
            if (Function* existing = module->getFunction(wrapper_name))
                return makeVariadicClosureValueFor(existing);
            FunctionType* wrap_ty = FunctionType::get(tagged_value_type, {tagged_value_type}, false);
            Function* wrap_fn = Function::Create(wrap_ty,
#ifdef _WIN32
                                                  Function::InternalLinkage,
#else
                                                  Function::LinkOnceODRLinkage,
#endif
                                                  wrapper_name, module.get());
            IRBuilderBase::InsertPoint old_point = builder->saveIP();
            Function* old_current_function = current_function;
            current_function = wrap_fn;
            BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
            BasicBlock* first = BasicBlock::Create(*context, "error_first", wrap_fn);
            BasicBlock* empty = BasicBlock::Create(*context, "error_empty", wrap_fn);
            BasicBlock* loop = BasicBlock::Create(*context, "error_irritants", wrap_fn);
            BasicBlock* done = BasicBlock::Create(*context, "error_done", wrap_fn);
            builder->SetInsertPoint(entry);
            AllocaInst* irr_slot = builder->CreateAlloca(tagged_value_type, nullptr, "error_irritant");
            Value* rest = &*wrap_fn->arg_begin();
            Value* rest_tag = getBaseType(getTaggedValueType(rest));
            Value* has_first = builder->CreateICmpEQ(rest_tag, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            builder->CreateCondBr(has_first, first, empty);

            auto declare_make = [&]() {
                Function* f = module->getFunction("eshkol_make_exception_with_header");
                if (!f) f = Function::Create(FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false), Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
                return f;
            };
            auto declare_raise = [&]() {
                Function* f = module->getFunction("eshkol_raise");
                if (!f) f = Function::Create(FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                    Function::ExternalLinkage, "eshkol_raise", module.get());
                f->setDoesNotReturn();
                return f;
            };
            Function* make_exc = declare_make();
            Function* raise_exc = declare_raise();
            Function* add_irr = module->getFunction("eshkol_exception_add_irritant_ptr");
            if (!add_irr) add_irr = Function::Create(FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()}, false), Function::ExternalLinkage,
                "eshkol_exception_add_irritant_ptr", module.get());

            builder->SetInsertPoint(empty);
            Value* empty_exc = builder->CreateCall(make_exc, {ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR),
                codegenString("error")});
            builder->CreateCall(raise_exc, {empty_exc});
            builder->CreateUnreachable();

            builder->SetInsertPoint(first);
            Value* rest_int = unpackInt64FromTaggedValue(rest);
            Value* car = extractCarAsTaggedValue(rest_int);
            Value* car_tag = getBaseType(getTaggedValueType(car));
            Value* is_string = builder->CreateICmpEQ(car_tag, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* car_data = builder->CreateExtractValue(car, {4});
            Value* car_str = builder->CreateIntToPtr(car_data, builder->getPtrTy());
            Value* msg_default = codegenString("error");
            BasicBlock* msg_yes = BasicBlock::Create(*context, "error_message", wrap_fn);
            BasicBlock* msg_no = BasicBlock::Create(*context, "error_default", wrap_fn);
            BasicBlock* msg_merge = BasicBlock::Create(*context, "error_message_merge", wrap_fn);
            builder->CreateCondBr(is_string, msg_yes, msg_no);
            builder->SetInsertPoint(msg_yes); builder->CreateBr(msg_merge);
            builder->SetInsertPoint(msg_no); builder->CreateBr(msg_merge);
            builder->SetInsertPoint(msg_merge);
            PHINode* msg = builder->CreatePHI(builder->getPtrTy(), 2);
            msg->addIncoming(car_str, msg_yes); msg->addIncoming(msg_default, msg_no);
            Value* exc = builder->CreateCall(make_exc, {ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR), msg});
            Value* cdr = extractCdrAsTaggedValue(rest_int);
            BasicBlock* first_end = builder->GetInsertBlock();
            builder->CreateBr(loop);

            builder->SetInsertPoint(loop);
            PHINode* current = builder->CreatePHI(tagged_value_type, 2);
            current->addIncoming(cdr, first_end);
            Value* cur_base = getBaseType(getTaggedValueType(current));
            Value* cur_done = builder->CreateICmpEQ(cur_base, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
            BasicBlock* add = BasicBlock::Create(*context, "error_add_irritant", wrap_fn);
            builder->CreateCondBr(cur_done, done, add);
            builder->SetInsertPoint(add);
            Value* cur_int = unpackInt64FromTaggedValue(current);
            Value* irr = extractCarAsTaggedValue(cur_int);
            builder->CreateStore(irr, irr_slot);
            builder->CreateCall(add_irr, {exc, irr_slot});
            Value* next = extractCdrAsTaggedValue(cur_int);
            current->addIncoming(next, builder->GetInsertBlock());
            builder->CreateBr(loop);
            builder->SetInsertPoint(done);
            builder->CreateCall(raise_exc, {exc});
            builder->CreateUnreachable();
            current_function = old_current_function;
            if (old_point.isSet()) builder->restoreIP(old_point);
            return makeVariadicClosureValueFor(wrap_fn);
        }

        if (spec.variadic && spec.rest == VariadicRest::Bytevector) {
            return makeVariadicClosureValueFor(getOrCreateBytevectorRestWrapper());
        }
        if (spec.variadic && spec.rest == VariadicRest::ByCount) {
            return makeByCountBuiltinClosureValue(name, spec);
        }
        if (!spec.variadic || spec.rest == VariadicRest::None) return nullptr;

        const std::string wrapper_name =
            "builtin_" + inlineBuiltinSymbolSuffix(name) + "_varargs";
        if (spec.rest == VariadicRest::Identity) {
            return makeVariadicIdentityClosureValue(wrapper_name);
        }
        if (Function* existing = module->getFunction(wrapper_name)) {
            return makeVariadicClosureValueFor(existing);
        }

        // Build what the body delegates to BEFORE opening our own body:
        // createInlineBuiltinWrapper re-enters codegenCall, which moves the
        // insertion point and can emit whole functions of its own.
        Function* rest_fn = nullptr;
        Function* binary_fn = nullptr;
        if (spec.rest == VariadicRest::RestUnary) {
            if (!spec.rest_unary) return nullptr;
            rest_fn = createInlineBuiltinWrapper(spec.rest_unary, 1);
            if (!rest_fn) return nullptr;
        } else {
            binary_fn = createInlineBuiltinWrapper(name, 2);
            if (!binary_fn) return nullptr;
        }

        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, {tagged_value_type}, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
        builder->SetInsertPoint(entry);
        Value* rest = &*wrap_fn->arg_begin();
        rest->setName("rest");

        if (rest_fn) {
            // `(name a b …)` IS `(rest_unary (list a b …))` by definition:
            // `vector` is `list->vector`, `string` is `list->string`. One
            // call, no arity ceiling, and the callee is itself generated
            // from the call-position lowering.
            builder->CreateRet(builder->CreateCall(rest_fn, {rest}));
        } else if (spec.rest == VariadicRest::Chain) {
            // R7RS comparison chains: (string<? a b c) is (and (string<? a b) (string<? b c)).
            emitVariadicBuiltinChain(wrap_fn, name, rest, binary_fn);
        } else {
            emitVariadicBuiltinLeftFold(wrap_fn, name, rest, binary_fn);
        }

        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

void EshkolLLVMCodeGen::emitVariadicBuiltinLeftFold(Function* wrap_fn, const std::string& name,
                                     Value* rest, Function* binary_fn,
                                     const std::function<Value*(Value*)>& unary,
                                     const std::function<Value*()>& nullary) {
        BasicBlock* first_bb = BasicBlock::Create(*context, "fold_first", wrap_fn);
        BasicBlock* empty_bb = BasicBlock::Create(*context, "fold_empty", wrap_fn);
        BasicBlock* loop_bb  = BasicBlock::Create(*context, "fold_loop", wrap_fn);
        BasicBlock* body_bb  = BasicBlock::Create(*context, "fold_body", wrap_fn);
        BasicBlock* done_bb  = BasicBlock::Create(*context, "fold_done", wrap_fn);

        Value* rest_base = getBaseType(getTaggedValueType(rest));
        builder->CreateCondBr(
            builder->CreateICmpEQ(rest_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
            first_bb, empty_bb);

        builder->SetInsertPoint(first_bb);
        Value* rest_i = unpackInt64FromTaggedValue(rest);
        Value* head = extractCarAsTaggedValue(rest_i);
        Value* tail = extractCdrAsTaggedValue(rest_i);
        if (unary) {
            // One argument has its own meaning for some builtins: (- x) is
            // negation, (/ x) the reciprocal -- not the argument itself.
            BasicBlock* one_bb = BasicBlock::Create(*context, "fold_one", wrap_fn);
            BasicBlock* many_bb = BasicBlock::Create(*context, "fold_many", wrap_fn);
            builder->CreateCondBr(
                builder->CreateICmpEQ(getBaseType(getTaggedValueType(tail)),
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
                many_bb, one_bb);
            builder->SetInsertPoint(one_bb);
            builder->CreateRet(unary(head));
            builder->SetInsertPoint(many_bb);
        }
        BasicBlock* first_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);

        builder->SetInsertPoint(loop_bb);
        PHINode* acc_phi = builder->CreatePHI(tagged_value_type, 2, "fold_acc");
        PHINode* cur_phi = builder->CreatePHI(tagged_value_type, 2, "fold_cur");
        acc_phi->addIncoming(head, first_end);
        cur_phi->addIncoming(tail, first_end);
        Value* cur_base = getBaseType(getTaggedValueType(cur_phi));
        builder->CreateCondBr(
            builder->CreateICmpEQ(cur_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR)),
            body_bb, done_bb);

        builder->SetInsertPoint(body_bb);
        Value* cur_i = unpackInt64FromTaggedValue(cur_phi);
        Value* elem = extractCarAsTaggedValue(cur_i);
        Value* next = extractCdrAsTaggedValue(cur_i);
        Value* acc_next = builder->CreateCall(binary_fn, {acc_phi, elem});
        BasicBlock* body_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);
        acc_phi->addIncoming(acc_next, body_end);
        cur_phi->addIncoming(next, body_end);

        builder->SetInsertPoint(done_bb);
        builder->CreateRet(acc_phi);

        // Zero arguments. R7RS gives some of these an identity element
        // (`(string-append)` is "", `(gcd)` is 0) and some none (`(max)` is
        // an error), and the identity is NOT derivable from the binary
        // lowering. Rather than invent one, raise: an explicit arity error,
        // never a silently wrong value.
        builder->SetInsertPoint(empty_bb);
        if (nullary) {
            builder->CreateRet(nullary());
            return;
        }
        raiseVariadicBuiltinZeroArgError(name);
        builder->CreateRet(packNullToTaggedValue());
    }

void EshkolLLVMCodeGen::emitVariadicBuiltinChain(Function* wrap_fn, const std::string& name,
                                  Value* rest, Function* binary_fn) {
        BasicBlock* first_bb = BasicBlock::Create(*context, "chain_first", wrap_fn);
        BasicBlock* empty_bb = BasicBlock::Create(*context, "chain_empty", wrap_fn);
        BasicBlock* loop_bb  = BasicBlock::Create(*context, "chain_loop", wrap_fn);
        BasicBlock* body_bb  = BasicBlock::Create(*context, "chain_body", wrap_fn);
        BasicBlock* next_bb  = BasicBlock::Create(*context, "chain_next", wrap_fn);
        BasicBlock* false_bb = BasicBlock::Create(*context, "chain_false", wrap_fn);
        BasicBlock* true_bb  = BasicBlock::Create(*context, "chain_true", wrap_fn);
        auto is_pair = [&](Value* v) {
            return builder->CreateICmpEQ(getBaseType(getTaggedValueType(v)),
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        };
        builder->CreateCondBr(is_pair(rest), first_bb, empty_bb);
        builder->SetInsertPoint(first_bb);
        Value* rest_i = unpackInt64FromTaggedValue(rest);
        Value* head = extractCarAsTaggedValue(rest_i);
        Value* tail = extractCdrAsTaggedValue(rest_i);
        // R7RS: a comparison chain takes two or more arguments.
        BasicBlock* two_bb = BasicBlock::Create(*context, "chain_two", wrap_fn);
        builder->CreateCondBr(is_pair(tail), two_bb, empty_bb);
        builder->SetInsertPoint(two_bb);
        BasicBlock* first_end = builder->GetInsertBlock();
        builder->CreateBr(loop_bb);
        builder->SetInsertPoint(loop_bb);
        PHINode* prev = builder->CreatePHI(tagged_value_type, 2, "chain_prev");
        PHINode* cur = builder->CreatePHI(tagged_value_type, 2, "chain_cur");
        prev->addIncoming(head, first_end);
        cur->addIncoming(tail, first_end);
        builder->CreateCondBr(is_pair(cur), body_bb, true_bb);
        builder->SetInsertPoint(body_bb);
        Value* cur_i = unpackInt64FromTaggedValue(cur);
        Value* elem = extractCarAsTaggedValue(cur_i);
        Value* next = extractCdrAsTaggedValue(cur_i);
        Value* r = builder->CreateCall(binary_fn, {prev, elem});
        Value* r_false = builder->CreateAnd(
            builder->CreateICmpEQ(getBaseType(getTaggedValueType(r)),
                                  ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL)),
            builder->CreateICmpEQ(unpackInt64FromTaggedValue(r),
                                  ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(r_false, false_bb, next_bb);
        builder->SetInsertPoint(next_bb);
        prev->addIncoming(elem, next_bb);
        cur->addIncoming(next, next_bb);
        builder->CreateBr(loop_bb);
        builder->SetInsertPoint(false_bb);
        builder->CreateRet(packBoolToTaggedValue(ConstantInt::getFalse(*context)));
        builder->SetInsertPoint(true_bb);
        builder->CreateRet(packBoolToTaggedValue(ConstantInt::getTrue(*context)));
        builder->SetInsertPoint(empty_bb);
        raiseVariadicBuiltinZeroArgError(name);
        builder->CreateRet(packNullToTaggedValue());
    }

Value* EshkolLLVMCodeGen::makeVariadicOperatorClosureValue(const std::string& op) {
        const bool arithmetic = op == "+" || op == "-" || op == "*" || op == "/";
        const std::string wrapper_name = "builtin_op_" + inlineBuiltinSymbolSuffix(op) + "_varargs";
        if (Function* existing = module->getFunction(wrapper_name))
            return makeVariadicClosureValueFor(existing);
        Function* binary_fn = arithmetic ? createBuiltinArithmeticFunction(op, 2)
                                         : createBuiltinComparisonFunction(op);
        if (!binary_fn) return nullptr;
        Function* wrap_fn = Function::Create(
            FunctionType::get(tagged_value_type, {tagged_value_type}, false),
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            wrapper_name, module.get());
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        current_function = wrap_fn;
        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", wrap_fn));
        Value* rest = &*wrap_fn->arg_begin();
        rest->setName("rest");
        if (!arithmetic) {
            emitVariadicBuiltinChain(wrap_fn, op, rest, binary_fn);
        } else {
            auto exact = [&](int64_t n) {
                return packInt64ToTaggedValue(ConstantInt::get(int64_type, n), true);
            };
            std::function<Value*(Value*)> unary;
            if (op == "-") unary = [&](Value* x) { return polymorphicUnaryNeg(x); };
            if (op == "/") unary = [&](Value* x) { return polymorphicDiv(exact(1), x); };
            std::function<Value*()> nullary;
            if (op == "+") nullary = [&]() { return exact(0); };
            if (op == "*") nullary = [&]() { return exact(1); };
            emitVariadicBuiltinLeftFold(wrap_fn, op, rest, binary_fn, unary, nullary);
        }
        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);
        return makeVariadicClosureValueFor(wrap_fn);
    }

void EshkolLLVMCodeGen::raiseVariadicBuiltinZeroArgError(const std::string& name) {
        raiseBuiltinArityError(
            name + ": variadic builtin applied to zero arguments through a "
                   "first-class reference");
    }

void EshkolLLVMCodeGen::raiseBuiltinArityError(const std::string& message) {
        Function* make_exc = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc) {
            FunctionType* mt = FunctionType::get(
                PointerType::getUnqual(*context),
                {int32_type, PointerType::getUnqual(*context)}, false);
            make_exc = Function::Create(mt, Function::ExternalLinkage,
                "eshkol_make_exception_with_header", module.get());
        }
        Function* raise_fn = module->getFunction("eshkol_raise");
        if (!raise_fn) {
            FunctionType* rt = FunctionType::get(
                Type::getVoidTy(*context),
                {PointerType::getUnqual(*context)}, false);
            raise_fn = Function::Create(rt, Function::ExternalLinkage,
                "eshkol_raise", module.get());
            raise_fn->setDoesNotReturn();
        }
        Value* msg = builder->CreateGlobalString(message);
        Value* exc = builder->CreateCall(make_exc, {
            ConstantInt::get(int32_type, ESHKOL_EXCEPTION_ARITY_ERROR), msg});
        builder->CreateCall(raise_fn, {exc});
    }

const std::unordered_map<eshkol_op_t, const char*>& EshkolLLVMCodeGen::userShadowableOps() {
        // One table, shared with the macro expander, which resolves the
        // LEXICAL shadows before codegen runs (shadowable_ops.h). What
        // reaches this redirect is a top-level or REPL-batch definition.
        return eshkol::userShadowableBuiltinOps();
    }

bool EshkolLLVMCodeGen::hasUserShadow(const std::string& name) {
        /* Top-level user (define (f ...) ...) registers via
         * function_table[f] = Function*. For the shadowable-OP names
         * this is unambiguously a user shadow (never a C stub). */
        if (function_table.find(name) != function_table.end()) return true;

        /* Inner define of a function currently being codegen'd —
         * look it up with the scoped key. */
        if (current_function) {
            std::string scoped_key = current_function->getName().str() +
                                     "." + name + "_func";
            if (symbol_table.find(scoped_key) != symbol_table.end()) return true;
        }

        /* Letrec / letrec* / let bindings register the binding under
         * its bare name in symbol_table (no _func suffix). If a
         * shadowable-OP name like `walk` is bound by an enclosing
         * letrec (Noesis Bug M), the scoped-key check above misses it
         * — we have to accept the bare symbol_table entry too. Limit
         * the check to values that are plausibly callable storage. Closure
         * capture promotion can rewrite a local letrec cell from an AllocaInst
         * to arena storage (a pointer-producing instruction), and that storage
         * must still shadow the builtin. */
        {
            auto it = symbol_table.find(name);
            if (it != symbol_table.end() && it->second) {
                llvm::Value* v = it->second;
                if (llvm::isa<llvm::Function>(v) ||
                    llvm::isa<llvm::AllocaInst>(v) ||
                    llvm::isa<llvm::Argument>(v) ||
                    llvm::isa<llvm::GlobalVariable>(v) ||
                    v->getType()->isPointerTy()) {
                    return true;
                }
            }
        }

        /* REPL cross-batch: the REPL tracks its user-defined function
         * names in a process-wide registry so previously-defined
         * functions still shadow builtins in later batches. */
        if (eshkol::llvm_codegen_detail::replModeEnabled()) {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            if (eshkol::llvm_codegen_detail::replUserFunctionNames().count(name) > 0) return true;
        }
        return false;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
